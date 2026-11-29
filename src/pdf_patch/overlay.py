"""Write path: overlay patch images on the original pixel grid, swap hidden text,
save incrementally so the original revision stays inside the file.
"""

from __future__ import annotations

import io
import re
import shutil

import numpy as np
import pymupdf
from PIL import Image, features as pil_features

from .geometry import Placement, PixelRect, fmt_matrix, page_matrix_to_cm, rect_to_displayed

_DEVICE_BY_N = {1: "/DeviceGray", 3: "/DeviceRGB", 4: "/DeviceCMYK"}
_CM_RE = re.compile(rb"(?m)^\s*((?:[-+0-9.eE]+\s+){6})cm\b")
_DELIMS = set("()<>[]{}/%")
_WS = set(" \t\r\n\x0c\x00")


# ---------------------------------------------------------------- minimal PDF syntax
def _tokenize_pdf(s: str) -> list[str]:
    """Tokenize a PDF object representation (arrays, dicts, names, strings, refs, atoms)."""
    toks: list[str] = []
    i, n = 0, len(s)
    while i < n:
        c = s[i]
        if c in _WS:
            i += 1
        elif c == "%":
            while i < n and s[i] not in "\r\n":
                i += 1
        elif s[i:i + 2] in ("<<", ">>"):
            toks.append(s[i:i + 2])
            i += 2
        elif c in "[]":
            toks.append(c)
            i += 1
        elif c == "<":
            j = s.find(">", i + 1)
            if j < 0:
                j = n - 1
            toks.append(s[i:j + 1])
            i = j + 1
        elif c == "(":
            depth, j = 1, i + 1
            while j < n and depth > 0:
                ch = s[j]
                if ch == "\\":
                    j += 2
                    continue
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                j += 1
            toks.append(s[i:j])
            i = j
        elif c == "/":
            j = i + 1
            while j < n and s[j] not in _WS and s[j] not in _DELIMS:
                j += 1
            toks.append(s[i:j])
            i = j
        else:
            j = i
            while j < n and s[j] not in _WS and s[j] not in _DELIMS:
                j += 1
            toks.append(s[i:j])
            i = j
    return toks


def _parse_pdf_value(toks: list[str], pos: int) -> tuple[object, int]:
    """Parse one PDF value starting at `pos`. Returns `(value, next_pos)`."""
    if pos >= len(toks):
        return None, pos
    tok = toks[pos]
    if tok == "[":
        arr = []
        pos += 1
        while pos < len(toks) and toks[pos] != "]":
            v, pos = _parse_pdf_value(toks, pos)
            arr.append(v)
        return arr, pos + (1 if pos < len(toks) else 0)
    if tok == "<<":
        items = []
        pos += 1
        while pos < len(toks) and toks[pos] != ">>":
            k = toks[pos]
            pos += 1
            v, pos = _parse_pdf_value(toks, pos)
            items.append((k, v))
        return ("dict", items), pos + (1 if pos < len(toks) else 0)
    if (
        pos + 2 < len(toks)
        and tok.isdigit()
        and toks[pos + 1].isdigit()
        and toks[pos + 2] == "R"
    ):
        return ("ref", int(tok)), pos + 3
    if tok.startswith("/"):
        return ("name", tok), pos + 1
    if tok.startswith("<") and tok.endswith(">"):
        return ("hex", tok), pos + 1
    if tok.startswith("(") and tok.endswith(")"):
        return ("lit", tok), pos + 1
    return ("atom", tok), pos + 1


def _serialize_pdf_value(val: object) -> str:
    """Serialize a value parsed by `_parse_pdf_value` back into valid PDF syntax."""
    if isinstance(val, list):
        return "[" + " ".join(_serialize_pdf_value(v) for v in val) + "]"
    if isinstance(val, tuple):
        kind, payload = val
        if kind == "ref":
            return f"{payload} 0 R"
        if kind == "dict":
            return "<<" + " ".join(f"{k} {_serialize_pdf_value(v)}" for k, v in payload) + ">>"
        return str(payload)
    return "null"


def _parse_pdf_string(tok: str) -> bytes:
    """Decode a PDF hex `<...>` or literal `(...)` string token into raw bytes."""
    if tok.startswith("<") and tok.endswith(">"):
        hx = "".join(ch for ch in tok[1:-1] if ch not in _WS)
        if len(hx) % 2:
            hx += "0"
        return bytes.fromhex(hx)
    if tok.startswith("(") and tok.endswith(")"):
        body = tok[1:-1]
        out = bytearray()
        i, n = 0, len(body)
        esc = {"n": 10, "r": 13, "t": 9, "b": 8, "f": 12, "(": 40, ")": 41, "\\": 92}
        while i < n:
            ch = body[i]
            if ch == "\\" and i + 1 < n:
                nxt = body[i + 1]
                if nxt in "\r\n":
                    i += 2
                    if nxt == "\r" and i < n and body[i] == "\n":
                        i += 1
                    continue
                if nxt in esc:
                    out.append(esc[nxt])
                    i += 2
                    continue
                if "0" <= nxt <= "7":
                    j = i + 1
                    while j < min(i + 4, n) and "0" <= body[j] <= "7":
                        j += 1
                    out.append(int(body[i + 1:j], 8) & 0xFF)
                    i = j
                    continue
                out.append(ord(nxt) & 0xFF)
                i += 2
                continue
            out.append(ord(ch) & 0xFF)
            i += 1
        return bytes(out)
    return b""


# ---------------------------------------------------------------- decode & color spaces
def decode_pixels(doc: pymupdf.Document, xref: int) -> np.ndarray:
    """Decoded samples of an image XObject as uint8 array (H, W, N), alpha dropped."""
    pm = pymupdf.Pixmap(doc, xref)
    if pm.alpha and pm.n == 1:  # stencil mask: alpha = paint coverage -> 255 = paper
        a = np.frombuffer(pm.samples, np.uint8).reshape(pm.height, pm.width, 1)
        return (255 - a).astype(np.uint8)
    if pm.alpha:
        pm = pymupdf.Pixmap(pm, 0)
    return np.frombuffer(pm.samples, np.uint8).reshape(pm.height, pm.width, pm.n).copy()


def _colorspace_components(doc: pymupdf.Document, val: object, depth: int = 0) -> int | None:
    """Number of components of a direct PDF colour space value, or None if unsupported."""
    if depth > 4 or val is None:
        return None
    if isinstance(val, tuple):
        kind, payload = val
        if kind == "ref":
            try:
                obj = doc.xref_object(int(payload), compressed=True)
            except Exception:  # noqa: BLE001
                return None
            parsed, _ = _parse_pdf_value(_tokenize_pdf(obj), 0)
            return _colorspace_components(doc, parsed, depth + 1)
        if kind == "name":
            return {
                "/DeviceGray": 1, "/G": 1,
                "/DeviceRGB": 3, "/RGB": 3,
                "/DeviceCMYK": 4, "/CMYK": 4,
            }.get(payload)
        return None
    if isinstance(val, list) and val and isinstance(val[0], tuple) and val[0][0] == "name":
        cs_name = val[0][1]
        if cs_name in ("/DeviceGray", "/G", "/CalGray"):
            return 1
        if cs_name in ("/DeviceRGB", "/RGB", "/CalRGB", "/Lab"):
            return 3
        if cs_name in ("/DeviceCMYK", "/CMYK"):
            return 4
        if cs_name == "/ICCBased" and len(val) >= 2 and isinstance(val[1], tuple) and val[1][0] == "ref":
            nt, nv = doc.xref_get_key(int(val[1][1]), "N")
            return int(nv) if nt == "int" else None
    return None


def _parse_indexed_colorspace(doc: pymupdf.Document, xref: int) -> tuple[str, np.ndarray, int] | None:
    """If image `xref` uses an /Indexed colour space, return `(cs_entry, palette (M, C), hival)`."""
    t, v = doc.xref_get_key(xref, "ColorSpace")
    if t not in ("xref", "array"):
        return None
    raw = v
    if t == "xref":
        try:
            raw = doc.xref_object(int(v.split()[0]), compressed=True)
        except Exception:  # noqa: BLE001
            return None
    parsed, _ = _parse_pdf_value(_tokenize_pdf(raw), 0)
    if not (
        isinstance(parsed, list)
        and len(parsed) == 4
        and isinstance(parsed[0], tuple)
        and parsed[0] in (("name", "/Indexed"), ("name", "/I"))
    ):
        return None
    base_val, hival_val, lookup_val = parsed[1], parsed[2], parsed[3]
    base_n = _colorspace_components(doc, base_val)
    if base_n not in (1, 3, 4):
        return None
    if not (isinstance(hival_val, tuple) and hival_val[0] == "atom"):
        return None
    try:
        hival = int(hival_val[1])
    except ValueError:
        return None
    if not (0 <= hival <= 255):
        return None
    lookup = b""
    if isinstance(lookup_val, tuple) and lookup_val[0] == "ref":
        lx = int(lookup_val[1])
        try:
            if doc.xref_is_stream(lx):
                lookup = doc.xref_stream(lx)
            else:
                lobj = doc.xref_object(lx, compressed=True)
                ltok, _ = _parse_pdf_value(_tokenize_pdf(lobj), 0)
                if isinstance(ltok, tuple) and ltok[0] in ("hex", "lit"):
                    lookup = _parse_pdf_string(ltok[1])
        except Exception:  # noqa: BLE001
            return None
    elif isinstance(lookup_val, tuple) and lookup_val[0] in ("hex", "lit"):
        lookup = _parse_pdf_string(lookup_val[1])
    else:
        return None
    need = (hival + 1) * base_n
    if len(lookup) < need:
        return None
    palette = np.frombuffer(lookup[:need], np.uint8).reshape(hival + 1, base_n).copy()
    return v, palette, hival


def _quantize_to_palette(pixels: np.ndarray, palette: np.ndarray) -> np.ndarray:
    """Map uint8 `(H, W, C)` samples to nearest palette index `(H, W)` uint8 (L2 distance)."""
    h, w, c = pixels.shape
    pal = palette.astype(np.int32)
    if c == 1:
        vals = np.arange(256, dtype=np.int32)[:, None]
        lut = np.argmin(np.abs(vals - pal[:, 0][None, :]), axis=1).astype(np.uint8)
        return lut[pixels[..., 0]]
    flat = pixels.reshape(-1, c)
    if c == 3:
        packed = (
            (flat[:, 0].astype(np.uint32) << 16)
            | (flat[:, 1].astype(np.uint32) << 8)
            | flat[:, 2].astype(np.uint32)
        )
        uniq_p, inv = np.unique(packed, return_inverse=True)
        uniq = np.stack([(uniq_p >> 16) & 255, (uniq_p >> 8) & 255, uniq_p & 255], axis=1).astype(np.int32)
    elif c == 4:
        packed = (
            (flat[:, 0].astype(np.uint32) << 24)
            | (flat[:, 1].astype(np.uint32) << 16)
            | (flat[:, 2].astype(np.uint32) << 8)
            | flat[:, 3].astype(np.uint32)
        )
        uniq_p, inv = np.unique(packed, return_inverse=True)
        uniq = np.stack(
            [(uniq_p >> 24) & 255, (uniq_p >> 16) & 255, (uniq_p >> 8) & 255, uniq_p & 255],
            axis=1,
        ).astype(np.int32)
    else:
        uniq, inv = np.unique(flat, axis=0, return_inverse=True)
        uniq = uniq.astype(np.int32)
    out_u = np.empty(len(uniq), dtype=np.uint8)
    chunk = 4096
    for i in range(0, len(uniq), chunk):
        diff = uniq[i:i + chunk, None, :] - pal[None, :, :]
        d2 = (diff * diff).sum(axis=2)
        out_u[i:i + chunk] = np.argmin(d2, axis=1).astype(np.uint8)
    return out_u[inv].reshape(h, w)


def _pack_subbyte(indices: np.ndarray, bpc: int) -> bytes:
    """Pack `(H, W)` uint8 palette indices at 1/2/4/8 bits per component, row-byte-aligned."""
    if bpc == 8:
        return np.ascontiguousarray(indices, dtype=np.uint8).tobytes()
    if bpc == 1:
        return np.packbits((indices & 1).astype(np.uint8), axis=1).tobytes()
    h, w = indices.shape
    if bpc == 4:
        pad = (-w) % 2
        a = np.pad(indices & 0x0F, ((0, 0), (0, pad))) if pad else (indices & 0x0F)
        return ((a[:, 0::2] << 4) | a[:, 1::2]).astype(np.uint8).tobytes()
    if bpc == 2:
        pad = (-w) % 4
        a = np.pad(indices & 0x03, ((0, 0), (0, pad))) if pad else (indices & 0x03)
        packed = (a[:, 0::4] << 6) | (a[:, 1::4] << 4) | (a[:, 2::4] << 2) | a[:, 3::4]
        return packed.astype(np.uint8).tobytes()
    raise ValueError(f"unsupported bpc {bpc}")


def _decode_array(doc: pymupdf.Document, xref: int) -> list[float] | None:
    """Parse an image XObject's /Decode array into floats, or None if absent."""
    dt, dv = doc.xref_get_key(xref, "Decode")
    if dt == "xref":
        try:
            dv = doc.xref_object(int(dv.split()[0]), compressed=True)
            dt = "array"
        except Exception:  # noqa: BLE001
            return None
    if dt != "array":
        return None
    parsed, _ = _parse_pdf_value(_tokenize_pdf(dv), 0)
    if not isinstance(parsed, list):
        return None
    out = []
    for item in parsed:
        if isinstance(item, tuple) and item[0] == "atom":
            try:
                out.append(float(item[1]))
            except ValueError:
                return None
        else:
            return None
    return out


def _is_inverted_decode(doc: pymupdf.Document, xref: int, n: int) -> bool:
    """True when /Decode is `[1 0 ... 1 0]` for all `n` components."""
    dec = _decode_array(doc, xref)
    if dec is None or len(dec) != 2 * n:
        return False
    want = [1.0, 0.0] * n
    return all(abs(a - b) < 1e-5 for a, b in zip(dec, want))


def colorspace_entry(doc: pymupdf.Document, xref: int, n: int) -> str:
    """Reuse the original /ColorSpace when it describes the decoded samples directly
    (Device*, ICCBased, CalGray, CalRGB, Lab); for Indexed, reuse the base colour space
    if it matches `n`; fall back to Device* otherwise."""
    t, v = doc.xref_get_key(xref, "ColorSpace")
    if t not in ("name", "xref", "array"):
        return _DEVICE_BY_N[n]
    resolved = v
    if t == "xref":
        try:
            resolved = doc.xref_object(int(v.split()[0]), compressed=True)
        except Exception:  # noqa: BLE001
            return _DEVICE_BY_N[n]
    parsed, _ = _parse_pdf_value(_tokenize_pdf(resolved), 0)
    if (
        isinstance(parsed, list)
        and len(parsed) == 4
        and isinstance(parsed[0], tuple)
        and parsed[0] in (("name", "/Indexed"), ("name", "/I"))
    ):
        base = parsed[1]
        if _colorspace_components(doc, base) == n:
            return _serialize_pdf_value(base)
        return _DEVICE_BY_N[n]
    if _colorspace_components(doc, parsed) == n:
        return v
    return _DEVICE_BY_N[n]


def jpeg_params(doc: pymupdf.Document, xref: int) -> dict | None:
    """Quantization tables, chroma subsampling, and Adobe APP14 metadata of a DCT image."""
    try:
        raw = doc.xref_stream_raw(xref)
        im = Image.open(io.BytesIO(raw))
        from PIL import JpegImagePlugin

        sub = JpegImagePlugin.get_sampling(im)
        return {
            "qtables": im.quantization,
            "subsampling": sub if sub >= 0 else 0,
            "mode": im.mode,
            "adobe_transform": im.info.get("adobe_transform"),
        }
    except Exception:  # noqa: BLE001
        return None


def _has_openjpeg() -> bool:
    """True if Pillow was built with OpenJPEG (JPEG 2000) support."""
    return bool(pil_features.check("jpg_2000"))


def _encode_jpeg(pixels: np.ndarray, n: int, jp: dict | None, *, invert_cmyk: bool = False) -> bytes:
    """Encode Gray/RGB/CMYK uint8 pixels as JPEG with matched qtables/subsampling."""
    h, w = pixels.shape[:2]
    g = pixels if pixels.ndim == 2 else pixels[..., 0]
    if n == 1:
        im = Image.fromarray(g.reshape(h, w), "L")
    elif n == 3:
        im = Image.fromarray(pixels, "RGB")
    elif n == 4:
        # Pillow's CMYK JPEG encoder always writes Adobe APP14 inverted CMYK (`255 - input`).
        arr = (255 - pixels).astype(np.uint8) if invert_cmyk else pixels
        im = Image.fromarray(arr, "CMYK")
    else:
        raise ValueError(f"jpeg supports 1/3/4 channels, got {n}")
    buf = io.BytesIO()
    kw: dict = {}
    if jp and jp.get("qtables"):
        kw["qtables"] = jp["qtables"]
        if n == 3:
            kw["subsampling"] = jp["subsampling"]
    else:
        kw["quality"] = 90
    try:
        im.save(buf, "JPEG", **kw)
    except Exception:  # noqa: BLE001
        buf = io.BytesIO()
        kw_fb: dict = {"quality": 92}
        if jp and jp.get("qtables"):
            try:
                kw_fb = {"qtables": list(jp["qtables"].values())}
                if n == 3:
                    kw_fb["subsampling"] = jp["subsampling"]
                im.save(buf, "JPEG", **kw_fb)
                return buf.getvalue()
            except Exception:  # noqa: BLE001
                buf = io.BytesIO()
                kw_fb = {"quality": 92}
        im.save(buf, "JPEG", **kw_fb)
    return buf.getvalue()


def _jpx_cod_mct(raw: bytes, n: int) -> int:
    """Read MCT (multi-component transform) flag from a J2K/JP2 COD marker, defaulting to 1 for RGB."""
    idx = raw.find(b"\xff\x52")
    if idx >= 0 and idx + 9 < len(raw):
        return 1 if raw[idx + 8] else 0
    return 1 if n == 3 else 0


def _encode_jpx(pixels: np.ndarray, orig_len: int, *, mct: int | None = None) -> bytes:
    """Encode uint8 Gray/RGB/CMYK pixels as JPEG 2000 keeping stream size <= 1.5x original."""
    h, w = pixels.shape[:2]
    n = 1 if pixels.ndim == 2 else pixels.shape[2]
    g = pixels if pixels.ndim == 2 else pixels[..., 0]
    mode = {1: "L", 3: "RGB", 4: "CMYK"}[n]
    im = Image.fromarray(g.reshape(h, w) if n == 1 else pixels, mode)
    uncomp = h * w * n
    use_mct = (1 if n == 3 else 0) if mct is None else (1 if (mct and n == 3) else 0)

    def _save(rate: float, *, irreversible: bool) -> bytes:
        buf = io.BytesIO()
        kw: dict = {
            "irreversible": irreversible,
            "quality_mode": "rates",
            "quality_layers": [0 if not irreversible else max(1.0, rate)],
        }
        if n == 3:
            kw["mct"] = use_mct
        im.save(buf, format="JPEG2000", **kw)
        return buf.getvalue()

    if orig_len <= 0:
        return _save(20.0, irreversible=True)
    target = max(orig_len * 1.28, 256.0)
    rate = uncomp / target
    if rate <= 1.15:
        jb = _save(0.0, irreversible=False)
        if len(jb) <= orig_len * 1.4:
            return jb
        rate = max(1.0, uncomp / (orig_len * 1.28))
    jb = _save(rate, irreversible=True)
    if orig_len > 256 and len(jb) > orig_len * 1.42:
        rate2 = max(1.0, rate * (len(jb) / (orig_len * 1.28)))
        jb = _save(rate2, irreversible=True)
    return jb


def new_stream_object(doc: pymupdf.Document, obj: str, data: bytes, *, filter: str | None = None,
                      decode_parms: str | None = None, compress: bool = False) -> int:
    """Create a stream object. NOTE: `update_stream(compress=False)` drops any /Filter,
    so pre-encoded data (DCT/CCITT/...) must get its /Filter set *after* the write."""
    xref = doc.get_new_xref()
    doc.update_object(xref, obj)
    doc.update_stream(xref, data, compress=compress and filter is None)
    if filter:
        doc.xref_set_key(xref, "Filter", filter)
        if decode_parms:
            doc.xref_set_key(xref, "DecodeParms", decode_parms)
    return xref


def clone_stream_object(doc: pymupdf.Document, src_xref: int) -> int:
    """Duplicate a PDF stream object (dictionary + raw compressed stream + Filter/DecodeParms)."""
    obj = doc.xref_object(src_xref, compressed=True)
    raw = doc.xref_stream_raw(src_xref)
    ft, fv = doc.xref_get_key(src_xref, "Filter")
    dt, dv = doc.xref_get_key(src_xref, "DecodeParms")
    return new_stream_object(
        doc,
        obj,
        raw,
        filter=fv if ft != "null" else None,
        decode_parms=dv if dt != "null" else None,
        compress=False,
    )


def make_image_xobject(
    doc: pymupdf.Document,
    pixels: np.ndarray,
    *,
    colorspace: str,
    encoding: str = "flate",
    jpeg: dict | None = None,
    interpolate: bool = False,
) -> int:
    """Create a new image XObject. encoding: flate | flate1 (1 bpc) | jpeg."""
    h, w = pixels.shape[:2]
    n = 1 if pixels.ndim == 2 else pixels.shape[2]
    extra = " /Interpolate true" if interpolate else ""
    if encoding == "flate1":
        g = pixels if pixels.ndim == 2 else pixels[..., 0]
        data = np.packbits((g >= 128).astype(np.uint8), axis=1).tobytes()
        d = f"<< /Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace /DeviceGray /BitsPerComponent 1{extra} >>"
        compress = True
    elif encoding == "flate":
        data = np.ascontiguousarray(pixels).tobytes()
        d = f"<< /Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace {colorspace} /BitsPerComponent 8{extra} >>"
        compress = True
    elif encoding == "jpeg":
        if n not in (1, 3, 4):
            raise ValueError("jpeg patch supports gray/rgb/cmyk only")
        jb = _encode_jpeg(pixels, n, jpeg, invert_cmyk=(n == 4))
        d = f"<< /Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace {colorspace} /BitsPerComponent 8{extra} >>"
        return new_stream_object(doc, d, jb, filter="/DCTDecode")
    else:
        raise ValueError(encoding)
    return new_stream_object(doc, d, data, compress=compress)


def image_users(doc: pymupdf.Document, xref: int) -> list[int]:
    """Page numbers that draw image `xref` (directly, as a mask, or via form XObjects)."""
    return [p.number for p in doc if any(i[0] == xref or i[1] == xref for i in p.get_images(full=True))]


def _find_resources(doc: pymupdf.Document, owner_xref: int, *, inherit: bool) -> tuple[str, str]:
    """Locate `/Resources` on `owner_xref`, walking `/Parent` when `inherit=True`."""
    rt, rv = doc.xref_get_key(owner_xref, "Resources")
    if rt != "null" or not inherit:
        return rt, rv
    cur = owner_xref
    seen = {cur}
    while True:
        pt, pv = doc.xref_get_key(cur, "Parent")
        if pt != "xref":
            return ("null", "null")
        cur = int(pv.split()[0])
        if cur in seen:
            return ("null", "null")
        seen.add(cur)
        rt, rv = doc.xref_get_key(cur, "Resources")
        if rt != "null":
            return rt, rv


def _read_xobject_dict(doc: pymupdf.Document, rt: str, rv: str) -> tuple[str, str, list[tuple[str, object]]] | None:
    """Return `(xobj_type, xobj_val, [(name_tok, parsed_val), ...])` from a `/Resources` entry."""
    if rt == "xref":
        xt, xv = doc.xref_get_key(int(rv.split()[0]), "XObject")
    elif rt == "dict":
        parsed, _ = _parse_pdf_value(_tokenize_pdf(rv), 0)
        if not (isinstance(parsed, tuple) and parsed[0] == "dict"):
            return None
        xval = next((v for k, v in parsed[1] if k == "/XObject"), None)
        if xval is None:
            return None
        if isinstance(xval, tuple) and xval[0] == "ref":
            xt, xv = "xref", f"{xval[1]} 0 R"
        elif isinstance(xval, tuple) and xval[0] == "dict":
            xt, xv = "dict", _serialize_pdf_value(xval)
        else:
            return None
    else:
        return None
    if xt == "xref":
        xstr = doc.xref_object(int(xv.split()[0]), compressed=True)
    elif xt == "dict":
        xstr = xv
    else:
        return None
    xparsed, _ = _parse_pdf_value(_tokenize_pdf(xstr), 0)
    if not (isinstance(xparsed, tuple) and xparsed[0] == "dict"):
        return None
    return xt, xv, xparsed[1]


def _owner_references_image(
    doc: pymupdf.Document,
    owner_xref: int,
    old_xref: int,
    *,
    inherit: bool,
    visited: set[int],
) -> bool:
    """Read-only check whether `owner_xref` reaches `old_xref` directly, via Mask/SMask, or via Form XObjects."""
    rt, rv = _find_resources(doc, owner_xref, inherit=inherit)
    xinfo = _read_xobject_dict(doc, rt, rv)
    if xinfo is None:
        return False
    _, _, entries = xinfo
    for _, val in entries:
        if not (isinstance(val, tuple) and val[0] == "ref"):
            continue
        tx = int(val[1])
        if tx == old_xref:
            return True
        _, sv = doc.xref_get_key(tx, "Subtype")
        if sv == "/Image":
            for mk in ("SMask", "Mask"):
                mt, mv = doc.xref_get_key(tx, mk)
                if mt == "xref" and int(mv.split()[0]) == old_xref:
                    return True
        elif sv == "/Form" and tx not in visited:
            visited.add(tx)
            if _owner_references_image(doc, tx, old_xref, inherit=False, visited=visited):
                return True
    return False


def _repoint_owner(
    doc: pymupdf.Document,
    owner_xref: int,
    page_no: int,
    old_xref: int,
    new_xref: int,
    *,
    inherit: bool,
    form_memo: dict[int, int],
    img_memo: dict[int, int],
) -> bool:
    """Re-point references from `old_xref` -> `new_xref` on `owner_xref`, cloning any shared dicts/forms."""
    if not _owner_references_image(doc, owner_xref, old_xref, inherit=inherit, visited=set()):
        return False
    own_rt, _ = doc.xref_get_key(owner_xref, "Resources")
    rt, rv = _find_resources(doc, owner_xref, inherit=inherit)
    is_inherited = own_rt == "null"
    if is_inherited or rt == "xref":
        res_str = doc.xref_object(int(rv.split()[0]), compressed=True) if rt == "xref" else rv
        new_res = doc.get_new_xref()
        doc.update_object(new_res, res_str)
        doc.xref_set_key(owner_xref, "Resources", f"{new_res} 0 R")
        res_holder, xobj_key = new_res, "XObject"
        rt, rv = "xref", f"{new_res} 0 R"
    else:
        res_holder, xobj_key = owner_xref, "Resources/XObject"

    xinfo = _read_xobject_dict(doc, rt, rv)
    if xinfo is None:
        return False
    xt, _, entries = xinfo
    new_entries: list[tuple[str, object]] = []
    dict_changed = False
    any_changed = False

    for name_tok, val in entries:
        if not (isinstance(val, tuple) and val[0] == "ref"):
            new_entries.append((name_tok, val))
            continue
        tx = int(val[1])
        if tx == old_xref:
            new_entries.append((name_tok, ("ref", new_xref)))
            dict_changed = any_changed = True
            continue
        _, sv = doc.xref_get_key(tx, "Subtype")
        if sv == "/Image":
            matched_keys = []
            for mk in ("SMask", "Mask"):
                mt, mv = doc.xref_get_key(tx, mk)
                if mt == "xref" and int(mv.split()[0]) == old_xref:
                    matched_keys.append(mk)
            if matched_keys:
                other_users = [u for u in image_users(doc, tx) if u != page_no]
                if other_users:
                    if tx not in img_memo:
                        cloned = clone_stream_object(doc, tx)
                        for mk in matched_keys:
                            doc.xref_set_key(cloned, mk, f"{new_xref} 0 R")
                        img_memo[tx] = cloned
                    new_entries.append((name_tok, ("ref", img_memo[tx])))
                    dict_changed = any_changed = True
                else:
                    for mk in matched_keys:
                        doc.xref_set_key(tx, mk, f"{new_xref} 0 R")
                    new_entries.append((name_tok, val))
                    any_changed = True
                continue
        elif sv == "/Form" and _owner_references_image(doc, tx, old_xref, inherit=False, visited=set()):
            if tx not in form_memo:
                cloned_form = clone_stream_object(doc, tx)
                _repoint_owner(
                    doc,
                    cloned_form,
                    page_no,
                    old_xref,
                    new_xref,
                    inherit=False,
                    form_memo=form_memo,
                    img_memo=img_memo,
                )
                form_memo[tx] = cloned_form
            new_entries.append((name_tok, ("ref", form_memo[tx])))
            dict_changed = any_changed = True
            continue
        new_entries.append((name_tok, val))

    if dict_changed:
        new_xobj_str = _serialize_pdf_value(("dict", new_entries))
        if xt == "xref":
            new_xobj = doc.get_new_xref()
            doc.update_object(new_xobj, new_xobj_str)
            doc.xref_set_key(res_holder, xobj_key, f"{new_xobj} 0 R")
        else:
            doc.xref_set_key(res_holder, xobj_key, new_xobj_str)
    return any_changed


def repoint_page_image(doc: pymupdf.Document, page: pymupdf.Page, old_xref: int, new_xref: int) -> bool:
    """Re-point `page` from image `old_xref` to `new_xref` without affecting other pages.

    Handles direct, indirect/shared, and inherited `/Resources` or `/XObject` dicts,
    images referenced as `/SMask` or `/Mask`, and images nested inside Form XObjects.
    """
    return _repoint_owner(
        doc,
        page.xref,
        page.number,
        old_xref,
        new_xref,
        inherit=True,
        form_memo={},
        img_memo={},
    )


def reencode_in_place(
    doc: pymupdf.Document,
    xref: int,
    pixels: np.ndarray,
    *,
    target_xref: int | None = None,
) -> str:
    """Replace the samples of image `xref` (or write a copy into `target_xref`) with `pixels`
    (decoded values, Decode already applied), re-encoded with parameters matched to `xref`:
      stencil -> stencil mask (Flate)
      Indexed -> re-quantized to original palette, original /ColorSpace preserved (Flate)
      1bpc    -> CCITT G4 (lossless, /Decode [1 0] preserved)
      DCT     -> JPEG (Gray/RGB/CMYK incl. Adobe APP14) with original qtables + subsampling
      JPX     -> JPEG 2000 (Pillow + OpenJPEG) sized <= 1.5x original stream
      else    -> Flate (lossless, ICCBased/CalRGB/CalGray/Lab preserved)
    Returns the encoding used. With incremental saving the old samples stay in the
    previous revision only.
    """
    dst_xref = xref if target_xref is None else target_xref
    _, im_v = doc.xref_get_key(xref, "ImageMask")
    imagemask = im_v == "true"
    filters = []
    ft, fv = doc.xref_get_key(xref, "Filter")
    if ft in ("name", "array"):
        filters = [tok.lstrip("/") for tok in fv.strip("[]").replace("/", " /").split() if tok.startswith("/")]
    bt, bv = doc.xref_get_key(xref, "BitsPerComponent")
    bpc = 1 if imagemask else (int(bv) if bt == "int" else 8)
    h, w = pixels.shape[:2]
    n = 1 if pixels.ndim == 2 else pixels.shape[2]
    keep = []
    for k in ("Interpolate", "SMask", "Intent", "Mask"):
        kt, kv = doc.xref_get_key(xref, k)
        if kt != "null":
            keep.append(f"/{k} {kv}")
    head = f"<< /Type /XObject /Subtype /Image /Width {w} /Height {h} {' '.join(keep)}"
    g = pixels if pixels.ndim == 2 else pixels[..., 0]
    if imagemask:
        bits = (g >= 128).astype(np.uint8)  # samples are paint coverage inverted: 255 = no paint
        data = np.packbits(bits, axis=1).tobytes()
        doc.update_object(dst_xref, head + " /ImageMask true /BitsPerComponent 1 >>")
        doc.update_stream(dst_xref, data, compress=True)
        return "imagemask-flate"
    idx_info = _parse_indexed_colorspace(doc, xref)
    if idx_info is not None and idx_info[1].shape[1] == n:
        cs_expr, palette, hival = idx_info
        px3 = pixels if pixels.ndim == 3 else pixels[..., None]
        indices = _quantize_to_palette(px3, palette)
        out_bpc = bpc if (bpc in (1, 2, 4, 8) and (1 << bpc) > hival) else 8
        data = _pack_subbyte(indices, out_bpc)
        doc.update_object(dst_xref, head + f" /ColorSpace {cs_expr} /BitsPerComponent {out_bpc} >>")
        doc.update_stream(dst_xref, data, compress=True)
        return "indexed-flate"
    if bpc == 1 and n == 1:
        inv_dec = _is_inverted_decode(doc, xref, 1)
        cs = colorspace_entry(doc, xref, 1)
        if inv_dec:
            pil_im = Image.fromarray(np.where(g >= 128, 255, 0).astype(np.uint8), "L").convert("1")
            dec_str = " /Decode [1 0]"
        else:
            pil_im = Image.fromarray(np.where(g >= 128, 0, 255).astype(np.uint8), "L").convert("1")
            dec_str = ""
        tb = io.BytesIO()
        pil_im.save(tb, "TIFF", compression="group4", tiffinfo={278: h})
        tif = Image.open(io.BytesIO(tb.getvalue()))
        off, cnt = tif.tag_v2[273][0], tif.tag_v2[279][0]
        doc.update_object(dst_xref, head + f" /ColorSpace {cs} /BitsPerComponent 1{dec_str} >>")
        doc.update_stream(dst_xref, tb.getvalue()[off:off + cnt], compress=False)
        doc.xref_set_key(dst_xref, "Filter", "/CCITTFaxDecode")
        doc.xref_set_key(dst_xref, "DecodeParms", f"<< /K -1 /Columns {w} /Rows {h} >>")
        return "ccitt-g4"
    cs = colorspace_entry(doc, xref, n)
    jp = jpeg_params(doc, xref) if filters == ["DCTDecode"] and n in (1, 3, 4) else None
    if jp:
        if n == 4:
            inv_dec = _is_inverted_decode(doc, xref, 4)
            jb = _encode_jpeg(pixels, 4, jp, invert_cmyk=not inv_dec)
            dec_str = " /Decode [1 0 1 0 1 0 1 0]" if inv_dec else ""
        else:
            jb = _encode_jpeg(pixels, n, jp)
            dec_str = ""
        doc.update_object(dst_xref, head + f" /ColorSpace {cs} /BitsPerComponent 8{dec_str} >>")
        doc.update_stream(dst_xref, jb, compress=False)
        doc.xref_set_key(dst_xref, "Filter", "/DCTDecode")
        return "jpeg-cmyk-same-qtables" if n == 4 else "jpeg-same-qtables"
    if filters == ["JPXDecode"] and n in (1, 3, 4) and _has_openjpeg():
        raw_orig = doc.xref_stream_raw(xref)
        orig_len = len(raw_orig)
        cs_t, _ = doc.xref_get_key(xref, "ColorSpace")
        cs_part = f" /ColorSpace {cs}" if (cs_t != "null" or n == 4) else ""
        jb = _encode_jpx(pixels, orig_len, mct=_jpx_cod_mct(raw_orig, n))
        doc.update_object(dst_xref, head + f"{cs_part} /BitsPerComponent 8 >>")
        doc.update_stream(dst_xref, jb, compress=False)
        doc.xref_set_key(dst_xref, "Filter", "/JPXDecode")
        return "jpx"
    doc.update_object(dst_xref, head + f" /ColorSpace {cs} /BitsPerComponent 8 >>")
    doc.update_stream(dst_xref, np.ascontiguousarray(pixels).tobytes(), compress=True)
    return "flate"


def reencode_for_page(
    doc: pymupdf.Document,
    page: pymupdf.Page,
    xref: int,
    pixels: np.ndarray,
) -> tuple[int, str]:
    """Re-encode `xref` for `page`, cloning and re-pointing only `page` if `xref` is shared."""
    users = image_users(doc, xref)
    if len(users) > 1 or (users and any(u != page.number for u in users)):
        new_xref = doc.get_new_xref()
        enc = reencode_in_place(doc, xref, pixels, target_xref=new_xref)
        if not repoint_page_image(doc, page, xref, new_xref):
            raise RuntimeError(f"failed to re-point shared image xref {xref} on page {page.number + 1}")
        return new_xref, enc
    return xref, reencode_in_place(doc, xref, pixels)


def place_image(doc: pymupdf.Document, page: pymupdf.Page, img_xref: int, m_page: pymupdf.Matrix) -> None:
    """Draw image `img_xref` on top of the page with exact page-space matrix `m_page`."""
    cm = page_matrix_to_cm(page, m_page)
    page.insert_image(page.rect, xref=img_xref, keep_proportion=False)
    cx = page.get_contents()[-1]
    stream = doc.xref_stream(cx)
    new, k = _CM_RE.subn((fmt_matrix(cm) + " cm").encode(), stream, count=1)
    if k != 1 or b" Do" not in new:
        raise RuntimeError(f"unexpected overlay stream: {stream[:120]!r}")
    doc.update_stream(cx, new)


def overlay_patch(
    doc: pymupdf.Document,
    page: pymupdf.Page,
    placement: Placement,
    pr: PixelRect,
    patch: np.ndarray,
    *,
    encoding: str,
    colorspace: str,
    jpeg: dict | None = None,
    interpolate: bool = False,
) -> int:
    if patch.shape[0] != pr.height or patch.shape[1] != pr.width:
        raise ValueError("patch size does not match pixel rect")
    x = make_image_xobject(doc, patch, colorspace=colorspace, encoding=encoding, jpeg=jpeg, interpolate=interpolate)
    place_image(doc, page, x, placement.sub_matrix(pr))
    return x


def swap_hidden_text(page: pymupdf.Page, rect: pymupdf.Rect, new_text: str, *, inset: float = 0.4) -> None:
    """Remove text objects inside `rect` without touching images or line art, then
    insert `new_text` as invisible text (render mode 3) fitted to the rect."""
    _materialize_page_resources(page)
    r = pymupdf.Rect(rect) + (inset, inset, -inset, -inset)
    page.add_redact_annot(r, fill=False, cross_out=False)
    page.apply_redactions(
        images=pymupdf.PDF_REDACT_IMAGE_NONE,
        graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
        text=pymupdf.PDF_REDACT_TEXT_REMOVE,
    )
    if new_text:
        insert_hidden_text(page, r, new_text)


def _materialize_page_resources(page: pymupdf.Page) -> None:
    """Ensure `page` owns a private /Resources dict before PyMuPDF merges new resources into it.

    PyMuPDF's TextWriter/insert helpers create a fresh /Resources dict on a page whose
    /Resources was inherited from /Parent (shadowing the inherited XObjects) and mutate
    indirect /Resources objects in place (which would leak fonts into sibling pages).
    """
    doc = page.parent
    if doc is None:
        return
    px = page.xref
    own_rt, own_rv = doc.xref_get_key(px, "Resources")
    if own_rt == "null":
        rt, rv = _find_resources(doc, px, inherit=True)
        if rt == "null":
            return
        res_str = doc.xref_object(int(rv.split()[0]), compressed=True) if rt == "xref" else rv
        new_res = doc.get_new_xref()
        doc.update_object(new_res, res_str)
        doc.xref_set_key(px, "Resources", f"{new_res} 0 R")
    elif own_rt == "xref":
        res_xref = int(own_rv.split()[0])
        shared = any(
            doc.xref_get_key(doc.page_xref(i), "Resources") == ("xref", own_rv)
            for i in range(doc.page_count)
            if i != page.number
        )
        if shared:
            res_str = doc.xref_object(res_xref, compressed=True)
            new_res = doc.get_new_xref()
            doc.update_object(new_res, res_str)
            doc.xref_set_key(px, "Resources", f"{new_res} 0 R")


def insert_hidden_text(page: pymupdf.Page, rect: pymupdf.Rect, text: str, *, render_mode: int = 3) -> None:
    """Insert `text` horizontally stretched to fill `rect` (unrotated page space), invisible by default."""
    # TextWriter measures and writes with the same Font object (insert_text's CJK path does
    # not: widths came out ~50% off) and keeps `cm` outside BT/ET as the spec requires.
    # Non-ASCII text uses a fontTools subset of the CJK fallback (1.7 MB whole); we never call
    # doc.subset_fonts() because it would rewrite the original document's fonts too.
    from .fonts import subset_font

    _materialize_page_resources(page)
    r = pymupdf.Rect(rect)
    font = pymupdf.Font("helv") if all(ord(c) < 128 for c in text) else subset_font("korea", text)
    if page.rotation:
        r_disp = rect_to_displayed(page, r)
        fs = max(r_disp.height * 0.85, 1.0)
        natural = font.text_length(text, fontsize=fs) or 1.0
        base = pymupdf.Point(r_disp.x0, r_disp.y1 - r_disp.height * 0.18)
        tw = pymupdf.TextWriter(page.rect)
        tw.append(base, text, font=font, fontsize=fs)
        cb = page.cropbox_position
        delta = (page.rect.height - page.rect.width) if page.rotation in (90, 270) else 0
        t_crop = pymupdf.Matrix(1, 0, 0, 1, cb.x, cb.y + page.mediabox.y0 - delta)
        sx = r_disp.width / natural
        s_local = (
            pymupdf.Matrix(1, 0, 0, 1, -base.x, -base.y)
            * pymupdf.Matrix(sx, 0, 0, 1, base.x, base.y)
        )
        mat = (~tw.ictm) * s_local * page.derotation_matrix * (~page.transformation_matrix) * (~t_crop)
        tw.write_text(page, render_mode=render_mode, matrix=mat)
        return
    fs = max(r.height * 0.85, 1.0)
    natural = font.text_length(text, fontsize=fs) or 1.0
    base = pymupdf.Point(r.x0, r.y1 - r.height * 0.18)
    tw = pymupdf.TextWriter(page.rect)
    tw.append(base, text, font=font, fontsize=fs)
    tw.write_text(page, render_mode=render_mode, morph=(base, pymupdf.Matrix(r.width / natural, 1)))


def open_copy(src: str, dst: str) -> pymupdf.Document:
    """Copy src to dst and open dst for incremental editing (input is never modified)."""
    if src == dst:
        raise ValueError("refusing to edit the input file in place")
    shutil.copyfile(src, dst)
    return pymupdf.open(dst)


def save_incremental(doc: pymupdf.Document) -> None:
    doc.save(doc.name, incremental=True, encryption=pymupdf.PDF_ENCRYPT_KEEP, deflate=True)
