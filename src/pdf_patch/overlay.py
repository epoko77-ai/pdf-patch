"""Write path: overlay patch images on the original pixel grid, swap hidden text,
save incrementally so the original revision stays inside the file.
"""

from __future__ import annotations

import base64
from contextvars import ContextVar
import io
import json
import math
import os
import re
import shutil
import uuid
import zlib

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
        a = np.frombuffer(pm.samples_mv, np.uint8).reshape(pm.height, pm.width, 1)
        return 255 - a
    if pm.alpha:
        pm = pymupdf.Pixmap(pm, 0)
    return np.frombuffer(pm.samples_mv, np.uint8).reshape(pm.height, pm.width, pm.n).copy()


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
    # Sorting a page-sized inverse index costs several times the decoded RGB
    # image. Bound the sort by rows and compare only the distinct colours.
    indices = np.empty((h, w), np.uint8)
    shifts = 8 * np.arange(c - 1, -1, -1, dtype=np.uint32)
    palette_norm = (pal * pal).sum(axis=1, dtype=np.int32)
    rows = max(1, 131072 // max(w, 1))
    for y in range(0, h, rows):
        band = pixels[y:y + rows]
        if c <= 4:
            packed = band[..., 0].astype(np.uint32)
            for channel in range(1, c):
                packed <<= 8
                packed |= band[..., channel]
            colours, inv = np.unique(packed.ravel(), return_inverse=True)
            samples = ((colours[:, None] >> shifts) & 255).astype(np.int32)
        else:
            samples, inv = np.unique(band.reshape(-1, c), axis=0, return_inverse=True)
            samples = samples.astype(np.int32)
        nearest = np.empty(len(samples), dtype=np.uint8)
        for i in range(0, len(samples), 1024):
            # ||x-p||² minus ||x||² gives the same nearest colour and tie order.
            distances = samples[i:i + 1024] @ pal.T
            distances *= -2
            distances += palette_norm
            nearest[i:i + 1024] = distances.argmin(axis=1)
        indices[y:y + rows] = nearest[inv].reshape(band.shape[:2])
    return indices


def _pack_subbyte(indices: np.ndarray, bpc: int) -> bytes:
    """Pack `(H, W)` uint8 palette indices at 1/2/4/8 bits per component, row-byte-aligned."""
    if bpc == 8:
        return np.ascontiguousarray(indices, dtype=np.uint8).tobytes()
    if bpc == 1:
        return np.packbits(indices & 1, axis=1).tobytes()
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
        arr = 255 - pixels if invert_cmyk else pixels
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


# Natural indices of the 8 x 8 DCT in JPEG spectral selection order.
_ZIGZAG = (
     0,  1,  8, 16,  9,  2,  3, 10, 17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
)


def _jpeg_segments(raw: bytes):
    """Yield marker payload and (for SOS) byte-stuffed entropy data, including restarts."""
    if raw[:2] != b"\xff\xd8":
        raise ValueError("invalid JPEG signature")
    pos = 2
    while pos < len(raw):
        if raw[pos] != 255:
            raise ValueError("expected JPEG marker")
        while raw[pos] == 255:
            pos += 1
        marker = raw[pos]
        if marker == 0xd9:
            return
        length = int.from_bytes(raw[pos + 1:pos + 3], "big")
        if length < 2 or pos + 1 + length > len(raw):
            raise ValueError("invalid JPEG segment length")
        data = raw[pos + 3:pos + 1 + length]
        pos += 1 + length
        entropy = b""
        if marker == 0xda:
            end = re.search(rb"\xff[^\x00\xff\xd0-\xd7]", raw[pos:])
            if end is None:
                raise ValueError("unterminated JPEG scan")
            entropy = raw[pos:pos + end.start()]
            pos += len(entropy)
        yield marker, data, entropy
    raise ValueError("missing JPEG end marker")


class _Huffman:
    """JPEG canonical codes, with a 16-bit prefix lookup for decoding."""

    def __init__(self, counts: bytes, symbols: bytes):
        self.data = counts + symbols
        self.codes = {}
        self.lookup = [None] * 65536
        code = pos = 0
        for size, count in enumerate(counts, 1):
            code <<= 1
            for symbol in symbols[pos:pos + count]:
                if code >= (1 << size) - 1:
                    raise ValueError("invalid JPEG Huffman tree")
                self.codes[symbol] = (code, size)
                first = code << (16 - size)
                width = 1 << (16 - size)
                self.lookup[first:first + width] = [(symbol, size)] * width
                code += 1
            pos += count
        if pos != len(symbols):
            raise ValueError("truncated JPEG Huffman table")


class _ScanBits:
    def __init__(self, data: bytes):
        data = data.replace(b"\xff\x00", b"\xff")
        self.end = len(data) * 8
        self.data = data + bytes(4)
        self.pos = 0

    def read(self, size: int) -> int:
        pos = self.pos
        self.pos += size
        if self.pos > self.end:
            raise ValueError("truncated JPEG coefficient")
        i = pos >> 3
        value = int.from_bytes(self.data[i:i + 3], "big")
        return (value >> (24 - (pos & 7) - size)) & ((1 << size) - 1)

    def signed(self, size: int) -> int:
        if not size:
            return 0
        value = self.read(size)
        return value if value >= 1 << (size - 1) else value + 1 - (1 << size)

    def symbol(self, table: _Huffman) -> int:
        pos = self.pos
        i = pos >> 3
        value = int.from_bytes(self.data[i:i + 3], "big")
        entry = table.lookup[(value >> (8 - (pos & 7))) & 65535]
        if entry is None or pos + entry[1] > self.end:
            raise ValueError("invalid JPEG Huffman code")
        self.pos += entry[1]
        return entry[0]


class _JpegCoefficients:
    """8-bit sequential / progressive Huffman DCT. Blocks are in scan (zigzag) order."""

    def __init__(self, raw: bytes, shape: tuple):
        self.tables = {}
        self.planes = {}
        self.quant = {}
        self.sampling = {}
        self.selectors = {}
        self.headers = []
        restart = 0
        for marker, data, entropy in _jpeg_segments(raw):
            if marker in (0xc0, 0xc1, 0xc2):
                if self.planes or data[0] != 8:
                    raise ValueError("expected one 8-bit JPEG frame")
                h, w = int.from_bytes(data[1:3], "big"), int.from_bytes(data[3:5], "big")
                if (h, w) != shape[:2] or len(data) != 6 + 3 * data[5] or data[5] != shape[2]:
                    raise ValueError("JPEG and PDF image geometry differ")
                for c, hv, q in zip(data[6::3], data[7::3], data[8::3]):
                    self.sampling[c] = (1, 1, q) if data[5] == 1 else (hv >> 4, hv & 15, q)
                if not self.sampling or any(not (1 <= h <= 4 and 1 <= v <= 4) for h, v, _ in self.sampling.values()):
                    raise ValueError("invalid JPEG sampling factors")
                self.mw = 8 * max(hv[0] for hv in self.sampling.values())
                self.mh = 8 * max(hv[1] for hv in self.sampling.values())
                self.nx, self.ny = math.ceil(w / self.mw), math.ceil(h / self.mh)
                for c, (hs, vs, _) in self.sampling.items():
                    self.planes[c] = np.zeros((self.ny * vs, self.nx * hs, 64), np.int16)
                self.headers.append((0xc0, data))
            elif marker == 0xdb:
                self.headers.append((marker, data))
                while data:
                    tag = data[0]
                    width = 128 if tag >> 4 else 64
                    self.quant[tag & 15] = np.frombuffer(data[1:1 + width], '>u2' if width == 128 else 'u1')
                    data = data[1 + width:]
            elif marker == 0xc4:
                while data:
                    size = sum(data[1:17])
                    self.tables[data[0]] = _Huffman(data[1:17], data[17:17 + size])
                    data = data[17 + size:]
            elif marker == 0xdd:
                restart = int.from_bytes(data, "big")
            elif marker == 0xda:
                self._scan(data, entropy, shape, restart)
            elif 0xe0 <= marker <= 0xef or marker == 0xfe:
                self.headers.append((marker, data))
            else:
                raise ValueError(f"unsupported JPEG marker {marker:#x}")
        if not self.planes or set(self.selectors) != set(self.planes):
            raise ValueError("incomplete JPEG frame")

    def _scan(self, data: bytes, entropy: bytes, shape: tuple, restart: int) -> None:
        components = list(zip(data[1:-3:2], data[2:-3:2]))
        ss, se, approx = data[-3:]
        ah, al = divmod(approx, 16)
        if not components or not 0 <= ss <= se <= 63 or max(ah, al) > 13:
            raise ValueError("invalid JPEG scan parameters")
        interleaved = len(components) > 1
        order = []
        for c, sel in components:
            hs, vs, _ = self.sampling[c]
            dc, ac = sel >> 4, 16 + (sel & 15)
            self.selectors[c] = (dc if ss == 0 else self.selectors[c][0],
                                 ac if se else self.selectors.get(c, (dc, ac))[1])
            for iy in range(vs if interleaved else 1):
                for ix in range(hs if interleaved else 1):
                    order.append((c, hs if interleaved else 1, vs if interleaved else 1, ix, iy,
                                  self.tables.get(dc), self.tables.get(ac)))
        nx = self.nx if interleaved else math.ceil(shape[1] * hs / self.mw)
        ny = self.ny if interleaved else math.ceil(shape[0] * vs / self.mh)
        parts = iter(re.split(rb"\xff+[\xd0-\xd7]", entropy))
        for mcu in range(nx * ny):
            if mcu == 0 or (restart and mcu % restart == 0):
                chunk = next(parts, None)
                if chunk is None:
                    raise ValueError("missing JPEG restart")
                bits = _ScanBits(chunk)
                pred = dict.fromkeys(self.planes, 0)
                eob = 0
            y, x = divmod(mcu, nx)
            for c, h, v, ix, iy, dc, ac in order:
                block = self.planes[c][y * v + iy, x * h + ix]
                if ss == 0:
                    if ah:
                        block[0] |= bits.read(1) << al
                    else:
                        pred[c] += bits.signed(bits.symbol(dc))
                        block[0] = pred[c] << al
                if se == 0:
                    continue
                k = max(ss, 1)
                while k <= se and not eob:
                    run, size = divmod(bits.symbol(ac), 16)
                    if size == 0 and run != 15:
                        eob = (1 << run) + bits.read(run)
                        break
                    value = (bits.signed(size) << al) if size else 0
                    if ah:
                        # A refinement run counts zeros only. Existing nonzeros
                        # consume one correction bit each, including within EOB runs.
                        while k <= se:
                            if block[k]:
                                if bits.read(1):
                                    block[k] += (1 << al) if block[k] > 0 else -(1 << al)
                            elif run == 0:
                                break
                            else:
                                run -= 1
                            k += 1
                    else:
                        k += run
                    if k > se:
                        raise ValueError("JPEG AC run exceeds block")
                    block[k] = value
                    k += 1
                if eob:
                    if ah:
                        for k in range(k, se + 1):
                            if block[k] and bits.read(1):
                                block[k] += (1 << al) if block[k] > 0 else -(1 << al)
                    eob -= 1

    @staticmethod
    def _symbols(blocks: np.ndarray, previous_dc: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Baseline Huffman symbols and amplitude bits for a component in MCU order."""
        b = blocks.reshape(-1, 64)
        # Include DC and a trailing EOB unless coefficient 63 is nonzero.
        row, col = np.nonzero(b[:, 1:])
        indices = row * 64 + col + 1
        dc = np.arange(len(b)) * 64
        ends = dc[b[:, 63] == 0] + 63
        positions = np.sort(np.concatenate((dc, indices, ends)))
        vals = b.ravel()[positions].astype(np.int32)
        vals[positions % 64 == 0] = np.diff(b[:, 0].astype(np.int32), prepend=previous_dc)
        gaps = np.diff(positions, prepend=-1) - 1
        gaps[(positions % 64 == 0) | (vals == 0)] = 0
        zrl = gaps // 16
        offsets = np.arange(len(vals)) + np.cumsum(zrl)
        ids = np.full(len(vals) + zrl.sum(), 0xf0, np.uint16)
        size = np.frexp(np.abs(vals))[1]
        dc_entries = positions % 64 == 0
        ids[offsets] = ((gaps % 16) << 4) | size
        ids[offsets[dc_entries]] += 256
        amp = np.zeros(len(ids), np.uint32)
        amp[offsets] = np.where(vals >= 0, vals, vals + (1 << size) - 1)
        return ids, amp, offsets[np.flatnonzero(dc_entries)]

    def _chunks(self):
        """Yield component tokens in bounded strips, carrying DC predictors across strips."""
        dc_predictor = dict.fromkeys(self.planes, 0)
        rows = max(1, 1024 // self.nx)
        for top in range(0, self.ny, rows):
            height = min(rows, self.ny - top)
            streams = []
            for c, plane in self.planes.items():
                hs, vs, _ = self.sampling[c]
                strip = plane[top * vs:(top + height) * vs]
                blocks = strip.reshape(height, vs, self.nx, hs, 64).transpose(0, 2, 1, 3, 4)
                ids, amps, starts = self._symbols(blocks, dc_predictor[c])
                dc_predictor[c] = int(blocks[-1, -1, -1, -1, 0])
                dc, ac = self.selectors[c]
                streams.append((dc, ac, ids, amps, starts[::hs * vs]))
            yield streams

    @staticmethod
    def _pack_chunk(streams: list, tables: dict, carry: int, used: int) -> tuple[bytes, int, int]:
        """Scatter Huffman tokens into interleaved MCU order, retaining a partial final byte."""
        encoded = []
        for dc, ac, ids, amps, starts in streams:
            codes = np.zeros(512, np.uint32)
            lengths = np.zeros(512, np.int32)
            for key, offset in ((dc, 256), (ac, 0)):
                for symbol, (code, size) in tables[key].codes.items():
                    codes[offset + symbol] = code << (symbol & 15)
                    lengths[offset + symbol] = size + (symbol & 15)
            length = lengths[ids]
            pos = np.concatenate(([0], np.cumsum(length, dtype=np.int64)))
            per_mcu = np.diff(pos[np.append(starts, len(ids))])
            encoded.append((codes[ids] | amps, length, pos[:-1], starts, per_mcu))
        total = sum(e[-1] for e in encoded)
        dest = used + np.cumsum(total) - total
        nbits = used + int(total.sum())
        out = np.zeros((nbits + 7) // 8 + 4, np.uint8)
        out[0] = carry
        for code, length, pos, starts, per_mcu in encoded:
            shift = np.repeat(dest - pos[starts], np.diff(np.append(starts, len(pos))))
            bit = pos + shift
            # At most 16 Huffman bits plus 11 amplitude bits and 7 initial padding bits.
            word = code.astype(np.uint64) << (40 - (bit % 8) - length).astype(np.uint64)
            for i in range(5):
                np.bitwise_or.at(out, bit // 8 + i, (word >> (32 - i * 8)).astype(np.uint8))
            dest += per_mcu
        end, used = divmod(nbits, 8)
        return out[:end].tobytes().replace(b"\xff", b"\xff\x00"), int(out[end]), used

    def encode(self) -> bytes:
        """Interleave the quantized blocks into a single sequential Huffman scan."""
        def segment(marker, data):
            return b"\xff" + bytes([marker]) + (len(data) + 2).to_bytes(2, "big") + data

        # A progressive refinement table or an optimized sequential table may
        # lack a symbol introduced by this edit. Keep all sufficient input tables.
        default = io.BytesIO()
        Image.new("RGB", (8, 8)).save(default, "JPEG")
        defaults = {data[0]: _Huffman(data[1:17], data[17:]) for m, data, _ in
                    _jpeg_segments(default.getvalue()) if m == 0xc4}
        tables = dict(self.tables)
        keys = sorted({k for selectors in self.selectors.values() for k in selectors})
        sparse = {k for k in keys if k not in tables or
                  not defaults[k & 16].codes.keys() <= tables[k].codes.keys()}
        if sparse:
            for chunk in self._chunks():
                for dc, ac, ids, _, _ in chunk:
                    for key in (dc, ac):
                        if key in sparse:
                            used = ids[ids < 256] if key >= 16 else ids[ids >= 256] - 256
                            if key not in tables or not set(np.unique(used)).issubset(tables[key].codes):
                                tables[key] = defaults[(key & 16) + int(bool(key & 15))]
                                sparse.remove(key)
                if not sparse:
                    break
        dht = b"".join(bytes([k]) + tables[k].data for k in keys)
        sos = bytearray([len(self.planes)])
        for c in self.planes:
            dc, ac = self.selectors[c]
            sos.extend((c, dc * 16 + ac - 16))
        sos.extend((0, 63, 0))
        out = io.BytesIO()
        out.write(b"\xff\xd8")
        for marker, data in self.headers:
            out.write(segment(marker, data))
        out.write(segment(0xc4, dht))
        out.write(segment(0xda, sos))
        carry = used = 0
        for chunk in self._chunks():
            data, carry, used = self._pack_chunk(chunk, tables, carry, used)
            out.write(data)
        if used:
            pad = bytes([carry | ((1 << (8 - used)) - 1)])
            out.write(pad.replace(b"\xff", b"\xff\x00"))
        out.write(b"\xff\xd9")
        return out.getvalue()

    def patch(self, old: np.ndarray, new: np.ndarray, rectangles: list[PixelRect], *,
              transform: int, decode: list[float] | None) -> None:
        """FDCT the edited sample delta. Linearity retains original dequantized detail."""
        cos = np.cos(np.outer(np.arange(8), np.arange(8) + .5) * np.pi / 8) / 2
        cos[0] /= np.sqrt(2)
        for r in rectangles:
            delta = new[r.y0:r.y1, r.x0:r.x1].astype(float) - old[r.y0:r.y1, r.x0:r.x1]
            if decode is not None:
                scale = np.asarray(decode[1::2]) - decode[::2]
                delta = np.divide(delta, scale, out=np.zeros_like(delta), where=scale != 0)
            if transform and delta.shape[2] in (3, 4):
                if delta.shape[2] == 4:
                    # YCCK stores complementary RGB in its first three components.
                    delta[..., :3] *= -1
                # JPEG/JFIF YCbCr, with no level offsets for a difference signal.
                delta[..., :3] = delta[..., :3] @ np.array([[.299, -.168736, .5], [.587, -.331264, -.418688],
                                          [.114, .5, -.081312]])
            delta = np.pad(delta, ((0, -r.height % self.mh), (0, -r.width % self.mw), (0, 0)), mode="edge")
            for channel, (c, (hs, vs, qt)) in enumerate(self.sampling.items()):
                sy, sx = self.mh // (8 * vs), self.mw // (8 * hs)
                plane = delta[..., channel]
                plane = plane.reshape(plane.shape[0] // sy, sy, plane.shape[1] // sx, sx).mean(axis=(1, 3))
                by, bx = plane.shape[0] // 8, plane.shape[1] // 8
                blocks = plane.reshape(by, 8, bx, 8).transpose(0, 2, 1, 3)
                freq = (cos @ blocks @ cos.T).reshape(by, bx, 64)[..., _ZIGZAG]
                y, x = r.y0 // self.mh * vs, r.x0 // self.mw * hs
                dest = self.planes[c][y:y + by, x:x + bx]
                quantized = dest + np.rint(freq / self.quant[qt])
                dest[..., 0] = np.clip(quantized[..., 0], -1024, 1023)
                dest[..., 1:] = np.clip(quantized[..., 1:], -1023, 1023)


def raster_selection(p: Placement, rect: pymupdf.Rect) -> pymupdf.Rect:
    """Reserve the reconstruction filter footprint at the 2x display grid."""
    # MuPDF filters samples even when /Interpolate is absent. At 144 dpi a
    # changed sample near an edge can contribute to the next device pixel.
    m = p.matrix
    if (p.axis_aligned and abs(math.hypot(m.a, m.b) * 2 - p.width) < 1e-5
            and abs(math.hypot(m.c, m.d) * 2 - p.height) < 1e-5
            and abs(m.e * 2 - round(m.e * 2)) < 1e-5 and abs(m.f * 2 - round(m.f * 2)) < 1e-5):
        return rect
    outer = (rect * 2).irect
    safe = pymupdf.Rect(outer.x0 + 1, outer.y0 + 1, outer.x1 - 1, outer.y1 - 1) * .5
    return safe & rect


def inward_pixels(p: Placement, rect: pymupdf.Rect) -> PixelRect:
    """Half-open bounds of complete image pixels inside an axis-aligned selection."""
    rect = raster_selection(p, rect)
    if rect.is_empty:
        return PixelRect(0, 0, 0, 0)
    if not p.axis_aligned:
        return p.pixel_rect_for(rect)
    xs, ys = zip(*(p.page_to_pixel(pt) for pt in (rect.tl, rect.tr, rect.bl, rect.br)))
    # MuPDF Matrix operations round to float32, including on integer pixel boundaries.
    eps = 1e-4
    return PixelRect(max(0, math.ceil(min(xs) - eps)), max(0, math.ceil(min(ys) - eps)),
                     min(p.width, math.floor(max(xs) + eps)), min(p.height, math.floor(max(ys) + eps)))


def inward_mask(p: Placement, rect: pymupdf.Rect, pr: PixelRect) -> np.ndarray | None:
    """For a skewed placement, test the entire pixel footprint against all four edges."""
    if p.axis_aligned:
        return None
    rect = raster_selection(p, rect)
    x = (np.arange(pr.x0, pr.x1) + .5) / p.width
    y = (np.arange(pr.y0, pr.y1)[:, None] + .5) / p.height
    m = p.matrix
    cx, cy = x * m.a + y * m.c + m.e, x * m.b + y * m.d + m.f
    hx = .5 * (abs(m.a) / p.width + abs(m.c) / p.height)
    hy = .5 * (abs(m.b) / p.width + abs(m.d) / p.height)
    return (cx - hx >= rect.x0) & (cx + hx <= rect.x1) & (cy - hy >= rect.y0) & (cy + hy <= rect.y1)


def _encode_jpx(pixels: np.ndarray) -> bytes:
    """Reversible JPEG 2000 of the original decoder's component samples."""
    n = pixels.shape[2] if pixels.ndim == 3 else 1
    image = Image.fromarray(pixels.squeeze(axis=2) if n == 1 and pixels.ndim == 3 else pixels,
                            {1: "L", 3: "RGB", 4: "CMYK"}[n])
    buf = io.BytesIO()
    image.save(buf, format="JPEG2000", irreversible=False, mct=int(n == 3))
    return buf.getvalue()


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
        data = np.packbits(g >= 128, axis=1).tobytes()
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


def jpeg_surfaces(page):
    """Map a lossless editing surface to its original JPEG and enclosing Form."""
    forms = {}
    for info in page.get_images(full=True):
        if info[9] and info[7] in ("PdfPatchStock", "PdfPatchSurface"):
            forms.setdefault(info[9], {})[info[7]] = info[0]
    return {parts["PdfPatchSurface"]: (parts["PdfPatchStock"], form)
            for form, parts in forms.items() if len(parts) == 2}


def local_jpeg_form(doc, stock, surface, samples):
    """Retain the original JPEG renderer outside changed native sample runs."""
    original = decode_pixels(doc, stock)
    mask = np.any(samples != original, axis=2)
    h, w = mask.shape
    # Use an integer-coordinate clip; disjoint edits on later lines leave the
    # stock renderer and its native JPEG downsampling active between the lines.
    chunks = [f"/PdfPatchStock Do\nq {1/w:.12g} 0 0 {1/h:.12g} 0 0 cm\n"]
    active = {}
    for y in range(h+1):
        runs = set() if y == h else set(map(tuple, np.flatnonzero(np.diff(np.pad(mask[y], 1))).reshape(-1, 2)))
        for left, right in active.keys()-runs:
            top = active.pop((left, right))
            chunks.append(f"{left} {h-y} {right-left} {y-top} re\n")
        for run in runs-active.keys():
            active[run] = y
    chunks.append(f"W n {w} 0 0 {h} 0 0 cm /PdfPatchSurface Do Q")
    return new_stream_object(doc, "<< /Type/XObject /Subtype/Form /BBox[0 0 1 1] "
                             f"/Resources<< /XObject<< /PdfPatchStock {stock} 0 R /PdfPatchSurface {surface} 0 R >> >> >>",
                             "".join(chunks).encode(), compress=True)


def image_calls(page):
    """Yield one content-stream path per painted image, including repeated Forms."""
    from . import reflow

    doc = page.parent

    def walk(owner, data, resources, path, seen):
        info = _read_xobject_dict(doc, *resources)
        if info is None:
            return
        refs = {name: val[1] for name, val in info[2] if isinstance(val, tuple) and val[0] == "ref"}
        for op, args, _ in reflow._operators(page, data, None if owner == page.xref else owner):
            if op != "Do" or not args:
                continue
            _, raw, start = args[-1]
            xref = refs.get(raw.decode("latin-1"))
            if not xref:
                continue
            step = (owner, data, resources, start, len(raw))
            subtype = doc.xref_get_key(xref, "Subtype")[1]
            if subtype == "/Image":
                yield xref, (*path, step)
            elif subtype == "/Form" and xref not in seen:
                nested = _find_resources(doc, xref, inherit=False)
                yield from walk(xref, doc.xref_stream(xref), resources if nested[0] == "null" else nested,
                                (*path, step), seen | {xref})
    yield from walk(page.xref, page.read_contents(), _find_resources(doc, page.xref, inherit=True), (), set())


def repoint_image_call(page, path, new_xref):
    """Give only one Do invocation its own resource, cloning its containing Forms."""
    doc = page.parent
    for owner, data, resources, start, length in reversed(path):
        name = f"/PdfPatchPaint{new_xref}"
        entries = _read_xobject_dict(doc, *resources)[2]
        while any(key == name for key, _ in entries):
            name += "_"
        xobj = _serialize_pdf_value(("dict", [*entries, (name, ("ref", new_xref))]))
        rt, rv = resources
        private = doc.get_new_xref()
        doc.update_object(private, doc.xref_object(int(rv.split()[0])) if rt == "xref" else rv)
        doc.xref_set_key(private, "XObject", xobj)
        edited = data[:start] + name.encode() + data[start+length:]
        if owner == page.xref:
            doc.xref_set_key(owner, "Resources", f"{private} 0 R")
            page.set_contents(new_stream_object(doc, "<<>>", edited, compress=True))
        else:
            new_xref = clone_stream_object(doc, owner)
            doc.xref_set_key(new_xref, "Resources", f"{private} 0 R")
            doc.update_stream(new_xref, edited)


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


_last_image_changes = ContextVar("pdf_patch_last_image_changes", default=None)


def changed_region(xref: int, *, doc: pymupdf.Document | None = None) -> list[PixelRect]:
    """Image-space rectangles of the last write to this xref on the working document."""
    changes = _last_image_changes.get() if doc is None else getattr(doc, "_pdf_patch_changes", {})
    return list((changes or {}).get(xref, ()))


def _mcu_rects(mask: np.ndarray, mw: int, mh: int) -> list[PixelRect]:
    """Merge adjacent changed MCUs without filling gaps between independent edits."""
    h, w = mask.shape
    dirty = np.logical_or.reduceat(mask, np.arange(0, h, mh), axis=0)
    dirty = np.logical_or.reduceat(dirty, np.arange(0, w, mw), axis=1)
    result = []
    active = {}
    for y, row in enumerate(dirty):
        runs = np.flatnonzero(np.diff(np.r_[False, row, False])).reshape(-1, 2)
        previous, active = active, {}
        for start, stop in runs:
            key = int(start * mw), min(w, int(stop * mw))
            active[key] = previous.pop(key, y * mh)
        result.extend(PixelRect(x0, top, x1, y * mh) for (x0, x1), top in previous.items())
    result.extend(PixelRect(x0, top, x1, h) for (x0, x1), top in active.items())
    return result


def _changed_boxes(mask: np.ndarray, patches: list[PixelRect] | None) -> list[PixelRect]:
    h, w = mask.shape
    boxes = []
    for p in patches or [PixelRect(0, 0, w, h)]:
        sub = mask[p.y0:p.y1, p.x0:p.x1]
        rows = np.flatnonzero(sub.any(axis=1))
        if rows.size:
            cols = np.flatnonzero(sub.any(axis=0))
            box = PixelRect(int(cols[0]) + p.x0, int(rows[0]) + p.y0,
                            int(cols[-1]) + p.x0 + 1, int(rows[-1]) + p.y0 + 1)
            if box not in boxes:
                boxes.append(box)
    if patches:
        for p in patches:
            mask[p.y0:p.y1, p.x0:p.x1] = False
        if mask.any():
            raise ValueError("modified samples outside supplied image patches")
    return boxes


def log_image_changes(doc: pymupdf.Document, xref: int, p: Placement, entries: list[dict]) -> None:
    """Associate each changed rectangle with the selection(s) which touched it."""
    regions = changed_region(xref, doc=doc)
    if not regions:
        return
    mx = my = 1
    if doc.xref_get_key(xref, "Filter")[1] == "/DCTDecode":
        with Image.open(io.BytesIO(doc.xref_stream_raw(xref))) as image:
            if image.layers > 1:
                mx = 8 * max(c[1] for c in image.layer)
                my = 8 * max(c[2] for c in image.layer)
            else:
                mx = my = 8
    for entry in entries:
        for selection in entry.get("selections", [entry["rect"]]):
            b = p.pixel_rect_for(pymupdf.Rect(selection))
            for region in regions:
                clipped = PixelRect(max(region.x0, b.x0 // mx * mx), max(region.y0, b.y0 // my * my),
                                    min(region.x1, -(-b.x1 // mx) * mx), min(region.y1, -(-b.y1 // my) * my))
                if not clipped.is_empty():
                    record = {"xref": xref, "pixels": [clipped.x0, clipped.y0, clipped.x1, clipped.y1],
                              "page_rect": list(p.page_rect_of(clipped))}
                    changes = entry.setdefault("changes", [])
                    if record not in changes:
                        changes.append(record)


def write_raster_log(doc: pymupdf.Document, entries: list[dict]) -> None:
    """Qualify the RDF log membership statement with its exact image geometry."""
    from . import provenance

    if not any(entry.get("changes") for entry in entries):
        provenance.write_log(doc, entries)
        return
    xmp = doc.get_xml_metadata() or ""
    for entry in entries:
        merged = provenance.merged_xmp(xmp, [entry])
        if changes := entry.get("changes"):
            # rdf:ID reifies this exact Seq membership. Standoff qualifiers preserve
            # the original five literal properties and their existing XMP consumers.
            ident = "edit-" + uuid.uuid4().hex
            pos = merged.rindex('<rdf:li rdf:parseType="Resource">')
            merged = merged[:pos] + merged[pos:].replace("<rdf:li ", f'<rdf:li rdf:ID="{ident}" ', 1)
            pos = merged.rindex("</rdf:RDF>")
            geometry = json.dumps(changes, separators=(",", ":"), allow_nan=False)
            qualifier = (f'<rdf:Description rdf:about="#{ident}" xmlns:pdfpatch="{provenance.NS}">'
                         f'<pdfpatch:changedRegion>{geometry}</pdfpatch:changedRegion></rdf:Description>')
            merged = merged[:pos] + qualifier + merged[pos:]
        xmp = merged
    if entries:
        doc.set_xml_metadata(xmp)


def reencode_in_place(
    doc: pymupdf.Document,
    xref: int,
    pixels: np.ndarray,
    *,
    target_xref: int | None = None,
    patches: list[PixelRect] | None = None,
    exact_samples: bool = False,
) -> str:
    """Replace the samples of image `xref` (or write a copy into `target_xref`) with `pixels`
    (decoded values, Decode already applied), re-encoded with parameters matched to `xref`:
      stencil -> stencil mask (Flate)
      Indexed -> re-quantized to original palette, original /ColorSpace preserved (Flate)
      1bpc    -> CCITT G4 (lossless, /Decode [1 0] preserved)
      DCT     -> JPEG (Gray/RGB/CMYK incl. Adobe APP14) with original qtables + subsampling
      JPX     -> smaller of reversible JPEG 2000 and Flate
      else    -> Flate (lossless, ICCBased/CalRGB/CalGray/Lab preserved)
    Returns the encoding used. With incremental saving the old samples stay in the
    previous revision only.
    """
    dst_xref = xref if target_xref is None else target_xref
    regions = []
    encoding = _write_image(doc, xref, dst_xref, pixels, patches, regions, exact_samples)
    if not hasattr(doc, "_pdf_patch_changes"):
        doc._pdf_patch_changes = {}
    doc._pdf_patch_changes[dst_xref] = regions
    _last_image_changes.set(doc._pdf_patch_changes)
    return encoding


def _write_image(doc: pymupdf.Document, xref: int, dst_xref: int, pixels: np.ndarray,
                 patches: list[PixelRect] | None, regions: list[PixelRect], exact_samples: bool) -> str:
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
    original = decode_pixels(doc, xref)
    if original.shape != (h, w, n):
        raise ValueError("replacement must match the decoded image geometry")
    changed = np.any(original != pixels.reshape(h, w, n), axis=2)
    boxes = _changed_boxes(changed.copy() if patches else changed, patches)
    regions.extend(boxes)
    if imagemask:
        bits = g >= 128  # samples are paint coverage inverted: 255 = no paint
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
    if bpc == 1 and n == 1 and filters != ["JPXDecode"]:
        inv_dec = _is_inverted_decode(doc, xref, 1)
        cs = colorspace_entry(doc, xref, 1)
        dec_str = " /Decode [1 0]" if inv_dec else ""
        packed = np.packbits(g >= 128 if inv_dec else g < 128, axis=1)
        pil_im = Image.frombytes("1", (w, h), packed)
        tb = io.BytesIO()
        pil_im.save(tb, "TIFF", compression="group4", tiffinfo={278: h})
        tb.seek(0)
        tif = Image.open(tb)
        off, cnt = tif.tag_v2[273][0], tif.tag_v2[279][0]
        doc.update_object(dst_xref, head + f" /ColorSpace {cs} /BitsPerComponent 1{dec_str} >>")
        doc.update_stream(dst_xref, tb.getvalue()[off:off + cnt], compress=False)
        doc.xref_set_key(dst_xref, "Filter", "/CCITTFaxDecode")
        doc.xref_set_key(dst_xref, "DecodeParms", f"<< /K -1 /Columns {w} /Rows {h} >>")
        return "ccitt-g4"
    cs = colorspace_entry(doc, xref, n)
    # A translated glyph rarely occupies a whole JPEG block. Even one quantized
    # coefficient can alter a stationary exterior sample. Store the edited decode
    # reversibly for a rigid move; the original JPEG remains in the prior revision.
    if filters and filters[-1] == "DCTDecode" and not exact_samples:
        if boxes:
            raw = doc.xref_stream_raw(xref)
            for wrapper in filters[:-1]:
                if wrapper == "ASCII85Decode":
                    raw = base64.a85decode(raw.strip().removesuffix(b"~>"))
                elif wrapper == "ASCIIHexDecode":
                    encoded = b"".join(raw.strip().removesuffix(b">").split())
                    raw = bytes.fromhex((encoded + b"0" * (len(encoded) % 2)).decode("ascii"))
                elif wrapper == "FlateDecode":
                    raw = zlib.decompress(raw)
                else:
                    raise ValueError(f"unsupported JPEG wrapper /{wrapper}")
            coeffs = _JpegCoefficients(raw, original.shape)
            regions[:] = _mcu_rects(changed, coeffs.mw, coeffs.mh)
            jp = Image.open(io.BytesIO(raw))
            transform = jp.info.get("adobe_transform", int(n == 3 and list(coeffs.planes) != [82, 71, 66]))
            # DecodeParms is an array for a filter chain. Preserve the DCT
            # parameters when removing the preceding transport filters.
            kind, parms = doc.xref_get_key(xref, "DecodeParms")
            if kind == "array":
                array, _ = _parse_pdf_value(_tokenize_pdf(parms), 0)
                parms = _serialize_pdf_value(array[-1])
            resolved = doc.xref_object(int(parms.split()[0])) if parms.endswith(" R") else parms
            ct = re.search(r"/ColorTransform\s+(\d+)", resolved)
            if ct:
                transform = int(ct[1])
            coeffs.patch(original, pixels.reshape(h, w, n), regions,
                         transform=transform, decode=_decode_array(doc, xref))
            jb = coeffs.encode()
        if dst_xref != xref:
            doc.update_object(dst_xref, "<<>>")
            doc.xref_copy(xref, dst_xref)
        if boxes:
            # Keep APP markers and the PDF image dictionary (including color
            # transform, ICC profile, Decode and Interpolate) exactly as supplied.
            doc.update_stream(dst_xref, jb, compress=False)
            doc.xref_set_key(dst_xref, "Filter", "/DCTDecode")
            if parms != "null":
                doc.xref_set_key(dst_xref, "DecodeParms", parms)
        return "jpeg-cmyk-same-qtables" if n == 4 else "jpeg-same-qtables"
    if filters == ["JPXDecode"] and n in (1, 3, 4) and _has_openjpeg():
        if not boxes:
            if dst_xref != xref:
                doc.update_object(dst_xref, "<<>>")
                doc.xref_copy(xref, dst_xref)
            return "jpx"
        jb = _encode_jpx(pixels)
        lossless = zlib.compress(memoryview(np.ascontiguousarray(pixels)))
        use_jpx = len(jb) <= len(lossless)
        doc.update_object(dst_xref, head + f" /ColorSpace {cs} /BitsPerComponent 8 >>")
        doc.update_stream(dst_xref, jb if use_jpx else lossless, compress=False)
        doc.xref_set_key(dst_xref, "Filter", "/JPXDecode" if use_jpx else "/FlateDecode")
        return "jpx" if use_jpx else "flate"
    data = zlib.compress(memoryview(np.ascontiguousarray(pixels)))
    doc.update_object(dst_xref, head + f" /ColorSpace {cs} /BitsPerComponent 8 >>")
    doc.update_stream(dst_xref, data, compress=False)
    doc.xref_set_key(dst_xref, "Filter", "/FlateDecode")
    return "flate"


def reencode_for_page(
    doc: pymupdf.Document,
    page: pymupdf.Page,
    xref: int,
    pixels: np.ndarray,
    *, patches: list[PixelRect] | None = None, exact_samples: bool = False,
) -> tuple[int, str]:
    """Re-encode `xref` for `page`, cloning and re-pointing only `page` if `xref` is shared."""
    options = {"exact_samples": True} if exact_samples else {}
    users = image_users(doc, xref)
    if len(users) > 1 or (users and any(u != page.number for u in users)):
        new_xref = doc.get_new_xref()
        enc = reencode_in_place(doc, xref, pixels, target_xref=new_xref, patches=patches, **options)
        if not repoint_page_image(doc, page, xref, new_xref):
            raise RuntimeError(f"failed to re-point shared image xref {xref} on page {page.number + 1}")
        return new_xref, enc
    return xref, reencode_in_place(doc, xref, pixels, patches=patches, **options)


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


def redact_text_only(page: pymupdf.Page, rects) -> None:
    """Remove text objects inside `rects`; keep images, line art and every annotation.

    MuPDF's redaction also deletes link annotations that overlap a redaction box. The page's
    original /Annots entry is restored afterwards, so the same link objects stay referenced
    (unchanged bytes, so receipt verification sees no annotation change).
    """
    doc = page.parent
    kind, value = doc.xref_get_key(page.xref, "Annots")
    array_xref = int(value.split()[0]) if kind == "xref" else 0
    array_source = doc.xref_object(array_xref, compressed=True) if array_xref else None
    for r in rects:
        page.add_redact_annot(pymupdf.Rect(r), fill=False, cross_out=False)
    page.apply_redactions(
        images=pymupdf.PDF_REDACT_IMAGE_NONE,
        graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
        text=pymupdf.PDF_REDACT_TEXT_REMOVE,
    )
    if array_xref:
        doc.update_object(array_xref, array_source)
        doc.xref_set_key(page.xref, "Annots", value)
    else:
        doc.xref_set_key(page.xref, "Annots", value if kind != "null" else "null")


def swap_hidden_text(page: pymupdf.Page, rect: pymupdf.Rect, new_text: str, *, inset: float = 0.4) -> None:
    """Remove text objects inside `rect` without touching images or line art, then
    insert `new_text` as invisible text (render mode 3) fitted to the rect."""
    _materialize_page_resources(page)
    r = pymupdf.Rect(rect) + (inset, inset, -inset, -inset)
    redact_text_only(page, [r])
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


def write_upright_text(page: pymupdf.Page, origin: pymupdf.Point, text: str, font: pymupdf.Font,
                       size: float, *, scale_x: float = 1.0, color=None, render_mode: int = 0) -> None:
    """Write display-horizontal text at an unrotated, crop-relative baseline origin."""
    if (render_mode == 3 and text.isascii() and font.name == "Helvetica"
            and font.buffer == pymupdf.Font("helv").buffer):
        # TextWriter embeds even a standard face. Subset the built-in program
        # before appending it; a supplied document font retains its own metrics.
        from .fonts import subset_font
        font = subset_font("helv", text)
    # TextWriter translates by the top crop margin in PDF's y-up space.
    # Offset the unrotated pen so the effective translation is the bottom margin.
    crop = page.cropbox
    pen = origin + (0, crop.y0 - (page.mediabox.height - crop.y1))
    transform = pymupdf.Matrix(scale_x, 1) * pymupdf.Matrix(page.rotation)
    tw = pymupdf.TextWriter(page.rect)
    tw.append(pen, text, font=font, fontsize=size)
    _materialize_page_resources(page)
    page.wrap_contents()
    tw.write_text(page, color=color, render_mode=render_mode, morph=(pen, transform))


def insert_hidden_text(page: pymupdf.Page, rect: pymupdf.Rect, text: str, *, render_mode: int = 3,
                       font: pymupdf.Font | None = None) -> None:
    """Insert `text` horizontally stretched to fill `rect` (unrotated page space), invisible by default."""
    from .fonts import subset_font

    # Measure with the same font that TextWriter embeds, including for CJK subsets.
    r = rect_to_displayed(page, rect)
    if font is None:
        font = pymupdf.Font("helv") if text.isascii() else subset_font("korea", text)
    fs = max(r.height * 0.85, 1.0)
    natural = font.text_length(text, fontsize=fs) or 1.0
    origin = pymupdf.Point(r.x0, r.y1 - r.height * 0.18) * page.derotation_matrix
    write_upright_text(page, origin, text, font, fs, scale_x=r.width / natural, render_mode=render_mode)


def _page_is_scanned(page: pymupdf.Page) -> bool:
    """Return True when image placements cover at least 85% of the page crop box."""
    from .geometry import page_box

    pr = page_box(page)
    area = abs(pr)
    if area <= 0:
        return False
    rects = [pymupdf.Rect(i["bbox"]) & pr for i in page.get_image_info()]
    rects = [r for r in rects if not r.is_empty]
    if not rects or sum(abs(r) for r in rects) < 0.85 * area:
        return False
    if len(rects) == 1:
        return True
    n = 100
    grid = np.zeros((n, n), bool)
    w, h = pr.width or 1.0, pr.height or 1.0
    for r in rects:
        x0, x1 = int(r.x0 / w * n), int(math.ceil(r.x1 / w * n))
        y0, y1 = int(r.y0 / h * n), int(math.ceil(r.y1 / h * n))
        grid[y0:y1, x0:x1] = True
    return float(grid.mean()) >= 0.85


def open_copy(src: str, dst: str, *, operation: str | None = None) -> pymupdf.Document:
    """Copy src to dst and open dst for incremental editing (input is never modified).

    Enforces `pdfsec` policy (password protection, DocMDP certification, and owner-password
    permission bits) before creating or modifying `dst`.
    """
    import warnings
    from . import pdfsec

    if os.path.abspath(src) == os.path.abspath(dst) or (os.path.exists(dst) and os.path.samefile(src, dst)):
        raise ValueError("refusing to edit the input file in place")
    # Preserve standard FileNotFoundError/OSError semantics before opening with PyMuPDF.
    with open(src, "rb"):
        pass

    # Callers name their operation; an unnamed caller gets the strictest editing rule.
    eff_op = operation if operation is not None else pdfsec.OP_MODIFY
    with pymupdf.open(src) as probe:
        info = pdfsec.inspect(probe)
        if (
            eff_op in (pdfsec.OP_FILL, pdfsec.OP_STAMP)
            and not info["needs_pass"]
            and not pdfsec.check(info, pdfsec.OP_RASTER_EDIT).allowed
            and probe.page_count > 0
            and all(_page_is_scanned(probe[i]) for i in range(probe.page_count))
        ):
            eff_op = pdfsec.OP_RASTER_EDIT
        decision = pdfsec.enforce(info, eff_op, incremental=True)

    shutil.copyfile(src, dst)
    doc = pymupdf.open(dst)
    doc._pdf_patch_sec = info
    doc._pdf_patch_sec_op = eff_op
    doc._pdf_patch_sec_warnings = list(decision.warnings)
    doc._pdf_patch_sec_warning_codes = list(decision.warning_codes)
    pdfsec._record_warnings(decision.warnings)
    if decision.warnings:
        for msg in decision.warnings:
            warnings.warn(msg, pdfsec.SignedDocumentWarning, stacklevel=2)
    return doc


def save_incremental(doc: pymupdf.Document) -> None:
    """Save `doc` incrementally, preserving original bytes, encryption, and security policy."""
    import warnings
    from . import pdfsec

    had_sec = hasattr(doc, "_pdf_patch_sec")
    info = getattr(doc, "_pdf_patch_sec", None)
    if info is None:
        info = pdfsec.inspect(doc)
    if getattr(doc, "_pdf_patch_changes", None):
        eff_op = pdfsec.OP_RASTER_EDIT
    else:
        eff_op = getattr(doc, "_pdf_patch_sec_op", None) or pdfsec.OP_FILL
    decision = pdfsec.enforce(info, eff_op, incremental=True)
    pdfsec._record_warnings(decision.warnings)
    if not had_sec and decision.warnings:
        for msg in decision.warnings:
            warnings.warn(msg, pdfsec.SignedDocumentWarning, stacklevel=2)
    doc.save(doc.name, incremental=True, encryption=pymupdf.PDF_ENCRYPT_KEEP, deflate=True)
