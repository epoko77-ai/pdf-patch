"""Verify a submitted PDF against its embedded (or reference) agency policy.

Checks performed:
  1. Incremental revision integrity: locates the revision prefix whose SHA-256 equals
     `pdfpatch:PolicyBase`, detects stripped history (full rewrite), and detects
     removed or altered `pdfpatch:Policy` / `pdfpatch:PolicyBase` metadata.
  2. Pixel verification: renders every page of the policy revision and final file with
     MuPDF (default 2x zoom) and requires pixel identity outside the dilated union of
     allowed field rects (allowing matched-qtable JPEG/JPX re-encode rounding only on
     pages where a lossy image stream actually changed). Writes a diff-highlight PNG
     when requested.
  3. Provenance log audit: ensures every `pdfpatch:Log` entry appended after the policy
     revision lies inside an allowed field rect.
  4. Field completion & format check: verifies required fields are non-empty (via
     AcroForm value, extracted visible/hidden text, or added ink inside the rect) and
     validates extractable values against field kind/pattern/max_len rules.

Privacy invariant: field values are NEVER printed, logged, or stored in the report.
"""

from __future__ import annotations

import hashlib
import math
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pymupdf
from PIL import Image

from . import policy as pol_mod
from .geometry import rect_from_displayed, rect_to_displayed
from .policy import Policy, PolicyField

_LOSSY_FILTERS = frozenset({"DCTDecode", "JPXDecode"})
_UNCHECKED_WIDGET_VALUES = frozenset({"", "off", "false", "0", "no"})


@dataclass
class _Revision:
    index: int
    eof_offset: int
    open_end: int
    candidate_hashes: dict[int, str]
    meta: dict | None = None
    readable: bool = True


def _scan_revisions(raw: bytes) -> list[_Revision]:
    """Scan PDF bytes for `%%EOF` incremental revision boundaries and hash all candidate prefixes."""
    markers: list[tuple[int, int, list[int]]] = []
    pos = 0
    n = len(raw)
    while True:
        idx = raw.find(b"%%EOF", pos)
        if idx == -1:
            break
        at_line_start = idx == 0 or raw[idx - 1 : idx] in (b"\n", b"\r")
        after = idx + 5
        valid_after = after == n or raw[after : after + 1] in (b"\r", b"\n", b" ", b"\t")
        if at_line_start and valid_after:
            lookback = raw[max(0, idx - 512) : idx]
            if b"startxref" in lookback:
                ws_end = after
                while ws_end < n and raw[ws_end : ws_end + 1] in (b" ", b"\t"):
                    ws_end += 1
                nl_start = ws_end
                while ws_end < n and raw[ws_end : ws_end + 1] in (b"\r", b"\n"):
                    ws_end += 1
                cands = list(range(after, ws_end + 1))
                open_end = min(nl_start + 1, ws_end) if ws_end > nl_start else after
                markers.append((idx, open_end, cands))
                pos = ws_end
                continue
        pos = after

    if not markers:
        return []

    # Single streaming SHA-256 pass over `raw` for all candidate prefix lengths.
    all_ends = sorted({end for _, _, cands in markers for end in cands})
    hasher = hashlib.sha256()
    prev = 0
    digest_by_end: dict[int, str] = {}
    for end in all_ends:
        if end > prev:
            hasher.update(raw[prev:end])
            prev = end
        digest_by_end[end] = hasher.hexdigest()

    revs: list[_Revision] = []
    for i, (eof_idx, open_end, cands) in enumerate(markers):
        rev_hashes = {end: digest_by_end[end] for end in cands}
        rev = _Revision(index=i, eof_offset=eof_idx, open_end=open_end, candidate_hashes=rev_hashes)
        try:
            with pymupdf.open(stream=raw[:open_end], filetype="pdf") as doc:
                rev.meta = pol_mod.parse_xmp(doc.get_xml_metadata() or "")
        except Exception:  # noqa: BLE001
            rev.readable = False
        revs.append(rev)
    return [r for r in revs if r.readable]


def _policy_rules_equal(a: Policy, b: Policy) -> bool:
    return (
        a.version == b.version
        and a.issuer == b.issuer
        and [f.to_dict() for f in a.fields] == [f.to_dict() for f in b.fields]
    )


def _extract_single_policy(meta: dict) -> tuple[Policy | None, str | None]:
    """Return `(policy, error_message)` from parsed XMP metadata."""
    if meta["parse_error"]:
        return None, f"malformed XMP metadata: {meta['parse_error']}"
    policies = meta["policies"]
    if not policies:
        return None, None
    unique = list(dict.fromkeys(policies))
    if len(unique) > 1:
        return None, "multiple conflicting pdfpatch:Policy entries in XMP"
    try:
        return Policy.from_json(unique[0]), None
    except ValueError as exc:
        return None, f"invalid pdfpatch:Policy JSON: {exc}"


def _extract_single_base(meta: dict) -> tuple[str | None, str | None]:
    """Return `(sha256_hex, error_message)` from parsed XMP metadata."""
    if meta["parse_error"]:
        return None, f"malformed XMP metadata: {meta['parse_error']}"
    bases = meta["policy_bases"]
    if not bases:
        return None, None
    unique = list(dict.fromkeys(bases))
    if len(unique) > 1:
        return None, "multiple conflicting pdfpatch:PolicyBase entries in XMP"
    digest = unique[0].lower()
    if not pol_mod._SHA256_RE.fullmatch(digest):
        return None, "invalid pdfpatch:PolicyBase digest"
    return digest, None


def _image_filters(doc: pymupdf.Document, xref: int) -> list[str]:
    try:
        ft, fv = doc.xref_get_key(xref, "Filter")
    except Exception:  # noqa: BLE001
        return []
    if ft == "name":
        return [fv.lstrip("/")]
    if ft == "array":
        return [tok.lstrip("/") for tok in fv.strip("[]").replace("/", " /").split() if tok.startswith("/")]
    return []


def _lossy_image_hashes(doc: pymupdf.Document, page: pymupdf.Page) -> list[str]:
    hashes: list[str] = []
    seen: set[int] = set()
    for info in page.get_image_info(xrefs=True):
        xref = int(info.get("xref", 0) or 0)
        if not xref or xref in seen:
            continue
        seen.add(xref)
        filters = _image_filters(doc, xref)
        if any(f in _LOSSY_FILTERS for f in filters):
            try:
                stream = doc.xref_stream_raw(xref)
            except Exception:  # noqa: BLE001
                stream = b""
            hashes.append(hashlib.sha256(stream).hexdigest())
    hashes.sort()
    return hashes


def _page_has_reencoded_lossy_image(
    base_doc: pymupdf.Document,
    bp: pymupdf.Page,
    final_doc: pymupdf.Document,
    fp: pymupdf.Page,
) -> bool:
    base_hashes = _lossy_image_hashes(base_doc, bp)
    if not base_hashes:
        return False
    final_hashes = _lossy_image_hashes(final_doc, fp)
    return base_hashes != final_hashes


def _diff_regions(
    bad: np.ndarray,
    diff: np.ndarray,
    page: pymupdf.Page,
    zoom: float,
) -> tuple[list[dict], list[tuple[int, int, int, int]]]:
    """Cluster violating pixels into tight bounding boxes in both unrotated page and pixel spaces."""
    k = max(3, int(round(4.0 * zoom)))
    if k % 2 == 0:
        k += 1
    clustered = cv2.dilate(bad.astype(np.uint8), np.ones((k, k), np.uint8))
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(clustered, connectivity=8)
    regions: list[dict] = []
    px_boxes: list[tuple[int, int, int, int]] = []
    for lbl in range(1, n_labels):
        bx = int(stats[lbl, cv2.CC_STAT_LEFT])
        by = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        sub_bad = bad[by : by + bh, bx : bx + bw] & (labels[by : by + bh, bx : bx + bw] == lbl)
        ys, xs = np.nonzero(sub_bad)
        if len(ys) == 0:
            continue
        px0 = bx + int(xs.min())
        py0 = by + int(ys.min())
        px1 = bx + int(xs.max()) + 1
        py1 = by + int(ys.max()) + 1
        sub_diff = diff[by : by + bh, bx : bx + bw][sub_bad]
        disp_rect = pymupdf.Rect(px0 / zoom, py0 / zoom, px1 / zoom, py1 / zoom)
        unrot = rect_from_displayed(page, disp_rect)
        regions.append({
            "page": page.number + 1,
            "rect": [round(float(v), 2) for v in unrot],
            "pixels": int(len(ys)),
            "max_diff": int(sub_diff.max()),
        })
        px_boxes.append((px0, py0, px1, py1))
    regions.sort(key=lambda r: (r["rect"][1], r["rect"][0]))
    return regions, px_boxes


def _render_diff_png(
    final_rgb: np.ndarray,
    bad: np.ndarray,
    allowed_px_boxes: list[tuple[int, int, int, int]],
    bad_px_boxes: list[tuple[int, int, int, int]],
    out_path: str,
) -> None:
    vis = final_rgb.copy()
    h, w = vis.shape[:2]
    # Highlight exact violating pixels in translucent bright red.
    if bad.any():
        red = np.array([255, 40, 40], dtype=np.float32)
        vis[bad] = np.clip(vis[bad].astype(np.float32) * 0.4 + red * 0.6, 0, 255).astype(np.uint8)
    # Outline allowed policy rects in green for visual reference.
    for x0, y0, x1, y1 in allowed_px_boxes:
        cv2.rectangle(vis, (x0, y0), (max(x0, x1 - 1), max(y0, y1 - 1)), (0, 160, 0), 2)
    # Draw bold red boxes around each unauthorized change region.
    pad = 4
    for x0, y0, x1, y1 in bad_px_boxes:
        rx0 = max(0, x0 - pad)
        ry0 = max(0, y0 - pad)
        rx1 = min(w - 1, x1 + pad)
        ry1 = min(h - 1, y1 + pad)
        cv2.rectangle(vis, (rx0, ry0), (rx1, ry1), (220, 0, 0), 3)
    parent = Path(out_path).parent
    if str(parent):
        parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(vis).save(out_path)


def _extract_spans_in_rect(page: pymupdf.Page, rect: pymupdf.Rect) -> list[tuple[pymupdf.Rect, str, int]]:
    """Return `(bbox, text, line_idx)` for text spans overlapping `rect` (unrotated page space)."""
    r_clip = rect + (-0.5, -0.5, 0.5, 0.5)
    info = page.get_text("dict", clip=r_clip)
    out: list[tuple[pymupdf.Rect, str, int]] = []
    line_idx = 0
    for block in info.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            line_idx += 1
            for span in line.get("spans", []):
                txt = span.get("text", "")
                if not txt.strip():
                    continue
                sb = pymupdf.Rect(span["bbox"])
                if sb.is_empty:
                    continue
                inter = sb & r_clip
                cx, cy = (sb.x0 + sb.x1) / 2.0, (sb.y0 + sb.y1) / 2.0
                center_in = r_clip.x0 <= cx <= r_clip.x1 and r_clip.y0 <= cy <= r_clip.y1
                if not center_in and (inter.is_empty or abs(inter) / max(abs(sb), 1e-6) < 0.5):
                    continue
                out.append((sb, txt, line_idx))
    return out


def _extract_added_text(bp: pymupdf.Page, fp: pymupdf.Page, rect: pymupdf.Rect) -> str:
    """Extract text inside `rect` that was added between `bp` and `fp`."""
    base_spans = _extract_spans_in_rect(bp, rect)
    final_spans = _extract_spans_in_rect(fp, rect)
    used_base = [False] * len(base_spans)
    lines: dict[int, list[str]] = {}
    for sb, txt, lidx in final_spans:
        stripped = txt.strip()
        matched = False
        for bi, (bb, btxt, _) in enumerate(base_spans):
            if used_base[bi]:
                continue
            if btxt.strip() == stripped and max(abs(a - b) for a, b in zip(sb, bb)) <= 2.0:
                used_base[bi] = True
                matched = True
                break
        if not matched:
            lines.setdefault(lidx, []).append(txt)
    parts = ["".join(segs).strip() for _, segs in sorted(lines.items())]
    return " ".join(p for p in parts if p).strip()


def _extract_widget_value(fp: pymupdf.Page, pf: PolicyField) -> tuple[bool, object]:
    """Return `(found, value)` for any AcroForm widget matching `pf.rect` on `fp`."""
    target = pymupdf.Rect(pf.rect)
    best_widget = None
    best_overlap = 0.0
    for w in fp.widgets() or ():
        wr = pymupdf.Rect(w.rect)
        inter = wr & target
        if inter.is_empty:
            continue
        denom = min(abs(wr), abs(target))
        ratio = abs(inter) / denom if denom > 0 else 0.0
        cx, cy = (wr.x0 + wr.x1) / 2.0, (wr.y0 + wr.y1) / 2.0
        center_in = target.x0 <= cx <= target.x1 and target.y0 <= cy <= target.y1
        if (ratio >= 0.5 or center_in) and ratio >= best_overlap:
            best_overlap = ratio
            best_widget = w
    if best_widget is None:
        return False, None
    if pf.kind == "checkbox" or best_widget.field_type == pymupdf.PDF_WIDGET_TYPE_CHECKBOX:
        val = best_widget.field_value
        if isinstance(val, bool):
            return True, val
        low = str(val or "").strip().lower()
        return True, low not in _UNCHECKED_WIDGET_VALUES
    return True, str(best_widget.field_value or "").strip()


def _log_rect_allowed(entry: dict, fields_by_page: dict[int, list[PolicyField]], dilate_pt: float) -> bool:
    if entry.get("malformed"):
        return False
    pno = entry.get("page")
    rect_vals = entry.get("rect")
    if not isinstance(pno, int) or not isinstance(rect_vals, list) or len(rect_vals) != 4:
        return False
    er = pymupdf.Rect(rect_vals)
    if er.is_empty:
        return False
    for pf in fields_by_page.get(pno, ()):
        allowed = pymupdf.Rect(pf.rect) + (-dilate_pt, -dilate_pt, dilate_pt, dilate_pt)
        if allowed.contains(er):
            return True
    return False


def _policy_summary(pol: Policy | None, policy_base: str | None) -> dict | None:
    if pol is None:
        return None
    return {
        "version": pol.version,
        "issuer": pol.issuer,
        "created": pol.created,
        "field_count": len(pol.fields),
        "policy_base": policy_base,
    }


def _diff_png_paths(base_png: str | os.PathLike, page_nums: list[int]) -> dict[int, str]:
    raw_path = str(base_png)
    if len(page_nums) == 1:
        return {page_nums[0]: raw_path}
    stem, ext = os.path.splitext(raw_path)
    ext = ext or ".png"
    return {pno: f"{stem}-p{pno}{ext}" for pno in page_nums}


def verify(
    path: str | os.PathLike,
    policy: Policy | str | os.PathLike | None = None,
    *,
    zoom: float = 2.0,
    dilate_pt: float = 1.0,
    lossy_tolerance: int = 10,
    diff_png: str | os.PathLike | None = None,
) -> dict:
    """Verify `path` against its embedded agency policy (and optional reference `policy`).

    Returns a JSON-serializable report dict. Field values are never stored in the report.
    """
    file_path = Path(path)
    raw = file_path.read_bytes()

    expected_policy: Policy | None = None
    if isinstance(policy, Policy):
        expected_policy = policy
    elif policy is not None:
        expected_policy = Policy.load_json(policy)

    revs = _scan_revisions(raw)
    violations: list[dict] = []

    if not revs:
        violations.append({"code": "invalid_pdf", "message": "could not parse PDF revisions"})
        return {
            "ok": False,
            "status": "failed",
            "summary": "invalid PDF: no readable revisions found",
            "file": str(file_path),
            "policy": None,
            "revisions": {"count": 0, "policy_revision_index": None, "history_present": False, "policy_intact": False},
            "pages": [],
            "logs": {"pre_policy_count": 0, "post_policy_count": 0, "ok": False, "outside_entries": []},
            "fields": [],
            "violations": violations,
            "diff_pngs": [],
        }

    final_rev = revs[-1]
    assert final_rev.meta is not None
    final_policy, final_pol_err = _extract_single_policy(final_rev.meta)
    final_base, final_base_err = _extract_single_base(final_rev.meta)

    earlier_has_policy = any(
        bool(r.meta and (r.meta["policies"] or r.meta["policy_bases"]))
        for r in revs[:-1]
    )

    if final_pol_err:
        violations.append({"code": "policy_tampered", "message": final_pol_err})
    if final_base_err:
        violations.append({"code": "policy_base_invalid", "message": final_base_err})

    # Detect absent or stripped policy.
    if final_policy is None and final_pol_err is None:
        if earlier_has_policy or expected_policy is not None or final_base is not None:
            violations.append({
                "code": "policy_removed",
                "message": "embedded pdfpatch:Policy was removed from the PDF",
            })
            return {
                "ok": False,
                "status": "failed",
                "summary": "policy removed",
                "file": str(file_path),
                "policy": _policy_summary(expected_policy, final_base),
                "revisions": {
                    "count": len(revs),
                    "policy_revision_index": None,
                    "history_present": len(revs) > 1,
                    "policy_intact": False,
                },
                "pages": [],
                "logs": {"pre_policy_count": 0, "post_policy_count": len(final_rev.meta["logs"]), "ok": False, "outside_entries": []},
                "fields": [],
                "violations": violations,
                "diff_pngs": [],
            }
        violations.append({"code": "no_policy", "message": "no embedded pdfpatch:Policy found in PDF"})
        return {
            "ok": False,
            "status": "no_policy",
            "summary": "no embedded policy found",
            "file": str(file_path),
            "policy": None,
            "revisions": {
                "count": len(revs),
                "policy_revision_index": None,
                "history_present": len(revs) > 1,
                "policy_intact": False,
            },
            "pages": [],
            "logs": {"pre_policy_count": 0, "post_policy_count": len(final_rev.meta["logs"]), "ok": True, "outside_entries": []},
            "fields": [],
            "violations": violations,
            "diff_pngs": [],
        }

    if final_base is None and final_base_err is None:
        violations.append({
            "code": "policy_removed",
            "message": "pdfpatch:PolicyBase digest is missing from XMP",
        })

    # Locate the policy revision whose prefix SHA-256 matches PolicyBase.
    base_rev: _Revision | None = None
    base_end: int | None = None
    if final_base is not None:
        for rev in revs:
            for end, digest in rev.candidate_hashes.items():
                if digest == final_base:
                    base_rev = rev
                    base_end = end
                    break
            if base_rev is not None:
                break

    if base_rev is None or base_end is None:
        # Distinguish full rewrite (history stripped) from PolicyBase tampering.
        first_has_base = bool(revs[0].meta and revs[0].meta["policy_bases"])
        if final_base is not None and (len(revs) <= 1 or first_has_base):
            violations.append({
                "code": "history_missing",
                "message": "history missing → cannot verify (PDF was saved without incremental history)",
            })
            return {
                "ok": False,
                "status": "unverifiable",
                "summary": "history missing → cannot verify",
                "file": str(file_path),
                "policy": _policy_summary(final_policy or expected_policy, final_base),
                "revisions": {
                    "count": len(revs),
                    "policy_revision_index": None,
                    "history_present": False,
                    "policy_intact": False,
                },
                "pages": [],
                "logs": {"pre_policy_count": 0, "post_policy_count": len(final_rev.meta["logs"]), "ok": False, "outside_entries": []},
                "fields": [],
                "violations": violations,
                "diff_pngs": [],
            }
        if final_base is not None:
            violations.append({
                "code": "policy_base_mismatch",
                "message": "PolicyBase mismatch: no incremental revision matches pdfpatch:PolicyBase",
            })
        return {
            "ok": False,
            "status": "failed",
            "summary": violations[0]["message"] if violations else "policy verification failed",
            "file": str(file_path),
            "policy": _policy_summary(final_policy or expected_policy, final_base),
            "revisions": {
                "count": len(revs),
                "policy_revision_index": None,
                "history_present": len(revs) > 1,
                "policy_intact": False,
            },
            "pages": [],
            "logs": {"pre_policy_count": 0, "post_policy_count": len(final_rev.meta["logs"]), "ok": False, "outside_entries": []},
            "fields": [],
            "violations": violations,
            "diff_pngs": [],
        }

    # Check policy immutability across revisions (detect JSON changes & re-anchoring).
    assert base_rev.meta is not None
    policy_intact = not violations

    base_policy, base_pol_err = _extract_single_policy(base_rev.meta)
    if base_pol_err:
        violations.append({"code": "policy_tampered", "message": f"policy revision XMP invalid: {base_pol_err}"})
        policy_intact = False

    # Support both standard 2-save embed (Policy inside base_rev) and 1-save embed (Policy in rev after base_rev).
    anchor_policy = base_policy
    if anchor_policy is None:
        for r in revs[base_rev.index + 1 :]:
            assert r.meta is not None
            cand, cand_err = _extract_single_policy(r.meta)
            if cand is not None or cand_err is not None:
                anchor_policy = cand
                if cand_err:
                    violations.append({"code": "policy_tampered", "message": cand_err})
                    policy_intact = False
                break

    if anchor_policy is not None and final_policy is not None:
        if anchor_policy.canonical_json() != final_policy.canonical_json():
            violations.append({
                "code": "policy_changed",
                "message": "embedded pdfpatch:Policy JSON was altered after the policy revision",
            })
            policy_intact = False

    # Check earliest policy / PolicyBase in revision history to defeat re-anchoring attacks.
    earliest_pol_json: str | None = None
    earliest_base: str | None = None
    for r in revs:
        assert r.meta is not None
        rp, _ = _extract_single_policy(r.meta)
        rb, _ = _extract_single_base(r.meta)
        if rp is not None and earliest_pol_json is None:
            earliest_pol_json = rp.canonical_json()
        if rb is not None and earliest_base is None:
            earliest_base = rb

    if earliest_pol_json is not None and anchor_policy is not None and earliest_pol_json != anchor_policy.canonical_json():
        violations.append({
            "code": "policy_changed",
            "message": "earlier revision contained a different pdfpatch:Policy (re-anchoring detected)",
        })
        policy_intact = False

    if earliest_base is not None and final_base is not None and earliest_base != final_base:
        violations.append({
            "code": "policy_base_changed",
            "message": "pdfpatch:PolicyBase was changed in a later revision",
        })
        policy_intact = False

    if expected_policy is not None and final_policy is not None:
        if not _policy_rules_equal(expected_policy, final_policy):
            violations.append({
                "code": "policy_mismatch",
                "message": "embedded pdfpatch:Policy does not match reference policy",
            })
            policy_intact = False

    active_policy = expected_policy or anchor_policy or final_policy
    if active_policy is None:
        return {
            "ok": False,
            "status": "failed",
            "summary": "policy unreadable",
            "file": str(file_path),
            "policy": None,
            "revisions": {
                "count": len(revs),
                "policy_revision_index": base_rev.index,
                "history_present": True,
                "policy_intact": False,
            },
            "pages": [],
            "logs": {"pre_policy_count": 0, "post_policy_count": 0, "ok": False, "outside_entries": []},
            "fields": [],
            "violations": violations,
            "diff_pngs": [],
        }

    fields_by_page: dict[int, list[PolicyField]] = {}
    for pf in active_policy.fields:
        fields_by_page.setdefault(pf.page, []).append(pf)

    # ------------------------------------------------------------------ pixel & field verification
    base_bytes = raw[:base_end]
    page_reports: list[dict] = []
    field_reports: list[dict] = []
    pending_pngs: list[tuple[int, np.ndarray, np.ndarray, list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]]] = []
    mat = pymupdf.Matrix(zoom, zoom)

    with pymupdf.open(stream=base_bytes, filetype="pdf") as base_doc, pymupdf.open(stream=raw, filetype="pdf") as final_doc:
        if base_doc.page_count != final_doc.page_count:
            violations.append({
                "code": "page_count_changed",
                "message": f"page count changed ({base_doc.page_count} -> {final_doc.page_count})",
            })

        n_pages = min(base_doc.page_count, final_doc.page_count)
        page_render_cache: dict[int, tuple[np.ndarray, np.ndarray, int]] = {}

        for pno in range(n_pages):
            page_num = pno + 1
            bp = base_doc[pno]
            fp = final_doc[pno]

            geom_changed = (
                bp.rotation != fp.rotation
                or max(abs(a - b) for a, b in zip(bp.rect, fp.rect)) > 0.01
                or max(abs(a - b) for a, b in zip(bp.cropbox, fp.cropbox)) > 0.01
            )
            bpix = bp.get_pixmap(matrix=mat, colorspace=pymupdf.csRGB, alpha=False)
            fpix = fp.get_pixmap(matrix=mat, colorspace=pymupdf.csRGB, alpha=False)

            if geom_changed or (bpix.height, bpix.width) != (fpix.height, fpix.width):
                violations.append({
                    "code": "page_geometry_changed",
                    "page": page_num,
                    "message": f"page {page_num} size or rotation changed after policy revision",
                })
                page_reports.append({
                    "page": page_num,
                    "ok": False,
                    "tolerance": 0,
                    "max_outside_diff": 255,
                    "outside_diff_pixels": -1,
                    "regions": [],
                    "diff_png": None,
                })
                continue

            ba = np.frombuffer(bpix.samples, np.uint8).reshape(bpix.height, bpix.width, 3).copy()
            fa = np.frombuffer(fpix.samples, np.uint8).reshape(fpix.height, fpix.width, 3).copy()
            h, w = ba.shape[:2]
            diff = np.abs(ba.astype(np.int16) - fa.astype(np.int16)).max(axis=2)

            tol = lossy_tolerance if _page_has_reencoded_lossy_image(base_doc, bp, final_doc, fp) else 0
            page_render_cache[page_num] = (ba, fa, tol)

            allowed_mask = np.zeros((h, w), dtype=bool)
            allowed_px_boxes: list[tuple[int, int, int, int]] = []
            for pf in fields_by_page.get(page_num, ()):
                dr = rect_to_displayed(bp, pymupdf.Rect(pf.rect))
                x0 = max(0, int(math.floor((dr.x0 - dilate_pt) * zoom)))
                y0 = max(0, int(math.floor((dr.y0 - dilate_pt) * zoom)))
                x1 = min(w, int(math.ceil((dr.x1 + dilate_pt) * zoom)))
                y1 = min(h, int(math.ceil((dr.y1 + dilate_pt) * zoom)))
                allowed_mask[y0:y1, x0:x1] = True
                allowed_px_boxes.append((x0, y0, x1, y1))

            outside_diff = np.where(allowed_mask, 0, diff)
            max_outside = int(outside_diff.max()) if outside_diff.size else 0
            bad = (diff > tol) & (~allowed_mask)
            n_bad = int(bad.sum())

            regions: list[dict] = []
            if n_bad > 0:
                regions, bad_px_boxes = _diff_regions(bad, diff, bp, zoom)
                violations.append({
                    "code": "outside_edit",
                    "page": page_num,
                    "pixels": n_bad,
                    "max_diff": max_outside,
                    "regions": regions,
                    "message": f"page {page_num}: {n_bad} pixel(s) modified outside allowed regions ({len(regions)} region(s))",
                })
                if diff_png is not None:
                    pending_pngs.append((page_num, fa, bad, allowed_px_boxes, bad_px_boxes))

            page_reports.append({
                "page": page_num,
                "ok": n_bad == 0,
                "tolerance": tol,
                "max_outside_diff": max_outside,
                "outside_diff_pixels": n_bad,
                "regions": regions,
                "diff_png": None,
            })

        # Write diff PNG(s) if requested and any pages differed.
        written_pngs: list[str] = []
        if diff_png is not None and pending_pngs:
            path_map = _diff_png_paths(diff_png, [item[0] for item in pending_pngs])
            page_rep_by_no = {pr["page"]: pr for pr in page_reports}
            for page_num, fa, bad, allowed_px_boxes, bad_px_boxes in pending_pngs:
                out_p = path_map[page_num]
                _render_diff_png(fa, bad, allowed_px_boxes, bad_px_boxes, out_p)
                page_rep_by_no[page_num]["diff_png"] = out_p
                written_pngs.append(out_p)

        # Field checks (required non-empty + pattern/kind/max_len where text is extractable).
        # Values are strictly local and NEVER placed in reports or messages.
        for pf in active_policy.fields:
            if pf.page > n_pages:
                field_reports.append({
                    "name": pf.name,
                    "page": pf.page,
                    "kind": pf.kind,
                    "required": pf.required,
                    "filled": False,
                    "source": "empty",
                    "valid": not pf.required,
                    "errors": (
                        [{"code": "page_missing", "message": f"page {pf.page} for field {pf.name!r} is missing"}]
                        if pf.required
                        else []
                    ),
                })
                continue

            bp = base_doc[pf.page - 1]
            fp = final_doc[pf.page - 1]
            rect = pymupdf.Rect(pf.rect)

            has_widget, widget_val = _extract_widget_value(fp, pf)
            pdf_text = _extract_added_text(bp, fp, rect)

            has_ink = False
            if pf.page in page_render_cache:
                ba, fa, tol = page_render_cache[pf.page]
                dr = rect_to_displayed(bp, rect)
                h, w = ba.shape[:2]
                fx0 = max(0, int(math.floor(dr.x0 * zoom)))
                fy0 = max(0, int(math.floor(dr.y0 * zoom)))
                fx1 = min(w, int(math.ceil(dr.x1 * zoom)))
                fy1 = min(h, int(math.ceil(dr.y1 * zoom)))
                if fx1 > fx0 and fy1 > fy0:
                    b_sub = ba[fy0:fy1, fx0:fx1].astype(np.float32)
                    f_sub = fa[fy0:fy1, fx0:fx1].astype(np.float32)
                    b_luma = 0.299 * b_sub[..., 0] + 0.587 * b_sub[..., 1] + 0.114 * b_sub[..., 2]
                    f_luma = 0.299 * f_sub[..., 0] + 0.587 * f_sub[..., 1] + 0.114 * f_sub[..., 2]
                    ink_thr = max(tol, 25)
                    has_ink = int(((b_luma - f_luma) > ink_thr).sum()) >= 4

            field_errors: list[dict] = []
            if pf.kind == "checkbox":
                if has_widget and bool(widget_val):
                    filled, source = True, "acroform"
                elif has_ink:
                    filled, source = True, "ink"
                elif pdf_text and pol_mod.is_checkbox_checked(pdf_text):
                    filled, source = True, "text"
                else:
                    filled, source = False, "empty"

                if pf.required and not filled:
                    err = {"code": "required_missing", "message": f"required checkbox {pf.name!r} is not checked"}
                    field_errors.append(err)
                    violations.append({"code": "required_missing", "field": pf.name, "page": pf.page, "message": err["message"]})
            else:
                widget_text = str(widget_val).strip() if (has_widget and isinstance(widget_val, str)) else ""
                extracted = widget_text or pdf_text
                if widget_text:
                    source = "acroform"
                elif pdf_text:
                    source = "text"
                elif has_ink:
                    source = "ink"
                else:
                    source = "empty"

                filled = bool(extracted) or has_ink
                if not filled:
                    if pf.required:
                        err = {"code": "required_missing", "message": f"required field {pf.name!r} is empty"}
                        field_errors.append(err)
                        violations.append({"code": "required_missing", "field": pf.name, "page": pf.page, "message": err["message"]})
                elif extracted:
                    val_errs = pol_mod.validate_value(pf, extracted)
                    for ve in val_errs:
                        field_errors.append({"code": ve["code"], "message": ve["message"]})
                        violations.append({
                            "code": f"field_{ve['code']}",
                            "field": pf.name,
                            "page": pf.page,
                            "message": ve["message"],
                        })

            field_reports.append({
                "name": pf.name,
                "page": pf.page,
                "kind": pf.kind,
                "required": pf.required,
                "filled": filled,
                "source": source,
                "valid": len(field_errors) == 0,
                "errors": field_errors,
            })

    # ------------------------------------------------------------------ provenance log audit
    base_logs = base_rev.meta["logs"]
    final_logs = final_rev.meta["logs"]
    logs_intact = len(final_logs) >= len(base_logs) and final_logs[: len(base_logs)] == base_logs
    if not logs_intact:
        violations.append({
            "code": "log_tampered",
            "message": "pre-policy pdfpatch:Log entries were altered or removed",
        })
        post_logs = final_logs
    else:
        post_logs = final_logs[len(base_logs) :]

    outside_logs: list[dict] = []
    for entry in post_logs:
        if not _log_rect_allowed(entry, fields_by_page, dilate_pt):
            item = {
                "page": entry.get("page"),
                "rect": entry.get("rect"),
                "mode": entry.get("mode", ""),
                "when": entry.get("when", ""),
            }
            outside_logs.append(item)
            violations.append({
                "code": "log_outside_allowed",
                "page": item["page"],
                "rect": item["rect"],
                "mode": item["mode"],
                "message": f"pdfpatch:Log entry (mode={item['mode']!r}) on page {item['page']} lies outside allowed regions",
            })

    ok = len(violations) == 0
    status = "pass" if ok else "failed"
    if ok:
        summary = "pass"
    else:
        codes = list(dict.fromkeys(v["code"] for v in violations))
        summary = f"{len(violations)} violation(s): {', '.join(codes)}"

    return {
        "ok": ok,
        "status": status,
        "summary": summary,
        "file": str(file_path),
        "policy": _policy_summary(active_policy, final_base),
        "revisions": {
            "count": len(revs),
            "policy_revision_index": base_rev.index,
            "history_present": True,
            "policy_intact": policy_intact,
        },
        "pages": page_reports,
        "logs": {
            "pre_policy_count": len(base_logs),
            "post_policy_count": len(post_logs),
            "ok": logs_intact and len(outside_logs) == 0,
            "outside_entries": outside_logs,
        },
        "fields": field_reports,
        "violations": violations,
        "diff_pngs": written_pngs,
    }
