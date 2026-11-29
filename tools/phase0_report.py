"""Summarize out/phase0/results.json into a Markdown report.

usage: python tools/phase0_report.py out/phase0/results.json > out/phase0/REPORT.md
"""

from __future__ import annotations

import json
import sys
from collections import Counter

RENDERERS = ("mupdf", "pdfium", "cg")


def worst(stats: list[dict]) -> tuple[int, float]:
    ok = [s for s in stats if "max" in s]
    if not ok:
        return (-1, -1.0)
    return (max(s["max"] for s in ok), max(s["mean"] for s in ok))


def main() -> None:
    res = json.load(open(sys.argv[1]))
    print("# Phase 0 write-path results\n")
    kinds, filters, routes = Counter(), Counter(), Counter()
    for r in res:
        s = r.get("summary") or {}
        for k, v in (s.get("kinds") or {}).items():
            kinds[k] += v
        for k, v in (s.get("filters") or {}).items():
            filters[k] += v
        for it in r.get("regions", []):
            routes[it["route"]] += 1
    print(f"Files: {len(res)}  ")
    print("Page kinds: " + ", ".join(f"{k} {v}" for k, v in kinds.most_common()) + "  ")
    print("Main image filters: " + ", ".join(f"{k} {v}" for k, v in filters.most_common()) + "  ")
    print("Region routes: " + ", ".join(f"{k} {v}" for k, v in routes.most_common()) + "\n")

    print("## Identity-patch render difference (worst max / worst mean, gray levels 0-255)\n")
    print("| file | kind | variant | applied | prefix same | +bytes | mupdf | pdfium | preview(cg) |")
    print("|---|---|---|---|---|---|---|---|---|")
    agg: dict[str, list] = {}
    for r in res:
        s = r.get("summary") or {}
        kind = ",".join((s.get("kinds") or {}).keys())
        if r.get("error") or r.get("skip"):
            print(f"| {r['id']} | {kind} | — | {r.get('error') or r.get('skip')} | | | | | |")
            continue
        for v in r.get("variants", []):
            cells = []
            for ren in RENDERERS:
                mx, mn = worst(v.get("diff", {}).get(ren, []))
                cells.append("—" if mx < 0 else f"{mx} / {mn:.2f}")
                if mx >= 0:
                    agg.setdefault(f"{v['variant']}:{ren}", []).append(mx)
            sk = f" (skip {len(v['skipped'])})" if v.get("skipped") else ""
            enc = ""
            if v.get("encodings"):
                enc = " " + "/".join(sorted({e["encoding"] for e in v["encodings"]}))
            print(f"| {r['id']} | {kind} | {v['variant']}{enc} | {v['applied']}{sk} | {v['prefix_identical']} | {v['bytes_added']:,} | {' | '.join(cells)} |")
    print("\n## Worst max diff per variant×renderer (median over files)\n")
    for k, vals in sorted(agg.items()):
        vals = sorted(vals)
        print(f"- {k}: median {vals[len(vals) // 2]}, max {vals[-1]} (n={len(vals)})")
    print("\n## Hidden text swap (OCR layer)\n")
    print("| file | word | new found | old gone | words lost | visual diff |")
    print("|---|---|---|---|---|---|")
    for r in res:
        t = r.get("text_swap")
        if t:
            print(f"| {r['id']} | {t.get('word', '')} | {t.get('new_found', t.get('skipped', t.get('error', '')))} | {t.get('old_gone', '')} | {t.get('words_lost', '')} | {t.get('visual_max_diff', '')} |")


if __name__ == "__main__":
    main()
