"""Print uncompressed directory/file size breakdown (and optional zip size/SHA-256) for CI logs.

Usage:
    python packaging/pyinstaller/report_sizes.py dist/pdf-patch [--top 30] [--archive out.zip] [--summary $GITHUB_STEP_SUMMARY]
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from collections import defaultdict
from pathlib import Path


def _fmt_mb(nbytes: int) -> str:
    return f"{nbytes / (1024 * 1024):7.2f} MiB ({nbytes / 1_000_000:6.2f} MB)"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _bucket_name(rel: Path) -> str:
    parts = rel.parts
    if not parts:
        return "(root)"
    if parts[0] == "Contents" and len(parts) > 1:
        return "/".join(parts[:3]) if len(parts) > 3 else "/".join(parts[:2])
    if parts[0] == "_internal":
        if len(parts) == 2:
            return "_internal/(root)"
        return f"_internal/{parts[1]}"
    if len(parts) == 1:
        return "(root)"
    return parts[0]


def collect_files(root: Path) -> list[tuple[int, Path]]:
    """Collect regular (non-symlink) files under `root` sorted largest-first."""
    entries: list[tuple[int, Path]] = []
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            fp = Path(dirpath) / fn
            if fp.is_symlink():
                continue
            entries.append((fp.stat().st_size, fp.relative_to(root)))
    entries.sort(key=lambda item: (-item[0], str(item[1])))
    return entries


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Report bundle size breakdown for PyInstaller dist/")
    ap.add_argument("dist_dir", help="Path to PyInstaller bundle directory (e.g. dist/pdf-patch)")
    ap.add_argument("--top", type=int, default=30, help="Number of largest files to list")
    ap.add_argument("--archive", help="Optional packaged zip archive to report size and SHA-256")
    ap.add_argument("--target", default="", help="Optional build target label (e.g. macos-arm64)")
    ap.add_argument("--summary", help="Optional path to append a Markdown summary")
    ap.add_argument(
        "--github-summary",
        action="store_true",
        help="Append Markdown summary to $GITHUB_STEP_SUMMARY if set",
    )
    args = ap.parse_args(argv)

    root = Path(args.dist_dir).resolve()
    if not root.is_dir():
        print(f"error: bundle directory not found: {root}", file=sys.stderr)
        return 2

    entries = collect_files(root)
    total_bytes = sum(sz for sz, _ in entries)
    buckets: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # [bytes, count]
    for sz, rel in entries:
        b = _bucket_name(rel)
        buckets[b][0] += sz
        buckets[b][1] += 1

    header = f"Bundle size breakdown ({args.target})" if args.target else "Bundle size breakdown"
    print(f"=== {header}: {root} ===")
    print(f"Total uncompressed: {_fmt_mb(total_bytes)} across {len(entries)} files")

    archive_info: tuple[Path, int, str] | None = None
    if args.archive:
        arch = Path(args.archive).resolve()
        if arch.is_file():
            arch_sz = arch.stat().st_size
            arch_hash = _sha256(arch)
            ratio = (arch_sz / total_bytes * 100.0) if total_bytes else 0.0
            print(f"Archive ({arch.name}): {_fmt_mb(arch_sz)} ({ratio:.1f}% of uncompressed)")
            print(f"SHA-256: {arch_hash}")
            archive_info = (arch, arch_sz, arch_hash)
        else:
            print(f"warning: archive not found: {arch}", file=sys.stderr)

    sorted_buckets = sorted(buckets.items(), key=lambda kv: (-kv[1][0], kv[0]))
    print("\n--- By top-level bucket (top 20) ---")
    for name, (bsz, cnt) in sorted_buckets[:20]:
        pct = (bsz / total_bytes * 100.0) if total_bytes else 0.0
        print(f"  {_fmt_mb(bsz)}  ({pct:5.1f}%)  {cnt:4d} files  {name}")

    top_n = max(1, args.top)
    print(f"\n--- Largest {top_n} files ---")
    for sz, rel in entries[:top_n]:
        pct = (sz / total_bytes * 100.0) if total_bytes else 0.0
        print(f"  {_fmt_mb(sz)}  ({pct:5.1f}%)  {rel.as_posix()}")

    summary_path = args.summary or (os.environ.get("GITHUB_STEP_SUMMARY") if args.github_summary else None)
    if summary_path:
        md: list[str] = [f"### {header}", ""]
        md.append(f"- **Uncompressed**: `{total_bytes / 1_000_000:.2f} MB` (`{total_bytes / (1024 * 1024):.2f} MiB`, {len(entries)} files)")
        if archive_info is not None:
            arch, arch_sz, arch_hash = archive_info
            md.append(f"- **Zip archive** (`{arch.name}`): `{arch_sz / 1_000_000:.2f} MB` (`{arch_sz / (1024 * 1024):.2f} MiB`)")
            md.append(f"- **SHA-256**: `{arch_hash}`")
        md.extend(["", "| Bucket | Size (MB) | Share | Files |", "|---|---:|---:|---:|"])
        for name, (bsz, cnt) in sorted_buckets[:15]:
            pct = (bsz / total_bytes * 100.0) if total_bytes else 0.0
            md.append(f"| `{name}` | {bsz / 1_000_000:.2f} | {pct:.1f}% | {cnt} |")
        md.extend(["", f"<details><summary>Top {top_n} largest files</summary>", "", "| File | Size (MB) | Share |", "|---|---:|---:|"])
        for sz, rel in entries[:top_n]:
            pct = (sz / total_bytes * 100.0) if total_bytes else 0.0
            md.append(f"| `{rel.as_posix()}` | {sz / 1_000_000:.2f} | {pct:.1f}% |")
        md.extend(["", "</details>", ""])
        with open(summary_path, "a", encoding="utf-8") as fh:
            fh.write("\n".join(md) + "\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
