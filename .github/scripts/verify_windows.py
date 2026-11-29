"""End-to-end check of a frozen pdf-patch executable (used on Windows CI). usage: verify_windows.py APP_DIR OUT_DIR"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "packaging/pyinstaller"))
from smoke_test import check_assets, check_desktop_ui, check_offline_ocr

app, out = sys.argv[1], sys.argv[2]
exe = str((Path(app) / "pdf-patch" / "pdf-patch-cli.exe").resolve())
work = os.path.join(out, "한글 폴더 (테스트)")
os.makedirs(work, exist_ok=True)
results, failures = [], []


def _write_report():
    json.dump({"exe": exe, "results": results, "failures": failures}, open(os.path.join(out, "report.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


import atexit  # noqa: E402

atexit.register(_write_report)


def run(args, **kw):
    t = time.time()
    p = subprocess.run([exe, *args], capture_output=True, text=True, encoding="utf-8", errors="replace", **kw)
    results.append({"cmd": " ".join(args)[:160], "code": p.returncode, "sec": round(time.time() - t, 1), "out": p.stdout[-600:], "err": p.stderr[-600:]})
    if p.returncode:
        failures.append(f"exit {p.returncode}: {' '.join(args)[:120]} :: {p.stderr[-300:]}")
    return p


def check(cond, msg):
    results.append({"check": msg, "ok": bool(cond)})
    if not cond:
        failures.append(msg)


def render(path, png):
    d = pymupdf.open(path)
    d[0].get_pixmap(dpi=110).save(png)


# test forms generated from the source tree (the binary under test is the frozen exe)
subprocess.run([sys.executable, "-X", "utf8", "tools/make_forms.py", work], check=True)
native, scan = os.path.join(work, "form01-native.pdf"), os.path.join(work, "form02-scan-jpeg300.pdf")

run(["--help"])
try:
    executable = Path(exe).resolve()
    ocr_times = check_offline_ocr(executable, check_assets(executable), Path(scan), Path(work))
    results.append({"check": "offline Korean OCR on tiny label and scanned form p1", "ok": True, "seconds": ocr_times})
except (AssertionError, ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
    check(False, f"offline Korean OCR: {exc}")

p = run(["fields", scan, "-o", os.path.join(work, "필드.json"), "--preview", os.path.join(work, "미리보기.png")])
check(os.path.exists(os.path.join(work, "미리보기.png")), "preview PNG written to a Korean path")
fields = json.load(open(os.path.join(work, "필드.json"), encoding="utf-8"))
check(len(fields) >= 12, f"scan form: {len(fields)} fields detected (expect 13)")

# born-digital fill by label
dst = os.path.join(work, "작성완료-hwp형.pdf")
run(["fill", native, "-o", dst, "--set", "성명=홍길동", "--set", "생년월일=2001. 3. 14.", "--set", "신청금액=2,500,000", "--set", "신규=v"])
if os.path.exists(dst):
    pg = pymupdf.open(dst)[0]
    check(pg.search_for("홍길동") and pg.search_for("2,500,000"), "native fill: values extractable")
    check(open(dst, "rb").read().startswith(open(native, "rb").read()), "native fill: original bytes are a prefix")
    render(dst, os.path.join(work, "작성완료-hwp형.png"))

# scanned fill by field id + erase/replace
ids = {f["kind"] + str(i): f["id"] for i, f in enumerate(fields)}
cell = next(f["id"] for f in fields if f["kind"] == "cell")
box = next((f["id"] for f in fields if f["kind"] == "checkbox"), None)
dst2 = os.path.join(work, "작성완료-스캔.pdf")
args = ["fill", scan, "-o", dst2, "--set", f"{cell}=홍길동"] + (["--set", f"{box}=v"] if box else [])
run(args)
if os.path.exists(dst2):
    pg = pymupdf.open(dst2)[0]
    check(pg.search_for("홍길동"), "scan fill: hidden text searchable")
    check(open(dst2, "rb").read().startswith(open(scan, "rb").read()), "scan fill: original bytes are a prefix")
    render(dst2, os.path.join(work, "작성완료-스캔.png"))
    dst3 = os.path.join(work, "정정완료-스캔.pdf")
    run(["fill", dst2, "-o", dst3, "--erase", cell, "--set", f"{cell}=김철수"])
    if os.path.exists(dst3):
        pg = pymupdf.open(dst3)[0]
        check(pg.search_for("김철수") and not pg.search_for("홍길동"), "scan erase+replace: old value gone, new value present")
        render(dst3, os.path.join(work, "정정완료-스캔.png"))

# native text edit
w = next((w for w in pymupdf.open(native)[0].get_text("words") if w[4].startswith("2026")), None)
check(w is not None, "native edit: found a word starting with 2026")
if w:
    dst4 = os.path.join(work, "수정완료-hwp형.pdf")
    new_text = "2027" + w[4][4:]
    run(["edit", native, "--page", "1", "--rect", *[f"{v:.2f}" for v in w[:4]], "--text", new_text, "-o", dst4])
    if os.path.exists(dst4):
        check(pymupdf.open(dst4)[0].search_for(new_text), f"native edit: '{w[4]}' -> '{new_text}' extractable")
        render(dst4, os.path.join(work, "수정완료-hwp형.png"))

# Use the same windowed binary that Explorer starts and keep the resulting sample.
try:
    data = check_desktop_ui(Path(exe).with_name("pdf-patch.exe"), Path(scan))
    (Path(work) / "UI-다운로드.pdf").write_bytes(data)
    check(True, "windowed UI: upload, preview, fill, download, clean exit")
except (AssertionError, OSError, ValueError, subprocess.SubprocessError) as exc:
    check(False, f"windowed UI: {exc}")

json.dump({"exe": exe, "results": results, "failures": failures}, open(os.path.join(out, "report.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for r in results:
    print(("OK  " if r.get("ok", r.get("code") == 0) else "FAIL") + " " + (r.get("check") or f"{r['cmd']} ({r['sec']}s)"))
print(f"\n{len(failures)} failure(s)")
sys.exit(1 if failures else 0)
