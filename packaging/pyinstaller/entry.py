"""Standalone executable entrypoint for PyInstaller builds.

When launched with no arguments (e.g. double-clicked by a non-developer), starts the local
browser UI start page. When a single `.pdf` file path is dropped onto the executable, opens
that file in the UI. All other arguments are forwarded verbatim to `pdf_patch.cli.main`.
"""

from __future__ import annotations

import multiprocessing
import os
import sys


def resolve_argv(argv: list[str]) -> list[str]:
    """Translate bare invocation or dropped PDF path to `ui` subcommand arguments."""
    if not argv:
        return ["ui"]
    if (
        len(argv) == 1
        and not argv[0].startswith("-")
        and argv[0].lower().endswith(".pdf")
        and os.path.isfile(argv[0])
    ):
        return ["ui", argv[0]]
    return argv


def _deny_model_download(event: str, _args: tuple) -> None:
    """The source installer can download models. Repair a frozen install from its archive."""
    if event == "urllib.Request":
        raise SystemExit("OCR 모델을 복구하려면 배포 ZIP 파일의 압축을 다시 풀어 주세요.\n"
                         "Bundled OCR models are missing or damaged. Re-extract the pdf-patch release archive.")


def run(argv: list[str] | None = None) -> int:
    os.environ["ORT_DISABLE_TELEMETRY"] = "1"
    # Windowed Windows bootloaders have no standard streams.
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")

    multiprocessing.freeze_support()
    args = sys.argv[1:] if argv is None else argv
    if "ocr-models" in args:
        sys.addaudithook(_deny_model_download)
    resolved = resolve_argv(args)
    if resolved != args and not os.path.basename(sys.executable).lower().endswith("-cli.exe"):
        from desktop import launch

        return launch(resolved[1] if len(resolved) > 1 else None)

    from pdf_patch.cli import main

    return main(resolved)


if __name__ == "__main__":
    raise SystemExit(run())
