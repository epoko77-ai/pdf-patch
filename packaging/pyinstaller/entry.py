"""Standalone executable entrypoint for PyInstaller builds.

When launched with no arguments (e.g. double-clicked by a non-developer), starts the local
browser UI start page. When a single `.pdf` file path is dropped onto the executable, opens
that file in the UI. All other arguments are forwarded verbatim to `pdf_patch.cli.main`.
"""

from __future__ import annotations

import multiprocessing
import os
import sys

from pdf_patch.cli import main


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


def run(argv: list[str] | None = None) -> int:
    multiprocessing.freeze_support()
    args = sys.argv[1:] if argv is None else argv
    return main(resolve_argv(args))


if __name__ == "__main__":
    raise SystemExit(run())
