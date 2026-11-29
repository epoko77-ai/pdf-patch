"""Check the minimum macOS recorded in every bundled arm64 Mach-O image."""

from pathlib import Path
import sys

from macholib import mach_o
from macholib.MachO import MachO
from macholib.util import is_platform_file


def main(app: Path) -> None:
    errors = []
    checked = 0
    for path in app.rglob("*"):
        if path.is_symlink() or not path.is_file() or not is_platform_file(str(path)):
            continue
        for header in MachO(str(path)).headers:
            if mach_o.CPU_TYPE_NAMES.get(header.header.cputype) != "ARM64":
                continue
            checked += 1
            for load, command, _ in header.commands:
                if load.cmd == mach_o.LC_BUILD_VERSION:
                    version = command.minos
                elif load.cmd == mach_o.LC_VERSION_MIN_MACOSX:
                    version = command.version
                else:
                    continue
                if version > 12 << 16:
                    errors.append(f"{path.relative_to(app)} requires macOS {version >> 16}.{(version >> 8) & 255}")
    if not checked or errors:
        raise SystemExit("\n".join(errors) or "No arm64 binaries found")
    print(f"Checked the macOS 12 deployment target on {checked} arm64 binaries")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
