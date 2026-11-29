"""Copy the original demo forms and seal photo to a private working directory."""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path
import tempfile

from ...i18n import tr

SAMPLES = {"native": "mandate.pdf", "scan": "mandate-scan.pdf", "review": "ocr-review.pdf"}
SEAL = "sample-seal.jpg"


def copy_sample(kind: str = "native") -> Path:
    directory = Path(tempfile.mkdtemp(prefix="pdf-patch-sample-"))
    for name in (SAMPLES[kind], SEAL):
        resource = files(__package__).joinpath(name)
        (directory / name).write_bytes(resource.read_bytes())
    return directory / SAMPLES[kind]


def add_parser(sub) -> None:
    parser = sub.add_parser("sample", help=tr("help.sample"))
    parser.add_argument("kind", nargs="?", choices=SAMPLES, default="native")
    parser.add_argument("--open", action="store_true", help=tr("help.sampleOpen"))

    def run(args):
        path = copy_sample(args.kind)
        print(path, flush=True)
        if args.open:
            from ... import ui
            ui.serve(str(path), ui.default_output_path(str(path)), open_browser=True)
        return 0

    parser.set_defaults(func=run)
