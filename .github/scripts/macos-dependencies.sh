#!/bin/bash
set -euo pipefail

# Ask pip for Monterey wheels even when the build host runs a newer OS.
# OmegaConf's pure-Python ANTLR dependency is distributed as an sdist.
wheels=$(mktemp -d)
trap 'rm -rf "$wheels"' EXIT
python -m pip wheel --no-deps --wheel-dir "$wheels" . 'antlr4-python3-runtime==4.9.3'
project=("$wheels"/pdf_patch-*.whl)
python -m pip download --dest "$wheels" --find-links "$wheels" --only-binary=:all: \
  --platform macosx_12_0_arm64 "${project[0]}[ocr,profile,xlsx]" 'rapidocr==3.10.0' \
  'onnxruntime>=1.18,<=1.32.0' pyinstaller
python -m pip install --no-index --find-links "$wheels" "${project[0]}[ocr,profile,xlsx]" pyinstaller
