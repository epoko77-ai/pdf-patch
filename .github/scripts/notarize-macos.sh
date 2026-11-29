#!/bin/bash
set -euo pipefail
umask 077
item=$1
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
key="$scratch/AuthKey_${APPLE_API_KEY_ID}.p8"
printf '%s\n' "$APPLE_API_KEY" > "$key"
submission=$item
if [[ $item == *.app ]]; then
  codesign --force --options runtime --timestamp --sign "$MACOS_SIGN_IDENTITY" "$item"
  codesign --verify --deep --strict "$item"
  submission="$scratch/app.zip"
  ditto -c -k --keepParent "$item" "$submission"
else
  codesign --force --timestamp --sign "$MACOS_SIGN_IDENTITY" "$item"
fi
xcrun notarytool submit "$submission" --key "$key" --key-id "$APPLE_API_KEY_ID" \
  --issuer "$APPLE_API_ISSUER_ID" --wait --output-format json > "$scratch/result.json"
# A completed request may have been rejected. Only staple accepted submissions.
python -c 'import json,sys; r=json.load(open(sys.argv[1])); print(r["id"], r["status"]); sys.exit(r["status"] != "Accepted")' "$scratch/result.json"
xcrun stapler staple "$item"
xcrun stapler validate "$item"
