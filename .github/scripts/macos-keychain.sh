#!/bin/bash
set -euo pipefail
umask 077
keychain="$RUNNER_TEMP/pdf-patch-signing.keychain-db"
password=$(openssl rand -hex 24)
cert=$(mktemp "$RUNNER_TEMP/pdf-patch-cert.XXXXXX")
trap 'rm -f "$cert"' EXIT
printf '%s' "$MACOS_CERT_P12" | /usr/bin/base64 -D > "$cert"
security create-keychain -p "$password" "$keychain"
security set-keychain-settings -lut 21600 "$keychain"
security unlock-keychain -p "$password" "$keychain"
security import "$cert" -k "$keychain" -P "$MACOS_CERT_PASSWORD" -T /usr/bin/codesign >/dev/null
security set-key-partition-list -S apple-tool:,apple: -s -k "$password" "$keychain" >/dev/null
# Keep the normal system search list during the build.
search_list=()
while IFS= read -r item; do search_list+=("$item"); done < <(security list-keychains -d user | sed 's/^[[:space:]]*"//;s/"$//')
security list-keychains -d user -s "$keychain" "${search_list[@]}"
identity=$(security find-identity -v -p codesigning "$keychain" | awk '/"Developer ID Application:/ {print $2; exit}')
test -n "$identity"
echo "MACOS_SIGN_IDENTITY=$identity" >> "$GITHUB_ENV"
