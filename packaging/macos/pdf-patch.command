#!/usr/bin/env bash
# macOS double-click launcher for pdf-patch local UI (source install or bundled folder).
set -u

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

pause_before_exit() {
  echo ""
  read -r -p "창을 닫으려면 Enter 키를 누르세요..." _
}

run_and_wait_on_error() {
  echo "pdf-patch 로컬 UI를 시작합니다... (브라우저가 자동으로 열립니다)"
  echo "종료하려면 이 창에서 Ctrl+C를 누르세요."
  echo ""
  "$@"
  local code=$?
  if [ "$code" -ne 0 ] && [ "$code" -ne 130 ]; then
    echo ""
    echo "[오류] pdf-patch가 비정상 종료되었습니다 (종료 코드: $code)."
    pause_before_exit
  fi
  exit "$code"
}

# 1. Bundled standalone binary next to this launcher
if [ -x "$SCRIPT_DIR/pdf-patch" ]; then
  run_and_wait_on_error "$SCRIPT_DIR/pdf-patch" ui "$@"
fi

# 2. Source checkout virtual environment (.venv)
if [ -x "$REPO_ROOT/.venv/bin/pdf-patch" ]; then
  run_and_wait_on_error "$REPO_ROOT/.venv/bin/pdf-patch" ui "$@"
fi

if [ -x "$REPO_ROOT/.venv/bin/python" ] && "$REPO_ROOT/.venv/bin/python" -c "import pdf_patch" >/dev/null 2>&1; then
  run_and_wait_on_error "$REPO_ROOT/.venv/bin/python" -m pdf_patch.cli ui "$@"
fi

# 3. Installed command on PATH or common macOS user locations
if command -v pdf-patch >/dev/null 2>&1; then
  run_and_wait_on_error "$(command -v pdf-patch)" ui "$@"
fi

for candidate in \
  "$HOME/.local/bin/pdf-patch" \
  "/opt/homebrew/bin/pdf-patch" \
  "/usr/local/bin/pdf-patch"
do
  if [ -x "$candidate" ]; then
    run_and_wait_on_error "$candidate" ui "$@"
  fi
done

# 4. System/user python3 with pdf_patch installed
if command -v python3 >/dev/null 2>&1 && python3 -c "import pdf_patch" >/dev/null 2>&1; then
  run_and_wait_on_error python3 -m pdf_patch.cli ui "$@"
fi

cat <<'EOF'
[오류] pdf-patch를 찾을 수 없습니다.

확인한 위치:
  - 이 폴더의 standalone 실행 파일 (./pdf-patch)
  - 저장소 가상환경 (.venv/bin/pdf-patch, .venv/bin/python)
  - PATH 및 ~/.local/bin/pdf-patch

해결 방법:
  1) 설치 없이 쓰려면 GitHub Releases에서 macOS 실행 파일(.zip)을 내려받으세요.
  2) 소스에서 직접 설치하려면 저장소 폴더에서 아래 명령을 실행하세요:
       python3 -m venv .venv
       .venv/bin/pip install .
EOF
pause_before_exit
exit 1
