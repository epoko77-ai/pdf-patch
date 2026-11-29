# pdf-patch

[English README](README.en.md) · [English user guide](docs/USER-GUIDE.en.md)

스캔한 신청서 PDF나 한글(HWP)에서 변환된 PDF를 **문서 전체를 변환하지 않고** 빈칸 작성·부분 정정하는 로컬 전용 오픈소스 도구입니다.

PDF가 스캔본(이미지 전용)인지, OCR 텍스트 레이어가 포함된 스캔본인지, 한글(HWP) 등에서 만든 디지털 PDF인지 **영역별로 자동 판별**해 가장 자연스러운 방식으로 기록합니다.

- **디지털 PDF (HWP→PDF 등)**: 서식의 글꼴(미설치 시 같은 계열 대체 서체)·크기·기준선에 맞춰 벡터 텍스트로 채우고, 기존 한 줄 텍스트도 주변 글자나 표선을 건드리지 않고 정정합니다.
- **스캔본 PDF**: 스캔의 흐림·잉크 농도·종이 질감에 맞춰 글자를 합성한 뒤 원본과 동일한 압축 방식으로 페이지를 제자리 재인코딩합니다. 검색 가능한 투명 텍스트 레이어도 함께 동기화합니다.
- **표선 보호 지우기**: 스캔본 칸 안에 이미 적힌 본인 오타나 작성 예시를 지울 때 표의 가로·세로 선과 종이 질감을 유지한 채 글자만 지울 수 있습니다.

---

## 설치 없이 실행(실행 파일)

Python이나 개발 도구 없이 바로 사용할 수 있도록 macOS(Apple Silicon) 및 Windows(64비트)용 실행 파일 묶음(`.zip`)을 **GitHub Releases**에서 제공합니다. 신청서는 외부 웹사이트로 올라가지 않고 **내 컴퓨터 안에서만** 처리됩니다.

1. GitHub Releases 페이지에서 내 PC에 맞는 압축 파일을 내려받아 원하는 폴더에 압축을 풉니다.
   - **macOS (Apple Silicon / arm64)**: `pdf-patch-vX.Y.Z-macos-arm64.zip`
   - **Windows (64비트 / x64)**: `pdf-patch-vX.Y.Z-windows-x64.zip`
2. 압축을 푼 `pdf-patch` 폴더에서 실행 파일을 더블클릭합니다.
   - **macOS**: `pdf-patch.command` 더블클릭 (또는 터미널에서 `./pdf-patch`)
   - **Windows**: `pdf-patch.exe` (또는 `pdf-patch.bat`) 더블클릭
     - PDF 파일을 `pdf-patch.exe` 아이콘 위에 직접 끌어다 놓아 바로 열 수도 있습니다.
3. 기본 브라우저에 시작 화면이 자동으로 열립니다. PDF 파일을 끌어다 놓거나 **PDF 열기** 버튼으로 선택한 뒤, 칸을 눌러 작성하고 **다운로드** 버튼으로 저장하세요.

### 처음 실행 안내 (보안 경고·첫 실행 대기 시간)

> 현재 릴리스 실행 파일에는 **코드 서명(Apple Developer / Windows Authenticode)이 아직 설정되어 있지 않습니다.** 오픈소스 초기 배포 단계이므로 처음 실행할 때 운영체제 보안 경고나 확인 대기가 나타날 수 있습니다.

- **macOS (Apple Silicon)**
  - **첫 실행 시 약 15초 대기**: 코드 서명이 없는 실행 파일과 내장 라이브러리(`.dylib`·`.so`)를 macOS 보안 기능(Gatekeeper / XProtect)이 처음 한 번 검사하기 때문에, 실행 후 브라우저가 열리기까지 **약 15초** 정도 멈춘 것처럼 보일 수 있습니다. 두 번째 실행부터는 검사 결과가 캐시되어 바로 열립니다.
  - **보안 경고 허용 방법**:
    1. `pdf-patch.command`를 **우클릭(Control+클릭) → 열기**로 실행합니다.
    2. *"확인되지 않은 개발자"* 경고로 바로 열리지 않으면 경고 창을 닫은 뒤 **시스템 설정 → 개인정보 보호 및 보안(System Settings → Privacy & Security)** 화면 아래쪽의 **「확인 없이 열기(Open Anyway)」** 를 누르고 다시 실행하세요. (처음 1회는 내부 `pdf-patch` 실행 파일에 대해 같은 허용을 한 번 더 물어볼 수 있습니다.)
- **Windows (64비트)**
  - 처음 실행할 때 **Windows SmartScreen** 파란색 경고창(*"Windows의 PC 보호"*)이 뜨면 **「추가 정보」 → 「실행」** 을 차례로 누르세요.

### 다운로드 무결성 확인 (`SHA256SUMS.txt`)

코드 서명 전에도 GitHub Releases에 함께 올라오는 `SHA256SUMS.txt`로 내려받은 압축 파일이 GitHub Actions 빌드 원본과 일치하는지 확인할 수 있습니다. `.zip` 파일과 `SHA256SUMS.txt`를 같은 폴더에 내려받은 뒤 아래 명령을 실행하세요.

- **macOS (터미널)**
  ```bash
  # macOS 압축 파일만 자동 대조 (끝에 OK가 나오면 정상)
  grep macos-arm64 SHA256SUMS.txt | shasum -a 256 -c -

  # 또는 해시를 직접 출력해 SHA256SUMS.txt와 비교
  shasum -a 256 pdf-patch-vX.Y.Z-macos-arm64.zip
  ```
- **Windows (PowerShell)**
  ```powershell
  (Get-FileHash .\pdf-patch-vX.Y.Z-windows-x64.zip -Algorithm SHA256).Hash.ToLower()
  Get-Content .\SHA256SUMS.txt
  ```
  출력된 64자리 해시 값이 `SHA256SUMS.txt`의 `windows-x64.zip` 줄과 일치하면 정상입니다.

> - 실행 파일에는 **나눔명조·나눔고딕(SIL OFL 1.1)** 폰트가 내장되어 있어 별도 폰트 설치가 필요 없습니다.
> - 새 독립 실행형 빌드 사양에는 로컬 OCR과 검출·한글 인식 모델이 포함됩니다. 기존 배포본의 포함 여부는 `pdf-patch ocr-models`로 확인하세요.

---

## 직접 설치

Python **3.11 이상**이 필요합니다 (macOS / Windows 지원).

### `pip`로 설치

```bash
# 저장소를 내려받은 뒤 로컬에서 설치
pip install .

# 텍스트 레이어가 없는 스캔본용 로컬 OCR(RapidOCR + ONNX Runtime)까지 함께 설치
pip install "pdf-patch[ocr]"

# 개발·테스트 의존성(pytest, pypdfium2)까지 함께 설치
pip install -e ".[dev]"
```

> PyPI 배포 후에는 `pip install pdf-patch`로 바로 설치할 수 있습니다.

### 더블클릭 런처 (소스 설치용)

소스 저장소에서 `.venv` 가상환경에 설치하거나 `pip`로 설치한 뒤에는 매번 터미널 명령을 치지 않고 런처를 더블클릭해 UI를 열 수 있습니다.

- **macOS**: [`packaging/macos/pdf-patch.command`](packaging/macos/pdf-patch.command) (실행 권한이 없다면 최초 1회 `chmod +x packaging/macos/pdf-patch.command`)
- **Windows**: [`packaging/windows/pdf-patch.bat`](packaging/windows/pdf-patch.bat)

런처는 저장소의 `.venv`와 시스템 `PATH`에서 `pdf-patch`를 자동으로 찾아 `pdf-patch ui`를 실행하며, 설치되어 있지 않으면 해결 방법을 한국어로 안내합니다.

### `uvx`로 바로 실행

[uv](https://docs.astral.sh/uv/)가 설치되어 있다면 별도 가상환경 없이 바로 실행할 수 있습니다.

```bash
# 로컬 저장소에서 바로 UI 시작 화면 열기
uvx --from . pdf-patch ui

# 특정 PDF 파일을 바로 열기
uvx --from . pdf-patch ui 신청서.pdf

# (PyPI 배포 후)
uvx pdf-patch ui
```

### 한글 폰트 안내

`pdf-patch`는 패키지 내 `src/pdf_patch/assets/fonts/` 폴더를 먼저 탐색한 뒤, OS 시스템 폰트 폴더(Windows `맑은 고딕`/`바탕`/`굴림`, macOS `AppleSDGothicNeo`/`AppleMyungjo`, 사용자 설치 나눔글꼴 등)를 탐색합니다.

> 패키지에 **나눔명조·나눔고딕(SIL OFL 1.1)** 이 함께 들어 있어, 시스템에 한글 폰트가 없어도 바로 작동합니다. 서식에 쓰인 글꼴(바탕·돋움·맑은 고딕 등)이 PC에 설치돼 있으면 그 글꼴을 먼저 쓰고, 없을 때 같은 계열의 나눔 글꼴로 대체합니다. 출처·라이선스: [`src/pdf_patch/assets/fonts/README.md`](src/pdf_patch/assets/fonts/README.md)

---

## 빠른 시작

### 1. 브라우저 UI로 작성하기 (`ui`) — 가장 쉬운 방법

파일 인자 없이 실행하면 브라우저에 시작 화면이 열립니다. PDF 파일을 끌어다 놓거나 **PDF 열기** 버튼으로 열어 작성하세요.

```bash
# 시작 화면 열기 (브라우저에서 드래그 앤 드롭 또는 PDF 열기)
pdf-patch ui

# 특정 파일 경로를 지정해 바로 열기
pdf-patch ui 신청서.pdf
```

브라우저 언어에 맞춰 로컬 화면이 열립니다. 상단에서 **한국어 / English**를 바꿀 수 있습니다. 칸을 클릭해 입력하고 **Enter**를 누르면 값을 적용하고 다음 칸으로 이동합니다. **Shift+Enter**는 적용 후 현재 칸에 머물고 **Esc**는 취소합니다. CLI 언어는 `--lang ko|en`, `PDF_PATCH_LANG`, 시스템 언어 순으로 선택합니다.

- **다른 파일로 전환**: 서버를 재시작하지 않고 상단 **다른 PDF 열기** 버튼을 누르거나 새 PDF를 브라우저 창에 끌어다 놓아 바로 전환할 수 있습니다.
- **저장 방법**:
  - **다운로드**: 브라우저에서 `<파일명>.filled.pdf`로 바로 내려받기 (언제나 사용 가능)
  - **원본 옆에 저장**: `pdf-patch ui 신청서.pdf`처럼 파일 경로를 지정해 실행한 경우 원본 옆에 `신청서.filled.pdf`(또는 `-o` 지정 경로)와 `.pdfpatch.json` 레시피를 바로 저장 (원본 파일은 절대 덮어쓰지 않습니다)
- **여러 페이지 이동**: 2페이지 이상 PDF에서는 왼쪽 페이지 썸네일 목록과 상단 `◀ / ▶` 버튼으로 원하는 페이지로 바로 이동할 수 있습니다.
- **보안·업로드 제한**: 서버는 `127.0.0.1`에만 열리고 일회용 토큰과 `Host` 헤더를 검사합니다. 브라우저에서 연 PDF는 최대 100 MB, PDF 파일(`application/pdf`, `%PDF-` 헤더)만 허용되며 세션 임시 폴더에만 보관된 뒤 종료 시 자동 삭제됩니다.
- 출력 경로 지정: `pdf-patch ui 신청서.pdf -o 작성완료.pdf`
- 브라우저 자동 실행 끄기: `pdf-patch ui --no-browser` (또는 `pdf-patch ui 신청서.pdf --no-browser`)

UI의 단계별 사용법과 **「기존 글자 지우고 쓰기」** 기능은 [사용자 가이드 (`docs/USER-GUIDE.md`)](docs/USER-GUIDE.md)를 참고하세요.

### 2. 입력 가능한 칸 확인하기 (`fields`)

```bash
# 감지된 모든 칸(ID, 종류, 라벨, 좌표, 추정 글꼴)을 터미널에 출력
pdf-patch fields 신청서.pdf

# 1페이지만 JSON으로 저장하고, 칸 위치가 표시된 미리보기 PNG 생성
pdf-patch fields 신청서.pdf --page 1 -o fields.json --preview fields.png
```

출력 예시:

```text
p1-f01    cell      성명         rect=[140, 120, 300, 150] font='NanumMyeongjo' size=10.5 class=serif
p1-f02    cell      생년월일      rect=[380, 120, 535, 150] font='NanumMyeongjo' size=10.5 class=serif
p1-f07    gap       원          rect=[162, 242, 513, 268] font='NanumMyeongjo' size=10.5 class=serif
p1-f08    checkbox  신규         rect=[152, 280, 162, 290] font='NanumMyeongjo' size=10.5 class=serif
```

### 3. CLI로 빈칸 채우기·지우고 쓰기 (`fill`)

라벨 이름(`성명`, `신청금액`) 또는 필드 ID(`p1-f01`)로 값을 넣을 수 있습니다.

```bash
# 옵션으로 바로 입력 (체크박스는 v / x / o / 1 / 체크 / 예 등 지원)
pdf-patch fill 신청서.pdf -o 작성완료.pdf \
  --set 성명=홍길동 \
  --set 생년월일="2001. 3. 14." \
  --set 신청금액=2,500,000 \
  --set 신규=v
```

여러 항목을 JSON 파일(UTF-8)로 관리해 한꺼번에 채울 수도 있습니다.

```json
{
  "성명": "홍길동",
  "생년월일": "2001. 3. 14.",
  "신청금액": "2,500,000",
  "신규": "v",
  "p1-f10": "11",
  "p1-f11": "28"
}
```

```bash
pdf-patch fill 신청서.pdf -o 작성완료.pdf --values values.json
```

**스캔본에서 기존 기재나 작성 예시를 지우고 다시 쓰기 (`--erase`)**:

```bash
# 칸 안의 기존 글자를 지운 뒤 새 값 입력
pdf-patch fill 스캔신청서.pdf -o 정정완료.pdf --erase 성명 --set 성명=김철수

# 새 값을 넣지 않고 지우기만 할 때
pdf-patch fill 스캔신청서.pdf -o 지움완료.pdf --erase p1-f01
```

### 4. 디지털 PDF의 기존 글자 정정하기 (`edit`)

한글(HWP) 변환 PDF 등 디지털 텍스트에서 특정 영역의 한 줄 글자를 바꿀 때 사용합니다. `--rect`에는 비회전 페이지 좌표(`X0 Y0 X1 Y1`, 포인트 단위)를 넣습니다.

```bash
# 날짜의 숫자만 정정 (숫자는 기본 --align auto로 오른쪽 정렬)
pdf-patch edit 서식.pdf --page 1 --rect 451 55 463 70 --text "11." -o 정정완료.pdf

# 정렬 직접 지정 (auto | left | right | center)
pdf-patch edit 서식.pdf --page 1 --rect 140 120 300 150 --text "홍길동" --align left -o 정정완료.pdf
```

### 참고: PDF 구조 점검 (`inspect`, `region`)

```bash
pdf-patch inspect 신청서.pdf
pdf-patch region 신청서.pdf --page 1 --rect 140 120 300 150
```

### 5. 텍스트 레이어가 없는 스캔본용 로컬 OCR (`--ocr`, 선택 기능)

브라우저 UI는 로컬 모델이 있으면 텍스트 레이어가 없는 스캔 페이지의 라벨을 백그라운드에서 읽습니다. 읽는 동안에도 입력할 수 있으며, 이름을 모르는 칸에는 쪽·행·칸 순서가 표시됩니다. PDF를 열기 전에 상단 **스캔본 라벨 자동 인식**을 끄거나 `pdf-patch ui --no-ocr`로 시작할 수 있습니다.

- **CLI에서는** `fields`·`fill`에 `--ocr`을 붙여 한글 라벨, 체크박스, 날짜 빈칸 등을 감지하세요. 텍스트가 이미 있는 페이지에서는 OCR을 건너뜁니다.
- **설치**: 기본 설치에는 포함되지 않는 선택 기능입니다.
  ```bash
  pip install "pdf-patch[ocr]"
  ```
- **모델 확인 및 다운로드 (`ocr-models`)**: `pdf-patch`는 실행 도중 자동으로 인터넷에서 모델을 내려받지 않습니다. 아래 명령으로 모델 저장 위치와 존재 여부를 확인하고, 필요할 때 사용자가 직접 `--fetch`로 다운로드하세요(출처 URL 표시 및 파일 크기·SHA-256 검증).
  ```bash
  pdf-patch ocr-models            # 모델 경로와 설치 여부 확인
  pdf-patch ocr-models --fetch    # 최초 1회: ONNX 모델 다운로드 및 체크섬 검증
  ```
- **사용 예시**:
  ```bash
  pdf-patch fields 스캔신청서.pdf --ocr
  pdf-patch fill 스캔신청서.pdf -o 작성완료.pdf --ocr --set 성명=홍길동 --set 주민등록번호=900101-1234567
  pdf-patch ui 스캔신청서.pdf --ocr
  ```
- **속도**: CPU 기준 페이지당 약 1~3초(일반 노트북 CPU 약 3초, Apple Silicon 약 1초)가 걸리며, 같은 파일·페이지 결과는 메모리에 캐시됩니다.
- **개인정보 보호**: 모델을 내려받은 뒤에는 네트워크 연결 없이 **100% 로컬(오프라인)** 으로만 실행되므로 문서 이미지가 외부 서버로 전송되지 않습니다.

---

## 현재 한계

- **짧은 한 줄 텍스트 중심**: 이름, 날짜, 금액, 번호, 체크박스 등 짧은 입력에 최적화되어 있습니다. 긴 문장의 자동 줄바꿈이나 다단 레이아웃 편집은 지원하지 않습니다.
- **스캔 품질에 따른 칸 감지**: 매우 흐린 회색 표선, 심한 기울기·구겨짐·그림자가 있는 스캔본에서는 일부 칸이 감지되지 않을 수 있습니다. 이 경우 UI에서 빈 곳을 직접 클릭해 자유 입력으로 채울 수 있습니다.
- **복잡한 배경 위 지우기**: 단색·일반 종이 질감과 표선 위에서는 깔끔하게 지워지지만, 워터마크·격자 무늬·사진 배경 위의 지우기는 흔적이 남을 수 있습니다.
- **디지털 텍스트 편집(`edit`) 범위**: 한 가로 줄의 일반 텍스트만 지원합니다. 글자가 벡터 도형(아웃라인)으로 변환된 문서, 세로쓰기, 여러 줄 동시 치환은 지원하지 않습니다.
- **암호화·전자서명 PDF**: 비밀번호로 보호되거나 전자서명이 포함된 PDF는 편집하지 마세요(수정 시 전자서명이 무효화됩니다).
- **대체 서체**: 서식 글꼴이 설치돼 있지 않으면 같은 계열의 나눔 글꼴로 대체되므로, 숫자·영문 모양이 원본과 조금 다를 수 있습니다. Windows에는 바탕·돋움·굴림·맑은 고딕이 기본 설치돼 있어 원본 글꼴과 일치하는 경우가 많습니다.

---

## 안전 원칙 및 주의사항

- **개인정보 가림(레드액션) 도구가 아닙니다.**
  `pdf-patch`는 원본을 보존하는 증분 저장을 사용하므로, 지우거나 덮어쓴 내용의 원본 픽셀·텍스트가 PDF 파일 내부의 이전 리비전에 그대로 남아 있습니다. 주민등록번호·계좌번호 등 민감 정보를 영구 삭제하려면 전용 PDF 레드액션(영구 삭제) 도구를 사용하세요.
- **원본 리비전 보존 및 XMP 수정 이력 기록**
  - 모든 출력은 입력 파일의 바이트를 그대로 앞부분에 유지하는 **증분 저장(incremental update)** 으로 생성되므로 원본 리비전이 파일 안에 보존됩니다.
  - 수정된 페이지, 영역 좌표, 작업 모드, 도구 버전, 시각이 PDF의 XMP 메타데이터(`pdfpatch:Log`)에 자동으로 기록됩니다. (개인정보 보호를 위해 삭제·입력한 문자열 자체는 기록하지 않습니다.)
- **100% 로컬 처리 & 결정적 렌더링**
  - 일반 실행 중에는 네트워크 통신을 전혀 하지 않으며, 문서가 외부 서버로 전송되지 않습니다. (선택 기능인 OCR 모델 역시 사용자가 `pdf-patch ocr-models --fetch`를 직접 실행할 때만 내려받으며, 이후 OCR 실행은 100% 오프라인·로컬로만 처리됩니다.)
  - 생성형 AI 모델로 글자를 만들어내지 않고, 실제 폰트 글리프를 결정적으로 렌더링합니다.
- **정당한 권한이 있는 문서만 수정하세요.**
  - 이 도구는 시각적 자연스러움을 목표로 하며, 포렌식 분석 회피나 위변조는 목적 외입니다. 본인이 작성·정정할 권한이 있는 신청서와 문서에만 사용하세요.

---

## 문서

- [사용자 가이드 (`docs/USER-GUIDE.md`)](docs/USER-GUIDE.md) — UI 단계별 안내, 「기존 글자 지우고 쓰기」, 라벨 vs 필드 ID, 스캔본 로컬 OCR(`--ocr`), 글꼴/대체 서체, macOS vs Windows 차이
- [설계 문서 (`docs/DESIGN.md`)](docs/DESIGN.md) — 아키텍처 및 기술 의사결정
- [특허 검토 메모 (`docs/PATENT-NOTES.md`)](docs/PATENT-NOTES.md) — 글리프 재사용 관련 설계 가드레일

## 라이선스

**AGPL-3.0-or-later** (핵심 PDF 엔진인 PyMuPDF가 AGPL-3.0-or-later 라이선스를 따릅니다).
