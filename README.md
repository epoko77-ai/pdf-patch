# 모든 PDF, 필요한 칸만 채우고 고친다.

[English](README.en.md) · [사용자 가이드](docs/USER-GUIDE.md)

**pdf-patch**는 한글 문서와 행정 서식을 아는 PDF 도구입니다. 스캔본, OCR 텍스트가 있는 스캔본, 한글(HWP)에서 변환한 PDF를 알아서 구분합니다. 받은 신청서를 인쇄할 필요 없이 이름을 쓰고, 도장을 놓고, 작성본을 저장하세요.

<picture>
  <source media="(prefers-reduced-motion: reduce) and (prefers-color-scheme: dark)" srcset="docs/images/ko/fill-dark.png">
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/images/ko/fill-light.png">
  <img src="docs/images/ko/walkthrough.gif" alt="스캔 견본 위임장을 열어 성명·생년월일·주소를 입력하고 견본 도장을 찍은 뒤 전후를 비교하는 과정">
</picture>

- **원래 인쇄된 것처럼.** 한글 변환본에서는 같은 줄의 글꼴과 기준선을, 스캔본에서는 주변 글씨의 진하기와 흐림을 맞춥니다. 작성한 글자는 검색할 수 있습니다.
- **정해 둔 칸만, 접수할 때 한 번 더 확인.** 발급 기관이 작성할 칸을 지정합니다. 접수 담당자는 필수 항목이 비었는지, 칸 밖에 바뀐 곳이 있는지 확인할 수 있습니다.
- **파일은 PC 밖으로 나가지 않습니다.** 브라우저 화면도, 한글 OCR도 내 컴퓨터에서 실행됩니다. 계정 없이 쓸 수 있습니다.

## 내려받아 써 보기

<a href="https://github.com/epoko77-ai/pdf-patch/releases/latest"><kbd> 최신 릴리스 </kbd></a>
<a href="https://github.com/epoko77-ai/pdf-patch/releases/download/v0.3.0/pdf-patch-v0.3.0-macos-arm64.zip"><kbd> ↓ macOS · Apple Silicon </kbd></a>
<a href="https://github.com/epoko77-ai/pdf-patch/releases/download/v0.3.0/pdf-patch-v0.3.0-windows-x64.zip"><kbd> ↓ Windows · x64 </kbd></a>
<a href="https://epoko77-ai.github.io/pdf-patch/"><kbd> ▶ 설치 없이 브라우저에서 </kbd></a>

**브라우저판**은 PDF를 서버로 보내지 않고 브라우저 안에서 처리합니다(첫 방문 시 편집기 약 90 MB를 내려받아 저장하고, 다음부터는 오프라인으로도 열립니다). 내 정보 저장과 "원본 옆에 저장"은 설치판에서만 됩니다.

**v0.3.0 실행 파일**은 ZIP 전체를 풀고 macOS에서 `pdf-patch.command`, Windows에서 `pdf-patch.exe`를 열면 됩니다. **PDF 열기**에서 신청서를 선택하세요. 연습용 파일도 있습니다. [스캔 위임장 내려받기](src/pdf_patch/assets/samples/mandate-scan.pdf)

v0.3.0은 코드 서명 전 배포본이라 처음 열 때 운영체제 경고가 뜰 수 있습니다. ZIP의 체크섬은 릴리스의 `SHA256SUMS.txt`에서 확인하세요. [첫 실행 안내](docs/USER-GUIDE.md)

**위 GIF와 아래 화면은 현재 소스에서 사용할 수 있으며 v0.4.0에 포함될 예정입니다.** 종이 위 직접 입력, 도장 배치, 서식 설정·접수 검증, 머신리더블 검수를 지금 써 보려면 이 저장소를 내려받아 Python 3.11 이상 환경에서 다음을 실행하세요. 위임장 작성은 시작 화면의 **스캔 샘플 열기**에서 연습할 수 있습니다.

```sh
python -m pip install .
pdf-patch ui
```

<details>
<summary>시작 화면 보기</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/ko/start-dark.png">
  <img src="docs/images/ko/start-light.png" alt="시작 화면의 PDF 열기, 스캔 샘플 열기 버튼과 견본 위임장">
</picture>

</details>

## 한국 서식에서 자주 만나는 것들

| 서식에서 만나는 것 | pdf-patch가 하는 일 |
| --- | --- |
| 한글에서 PDF로 바꿨더니 깨진 글꼴 이름 | EUC-KR 계열 글꼴명을 복원합니다. 본문 정정에는 필요한 글자가 있으면 내장 글꼴을 재사용하고, 대체용 나눔명조·나눔고딕도 제공합니다. |
| 칸 안에 붙은 ‘성명(법인명)’, 옆선이 열린 표, 회색 기관 기재란 | 라벨 옆의 쓸 자리를 찾고 음영이 있는 기관용 칸은 추천에서 제외합니다. |
| `[ ] 동의`, ‘년 월 일’, ‘시 분’, ‘(서명 또는 인)’ | 체크할 곳과 단위 앞의 빈자리, 도장·서명 자리를 찾습니다. |
| ‘2026. 11. 29.’, 전화번호, 사업자등록번호, 한글 금액 | 날짜와 하이픈 형식을 맞추고 금액을 한글로 바꿉니다. 주민번호 칸은 뒷자리를 가려 쓸 수 있습니다. |
| 복합기에서 막 스캔해 검색이 안 되는 신청서 | 로컬 한글 OCR로 항목명을 읽습니다. 이름을 못 읽은 칸도 화면에서 고르거나 칸 번호로 채울 수 있습니다. |
| 망이 분리된 기관 | 서식 배포부터 작성·접수 검증까지 오프라인으로 처리합니다. 검증 보고서에는 입력값을 싣지 않습니다. |

## 작성

성명 칸을 누르고 이름을 쓴 뒤 **Enter**를 누르면 다음 칸으로 넘어갑니다. 스캔본에 남은 작성 예시나 내가 쓴 오타는 **기존 글자 지우고 쓰기**로 고치세요. **전/후 비교**로 표선과 입력 위치를 확인하고 **다운로드**를 누르면 작성본이 저장됩니다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/ko/fill-dark.png">
  <img src="docs/images/ko/fill-light.png" alt="스캔 위임장에 한가람과 생년월일을 채운 뒤 종이 위 주소 칸을 편집하는 화면">
</picture>

<details>
<summary>같은 스캔을 작성 전·후로 비교하기</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/ko/compare-dark.png">
  <img src="docs/images/ko/compare-light.png" alt="전/후 비교 슬라이더의 양 끝. 왼쪽 위임장은 비어 있고 오른쪽에는 세 항목이 채워져 있다">
</picture>

</details>

## 도장·서명

**도장·서명**에서 종이에 찍은 도장 사진을 고르면 배경을 걷어 내고 인영만 남깁니다. 미리보기에서 위치와 크기를 맞춘 뒤 **적용**을 누르세요. 마우스나 펜으로 서명을 그려 넣을 수도 있습니다. [연습용 견본 도장 사진](src/pdf_patch/assets/samples/sample-seal.jpg)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/ko/seal-dark.png">
  <img src="docs/images/ko/seal-light.png" alt="위임인 서명선 위에 붉은 견본 도장을 놓고 크기를 조정하는 미리보기">
</picture>

## 서식 설정·접수 검증

**서식 설정**에서 신청인이 쓸 칸, 필수 항목, 기관 기재란을 정하고 배포용 PDF를 만드세요. 기준 정책 JSON은 기관이 따로 보관합니다. **접수 검증**에서 제출본을 그 정책과 대조하면 규칙을 지킨 파일에는 **PASS**가 뜹니다. 아래 견본은 제목에 밑줄이 추가되어 **FAIL**이 뜨고 해당 위치가 표시됐습니다. 화면과 숨은 글자의 일치 여부를 판별하기 어려운 경우에는 별도로 확인을 요청합니다. [기관 모드 안내](docs/AGENCY-MODE.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/ko/fail-dark.png">
  <img src="docs/images/ko/fail-light.png" alt="접수 검증 FAIL과 위임장 제목 아래 허용 범위 밖에서 달라진 위치">
</picture>

<details>
<summary>발급 기관의 설정 화면과 정상 제출본의 PASS 보기</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/ko/design-dark.png">
  <img src="docs/images/ko/design-light.png" alt="발급 담당자가 배포할 칸과 작성 역할, 필수 항목을 정하는 화면">
</picture>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/ko/pass-dark.png">
  <img src="docs/images/ko/pass-light.png" alt="성명 칸에만 이름을 넣은 정상 제출본의 PASS와 항목별 검사 결과">
</picture>

</details>

## 머신리더블 검수

**화면은 그대로, 속 텍스트만 고칩니다.** 견본 공문의 수수료는 종이에 `10,000원`으로 찍혀 있지만 복사하면 숫자 0 자리에 영문 O가 들어간 `1O,000원`이 나옵니다. `pdf-patch sample review --open`으로 견본을 열고 **머신리더블 검수 → 검수 항목 찾기**를 누르세요. 검토 목록에서 금액을 고르면 인쇄된 글자를 300 dpi로 확대해 제안과 대조할 수 있습니다. [OCR 오류 견본 PDF](src/pdf_patch/assets/samples/ocr-review.pdf)

목록에서 **Enter**는 제안 반영, **E**는 직접 수정, **X**는 현재 값 유지입니다. **J / K**로 다음·이전 항목을 보고, **A**로 자동 반영 기준을 통과한 제안만 한꺼번에 선택하거나 **U**로 마지막 선택을 되돌릴 수 있습니다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/ko/review-dark.png">
  <img src="docs/images/ko/review-light.png" alt="검토 목록에서 원래 금액 10,000원의 확대 이미지와 현재 OCR 텍스트 1O,000원을 대조하는 화면">
</picture>

**읽기 순서**에서는 번호가 붙은 블록을 끌거나 화살표로 옮깁니다. **표**에서는 교정한 금액이 어느 셀에 들어가는지 확인하세요. **교정 PDF 저장**을 누르면 검색·복사할 수 있는 텍스트가 바뀝니다. 좌표가 있는 JSON, 읽기 순서대로 정리한 TXT, 표 CSV도 내려받을 수 있습니다. [사용자 가이드](docs/USER-GUIDE.md#스캔-공문의-ocr-검수) · [도구별 기능 비교](docs/POSITIONING.md)

<details>
<summary>견본의 읽기 순서와 수수료 표 보기</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/ko/review-order-dark.png">
  <img src="docs/images/ko/review-order-light.png" alt="신청 방법과 수령 방법 두 단락의 번호를 확인하고 화살표로 순서를 바꾸는 화면">
</picture>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/ko/review-table-dark.png">
  <img src="docs/images/ko/review-table-light.png" alt="3행 3열로 인식한 수수료 표. 사본 발급 행의 금액이 10,000원으로 교정됐다">
</picture>

</details>

실제 OCR PDF 10개에서 사람이 판독한 799건으로 자동 반영 기준을 평가했습니다. 기준을 통과한 **75건 중 75건**이 정답이었고, 기준 조정에서 빼 둔 문서에서도 **30건 중 30건**이 맞았습니다. 자체 제작한 한글 행정 문서 32쪽에서는 교정 후 공백 제외 글자 오류율이 **20.4%에서 0.4%로** 줄었습니다. [실제 문서 평가](https://github.com/epoko77-ai/pdf-patch/commit/e415da2c59c7aca485da629884f1667d3670fe5b) · [한글 견본 평가](https://github.com/epoko77-ai/pdf-patch/commit/a40e77f5955cc14ba24991fa2fd18212de582291)

## 여러 명 한 번에

명단의 첫 줄에 `성명,생년월일,주소`처럼 서식의 항목명을 적으세요. `pdf-patch batch 위임장.pdf 명단.csv -o 작성본`을 실행하면 한 행마다 PDF 한 부가 생깁니다. 아래는 두 행으로 만든 위임장에서 같은 부분을 잘라 본 모습입니다. 한국어 Excel의 CP949 CSV, TSV, XLSX도 읽습니다. `summary.csv`에는 행 번호와 처리 결과가 남습니다.

![같은 위임장에 한가람과 김바다의 성명·생년월일·주소가 각각 들어간 일괄 작성 결과](docs/images/batch.png)

## CLI

연습용 디지털 [위임장](src/pdf_patch/assets/samples/mandate.pdf)을 `mandate.pdf`로 저장한 폴더에서 실행하세요. `fields`로 칸 번호를 확인하면 한 문서에 ‘성명’이 두 번 나와도 쓸 곳을 정확히 고를 수 있습니다.

```sh
pdf-patch fields mandate.pdf --preview fields.png
pdf-patch fill mandate.pdf --set "p1-f01=한가람" -o filled.pdf
```

![fields 명령이 만든 위임장 미리보기의 일부. 빈칸에 초록 테두리와 f01, f02, f03 번호가 표시된다](docs/images/field-ids.png)

## 측정 결과

| 무엇을 확인했나 | 결과 | 근거 |
| --- | --- | --- |
| 실제 HWP 서식 13종의 인쇄·스캔 모사본에서 빈칸 찾기 (정밀도 / 재현율) | JPEG **0.936 / 0.988**, JPEG+OCR **0.976 / 0.985**, 1비트 **0.877 / 0.880** (v0.1.1 측정) | [서식 검출 평가](docs/DESIGN.md) |
| 실제 문서의 스캔 영역을 수정한 뒤 바깥 픽셀 비교 | **44/44회** 편집 영역 밖 디코딩 픽셀과 144 dpi 렌더 픽셀이 원본과 비트 단위로 일치. JPEG는 바뀐 압축 블록 경계를 기준으로 비교 | [편집 전후 비교](docs/DESIGN.md) |
| 허용 범위 밖 변경, 숨은 글자 불일치 등을 다루는 접수 검증 회귀 시험 | **70/70개** 테스트 통과 | [검증 테스트](tests/test_verify_attacks.py) |
| 배포한 Windows x64 실행 파일 | **v0.3.0에서 21개 항목 통과**. 한글 경로, 스캔 작성·정정, UI 열기·저장 등 | [v0.3.0 릴리스 노트](https://github.com/epoko77-ai/pdf-patch/releases/tag/v0.3.0) |
| 머신리더블 검수, 자체 제작 한글 행정 문서 32쪽 | 공백 제외 글자 오류율 **20.4% → 0.4%**. **32/32쪽**에서 교정 전후 화면 픽셀 일치 | [평가 기록](https://github.com/epoko77-ai/pdf-patch/commit/a40e77f5955cc14ba24991fa2fd18212de582291) |

## 자주 묻는 질문

**암호가 있거나 전자서명된 PDF도 고칠 수 있나요?** 비밀번호로 보호된 PDF와 이미 전자서명된 PDF의 편집은 지원하지 않습니다. 서명이 걸린 문서는 변경 시 서명 효력에 영향을 주므로 발급처에서 서명 전 사본을 받아 쓰세요. 사진 도장과 손으로 그린 서명은 종이에 보이는 표시입니다.

**한글에서 변환한 PDF의 본문도 고칠 수 있나요?** `pdf-patch edit`은 가로 한 줄의 텍스트를 정정합니다. 글자를 도형 윤곽선으로 변환한 서식은 빈칸 작성만 지원합니다.

**이름이나 주민번호는 어디에 남나요?** 작성본에는 입력한 내용이 들어갑니다. PDF 안의 수정 이력은 위치와 작업 종류 등을 기록하며 이전 값과 새 값은 기록하지 않습니다. 원본 리비전은 보존하므로 지우기 전 내용도 복구할 수 있습니다. 영구 삭제에는 전용 도구가 필요합니다. 별도로 저장하는 편집 레시피에는 입력값이 들어갑니다. **내 정보**는 동의한 항목만 OS 자격 증명 저장소에 보관하며 주민번호 전체는 저장하지 않습니다.

**인터넷이 끊겨도 되나요?** 네. 실행 파일에는 한글 OCR 모델이 들어 있습니다. 소스 설치에서 OCR까지 쓰려면 연결된 환경에서 먼저 `python -m pip install ".[ocr]"`과 `pdf-patch ocr-models --fetch`를 실행하세요. 이후에는 오프라인으로 작성하고 검수할 수 있습니다. 소스에서 XLSX를 쓰려면 `.[xlsx]`, 내 정보 저장을 쓰려면 `.[profile]`을 설치하세요.

**어떤 라이선스인가요?** 프로그램과 소스는 **AGPL-3.0-or-later**, 번들 나눔 글꼴은 **SIL OFL 1.1**로 배포합니다. [라이선스 전문](LICENSE) · [글꼴 라이선스](src/pdf_patch/assets/fonts/README.md)

## 기여·라이선스

칸을 놓치거나 글줄이 어긋난 서식을 찾았다면 견본으로 재현해 알려 주세요. 스캔 해상도, 예상한 칸 위치, 사용한 OS를 함께 적으면 같은 조건에서 확인하기 쉽습니다. 기여한 코드에도 프로젝트의 AGPL 라이선스를 적용합니다. [이슈 열기](https://github.com/epoko77-ai/pdf-patch/issues) · [설계와 평가](docs/DESIGN.md) · [사용자 가이드](docs/USER-GUIDE.md)
