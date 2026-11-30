# Positioning & messaging (draft, 2026-11-29)

Axis: **only the parts that matter change — the original stays, and every change is recorded.**
Avoid "undetectable"/"티 안 나게" wording (reads as a forgery tool). Avoid "all PDFs" without the caveat below.

## One-liners (2026-11-30, owner: "어떤 PDF건 쉽게 고쳐지는 거, 그걸로 쉽게 가자")

- KO headline: **어떤 PDF든, 쉽게 고친다.** Sub: 글자를 누르면 고치고, 빈칸을 누르면 채웁니다. 스캔본도 됩니다.
- EN headline: *Any PDF, fixed easily.*
- Position: aim for the best PDF editor ("PDF 편집기 끝판왕"), simplicity first.

### Previous (2026-11-29)

- KO headline: **모든 PDF, 필요한 칸만 채우고 고친다.**
- KO sub (Korea-first): **한글 문서와 행정 서식을 아는 PDF 도구.** 스캔본·OCR본·한글 변환본 — 종류는 알아서 판별합니다.
- KO alt: 출력해서 손으로 쓰고 다시 스캔하는 신청서, 이제 그만. / 서식은 그대로, 칸만 채운다. 고친 기록은 파일이 기억한다.
- EN headline: *Any PDF. Fill and fix only what matters.*
- EN sub: *Built for Korean documents and government forms. Scanned, OCR'd or HWP-converted — detected automatically.*
- Fine print (FAQ only, not the headline): encrypted or digitally signed PDFs cannot be changed by design.
- Product follow-up to back "any": support editing text drawn as vector outlines (remove outline glyph paths inside the region, re-write).

## By audience

| Audience | Message | Proof points |
|---|---|---|
| 신청인 / applicants | 받은 PDF 신청서, 출력·스캔 없이 바로 작성. 스캔본도 원래 인쇄된 것처럼. | field detection P 0.94 / R 0.99 on real scanned forms; local only; free |
| 발급 기관 / issuers | 서식 PDF만 올리면, 신청인은 정해 둔 칸만 채웁니다. | editable-region policy, Korean field presets with validation |
| 접수 기관 / receivers | 정해진 칸 말고 바뀐 곳이 있으면 바로 알려 드립니다. | pixel-exact check outside allowed regions, highlighted diff |
| 기관 IT·보안 / IT & security | 업로드 없음, 망분리 동작, 입력값은 로그에 남지 않습니다. | 100% local, offline OCR, original revision + XMP log, AGPL |

## "All PDFs"

- Headline says 모든 PDF / Any PDF. Encrypted and signed PDFs are excluded by nature (FAQ fine print).
- Text drawn as vector outlines: filling blanks works today; editing such text is the planned follow-up so the claim holds.

## Differentiators (sources: out/codex/taskQ.result.md, docs/DESIGN.md)

1. Writes in the form's font and the scan's texture instead of floating text boxes (Acrobat Fill & Sign, Preview, etc.).
2. Korean forms: HWP font-name recovery, `[ ]` boxes, 년/월/일 blanks; an English-trained detector (CommonForms FFDNet-L) reached recall 0.10 on the same scanned forms.
3. A free, local tool that enforces "only these fields" and verifies it on receipt — not found among the tools surveyed.

## 한국 특화 (Korea-first proof points — lead with these)

| Area | What it does |
|---|---|
| 한글(HWP) 변환 PDF | 깨진 글꼴명(EUC-KR, 예: 휴먼명조) 복원, 바탕·돋움·굴림·맑은 고딕·함초롬 매칭, 원본 내장 글꼴 재사용 |
| 행정 서식 구조 | 칸 안 라벨("성명(법인명)(*)"), 옆 테두리 없는 표, 회색 기관 기재란 자동 제외, `[ ]동의`, "년 월 일", "시 분", "(서명 또는 인)" |
| 입력 검사 | 주민등록번호 형식·뒷자리 가림, 사업자등록번호 검증, 날짜 "YYYY. M. D." |
| 한국어 OCR | 오프라인, 스캔본 라벨 인식 (OCR 없을 때 라벨 20% → 켜면 83–90%) |
| 글꼴 | 나눔명조·나눔고딕 내장 (SIL OFL) |
| 기관 | 망분리 동작, 입력값 미기록(개인정보보호법 고려), 정해진 칸만 편집·접수 검증 |
| Evidence | Same Korean scanned forms: pdf-patch recall 0.99 vs English-trained CommonForms 0.10 (0.35 at a lowered threshold) |

## Second message (B2B/B2G data teams): machine-readable PDF

- KO: **겉만 OCR된 PDF를, AI가 정확히 읽는 PDF로.** 화면은 그대로, 속 텍스트·읽기 순서·표 구조·좌표를 바로잡습니다.
- EN: *Turn "OCR'd-on-the-surface" PDFs into truly machine-readable PDFs — same look, corrected text layer, reading order, tables and coordinates.*
- Four failure modes addressed: misrecognised characters (re-OCR diff + suspicious patterns → human review, text layer only),
  reading order (block reorder → rewrite invisible text in order), table structure (grid from rule detection → per-cell text + PDF structure
  tags + CSV/JSON), bbox mismatch (per-word boxes fitted to ink; visual edits only for real content errors, logged mode).
- Honest competition note: ABBYY FineReader's OCR editor and Acrobat's "correct recognized text" already do confidence-guided correction
  of the text layer. Differentiate on Korean admin documents, local/free/OSS, batch + API for RAG pipelines, agency-form closed loop.
- Proof metrics: CER, reading-order accuracy, table-cell accuracy, bbox IoU before/after on a Korean admin scan test set with ground truth.

## Korean landscape check (2026-11-29, out/codex/taskKR.result.md; 자유PDF claims re-read by a second agent)

- **Not unique in Korea.** 자유소프트 자유PDF (installed, Korean language pack) already highlights suspected OCR words for correction,
  batch-OCRs folders, and edits reading order / table and header-cell tags (Touch Up reading order). Whether corrections land in the hidden
  text layer of a scanned page was not confirmed from its docs. 로민 Textscope highlights low-confidence items for review (extraction).
- Most Korean document AI (Upstage, CLOVA, 한컴 데이터 로더, 사이냅, KT, LG CNS, 올거나이즈) **extracts out of the PDF** (JSON/HTML/Markdown);
  they do not write corrections back into the PDF.
- Do **not** claim "국내 유일/최초". Safe: "국내 문서 AI는 PDF에서 뽑아냅니다. pdf-patch는 PDF 자체를 고칩니다." +
  free/open-source/local, form filling + agency closed loop + machine-readable repair in one tool.
- Import candidates for "bring your own OCR": Upstage Document OCR (`words[].boundingBox` + `confidence`), Hancom OCR SDK (`words[].bbox` +
  `score`); CLOVA General OCR groups several words per box (needs splitting).
