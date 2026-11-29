# Positioning & messaging (draft, 2026-11-29)

Axis: **only the parts that matter change — the original stays, and every change is recorded.**
Avoid "undetectable"/"티 안 나게" wording (reads as a forgery tool). Avoid "all PDFs" without the caveat below.

## One-liners

- KO (recommended): **스캔본이든 한글 변환본이든, 필요한 칸만 채우고 고친다.**
- KO alt: 출력해서 손으로 쓰고 다시 스캔하는 신청서, 이제 그만. / 서식은 그대로, 칸만 채운다. 고친 기록은 파일이 기억한다.
- EN: *Fill and fix only the parts that matter — in scanned, OCR'd, or HWP-converted PDFs. Everything else stays untouched.*

## By audience

| Audience | Message | Proof points |
|---|---|---|
| 신청인 / applicants | 받은 PDF 신청서, 출력·스캔 없이 바로 작성. 스캔본도 원래 인쇄된 것처럼. | field detection P 0.94 / R 0.99 on real scanned forms; local only; free |
| 발급 기관 / issuers | 서식 PDF만 올리면, 신청인은 정해 둔 칸만 채웁니다. | editable-region policy, Korean field presets with validation |
| 접수 기관 / receivers | 정해진 칸 말고 바뀐 곳이 있으면 바로 알려 드립니다. | pixel-exact check outside allowed regions, highlighted diff |
| 기관 IT·보안 / IT & security | 업로드 없음, 망분리 동작, 입력값은 로그에 남지 않습니다. | 100% local, offline OCR, original revision + XMP log, AGPL |

## "All PDFs", honestly

- Say: 스캔본·OCR본·한글(HWP) 변환본 — 종류를 몰라도 알아서 판별합니다. (true: per-region routing)
- Caveat: 암호가 걸렸거나 전자서명된 PDF, 글자가 도형(윤곽선)으로 변환된 PDF는 지원하지 않습니다.

## Differentiators (sources: out/codex/taskQ.result.md, docs/DESIGN.md)

1. Writes in the form's font and the scan's texture instead of floating text boxes (Acrobat Fill & Sign, Preview, etc.).
2. Korean forms: HWP font-name recovery, `[ ]` boxes, 년/월/일 blanks; an English-trained detector (CommonForms FFDNet-L) reached recall 0.10 on the same scanned forms.
3. A free, local tool that enforces "only these fields" and verifies it on receipt — not found among the tools surveyed.
