# 기관용 PDF 서식 발급·작성·접수 검증 명세

설계안 v2 · 2026-11-29 · 대상은 발급 도구, 로컬 작성 UI·CLI, 접수 검증기와 기관 배포 담당자다. **MUST**는 출시 인수 조건, **SHOULD**는 예외 사유와 대체 시험을 기록해야 하는 권고다. 이 문서의 수치 제한과 성능 목표는 시범 배포 기준이다.

## 1. 목표, 범위와 신뢰 주체

**G1 (MUST)** 접수 검증의 질문은 “이 업무에 발급한 유효한 빈 서식에서 출발했고, 신청인에게 허용한 칸에만 규칙에 맞는 값이 들어갔는가?”이다. `PASS`는 그 질문에 한해 사용한다. 본인 확인, 입력 내용의 사실성, 접수 완료, 법적 원본 인정은 담당 업무의 판단이다. 출력·재스캔본의 자동 인증, 원문 영구 삭제, GPKI 연계, 납품 보안 인증은 이번 범위에서 제외한다.

| 주체 | 할 수 있는 일 | 신뢰의 근거와 한계 |
|---|---|---|
| 발급 기관 담당자 | 빈 서식·판·허용 칸 지정, 배포 요청 | 관리 단말의 발급 권한. 지정 실수는 자동 검증으로 발견하기 어려워 다른 담당자가 배포 전 검토한다. |
| 신청인 | 자신의 칸 작성·점검·저장 | 단말, PDF 편집기, 제출물, 제출자가 함께 보낸 정책·시각·로그는 접수자가 신뢰하지 않는다. |
| 접수 기관 담당자 | 업무 선택, 원본 바이트 접수·검증, 보완 요청, 기관 기재 | 기관 계정과 접수 시스템이 부여한 업무 권한. 담당자가 제출 PDF에서 주장하는 역할은 권한 근거가 될 수 없다. |
| 기관 IT 관리자 | 검증 실행 환경, 서식 대장·신뢰키·폐지 정보·시간 기준 배포 | 관리 단말과 별도 경로의 배포키를 신뢰한다. 발급 승인·접수 예외 승인·감사 기록 열람 권한을 분리한다. |

**G2 (MUST) 현재 구현에서 바꿀 점.** `policy.embed`의 2회 증분 저장과 2배율 비교는 유지한다. `policy.py`의 이름 기반 v1·`sort_keys=True`를 §3 스키마·JCS·외부 대장으로 교체한다. `verify.py`의 EOF 문자열 검색, 모든 칸 마스킹, 1 pt 팽창, 손실 압축 허용차 10, 잉크량으로 필수값 인정, 원문 위 PNG 출력을 §7로 교체한다. `--policy` 단독 통과와 판정에 영향을 주는 `--zoom/--dilate`를 기관 경로에서 없앤다. `fill.py`·`ui.Session`·CLI의 모든 쓰기 경로에 §6을 적용한다. 아래는 구현·인수 기준이며 기존 버전의 보장 범위로 표시하면 안 된다.

## 2. 위협 모델

**T1 (MUST)** 발급 시와 접수 시 다음 통제를 모두 시험한다. S는 사칭, T는 변조, R은 행위 부인, I는 정보 노출, D는 서비스 거부, E는 권한 상승이다. ‘서명’은 PDF 인증 서명 계층을 뜻한다.

| 위협 | 완화책 | 남는 위험 | 계층 |
|---|---|---|---|
| T 외부 편집기로 제목·인쇄 문구·기관 칸 변경 | 보호 객체 동결, 신청인 칸 밖 픽셀 전수 비교 | 허용 칸 안의 거짓 진술 | 도구·파일 검증 |
| T 주석·도장·자유 텍스트 추가 | 등록 위젯 외 주석 변화 거부, 주석 표시 상태로 렌더 | 허용된 문자로 쓴 주장 | 파일 검증·서명 |
| T/E 첨부·JavaScript·외부 실행 추가 | 모든 리비전의 객체 검사, 동작 실행 금지 | 미지원 형식은 확인 불가 | 파일 검증·도구 |
| T 쪽 삽입·삭제·바꿔치기·순서 변경 | 쪽 트리와 순서 있는 객체 참조열 대조 | 의도 자체는 식별 곤란 | 파일 검증·서명 |
| T/R 전체 저장·평탄화로 이력 제거, 중간 변경 뒤 복원 | 배포본 바이트 접두부와 연결된 모든 후속 리비전 확인 | 빈 배포본에서 새로 작성한 다른 분기는 구별 불가 | 파일 검증·업무 절차 |
| S/T 정책 삭제·위조·재등록 | 별도 승인 대장의 해시와 길이로 대조, 중복 정책 거부 | 발급키 탈취 | 파일 검증·서명·업무 절차 |
| S/T 만료·철회·구판 재사용 | 접수 업무, 접수일, 대장 허용 판을 함께 확인 | 철회 정보 반입 지연 | 파일 검증·업무 절차 |
| R 인쇄 후 재스캔 | 이력 없는 파일은 확인 불가. 종이 접수 절차로 이관 | 종이 단계의 변경을 소급 검증할 수 없음 | 파일 검증·업무 절차 |
| S 파일 전체 교체·타인 제출본 재사용 | 예상 업무·발급본 해시 고정. 접수 시스템에서 본인·건별 접수번호·중복 제출 확인 | 같은 공용 서식으로 만든 두 정상본의 작성자는 PDF만으로 식별 불가 | 파일 검증·서명·업무 절차 |
| E/R 발급자·접수자 공모, 내부자 월권 | 발급·승인 2인 분리, 외부 대장 서명, 제출 원본 별도 보존, 예외 승인 이력 감사 | 승인권자와 키 관리자가 함께 공모할 위험 | 업무 절차 |
| D/E 악성 PDF·압축 폭탄·파서 결함 | 격리 프로세스, 권한·자원 제한, 실행형 콘텐츠 거부, 패치된 오프라인 빌드 | 엔진의 미공개 결함 | 도구·파일 검증 |
| I 보고서·로그·임시 파일·이전 리비전의 정보 노출 | 허용 항목만 출력, 이미지 없는 위치도, 값 포함 레시피 차단, 임시 파일 정리 | 제출 PDF와 사용자가 만든 사본에는 개인정보가 존재 | 도구·업무 절차 |

## 3. 정책 데이터와 발급본 결합

**D1 (MUST) 직렬화 계약.** 아래는 Policy의 JSON Schema Draft 2020-12다. `schema_version`은 읽기 규약, `version`은 기관이 올리는 서식 판 번호다. 기관·서식·칸·그룹 ID는 기계용 코드로 발급하고 개인 식별값을 쓰지 않는다. `issuer`는 키 목록에 등록된 기관 코드다. 화면의 기관명은 신뢰 대장에서 읽는다. [JSON Schema 규격](https://json-schema.org/draft/2020-12)

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "type": "object", "additionalProperties": false,
  "required": ["schema_version","form_id","version","issuer","valid_from","valid_to","profile","pages","fields","choice_groups"],
  "properties": {
    "schema_version": {"const": 2},
    "form_id": {"$ref":"#/$defs/id"}, "issuer": {"$ref":"#/$defs/id"},
    "version": {"type":"integer","minimum":1,"maximum":2147483647},
    "valid_from": {"$ref":"#/$defs/date"}, "valid_to": {"$ref":"#/$defs/date"},
    "profile": {"enum":["layer","acroform"]},
    "pages": {"type":"array","minItems":1,"maxItems":50,"items":{"type":"string","pattern":"^[0-9a-f]{64}$"}},
    "fields": {"type":"array","minItems":1,"maxItems":512,"items":{"$ref":"#/$defs/field"}},
    "choice_groups": {"type":"array","maxItems":128,"items":{"$ref":"#/$defs/group"}}
  },
  "$defs": {
    "id": {"type":"string","pattern":"^[a-z][a-z0-9_-]{0,47}$"},
    "label": {"type":"string","minLength":1,"maxLength":80},
    "date": {"type":"string","format":"date","pattern":"^[0-9]{4}-[0-9]{2}-[0-9]{2}$"},
    "rect": {"type":"array","minItems":4,"maxItems":4,"items":{"type":"number","minimum":0,"multipleOf":0.01}},
    "constraints": {
      "type":"object","additionalProperties":false,
      "properties":{"max_length":{"type":"integer","minimum":1,"maximum":256},"pattern":{"type":"string","minLength":1,"maxLength":128}}
    },
    "field": {
      "type":"object","additionalProperties":false,
      "required":["id","label","page","rect","role","type","required","constraints","tab_order"],
      "properties":{
        "id":{"$ref":"#/$defs/id"},"label":{"$ref":"#/$defs/label"},
        "page":{"type":"integer","minimum":1,"maximum":50},"rect":{"$ref":"#/$defs/rect"},
        "role":{"enum":["applicant","office"]},
        "type":{"enum":["name","rrn_masked","birth_date","date","phone","mobile","address","email","business_no","amount","number","checkbox","signature_placeholder","text"]},
        "required":{"type":"boolean"},"constraints":{"$ref":"#/$defs/constraints"},
        "tab_order":{"type":"integer","minimum":1,"maximum":512}
      }
    },
    "group": {
      "type":"object","additionalProperties":false,
      "required":["id","label","members","required"],
      "properties":{"id":{"$ref":"#/$defs/id"},"label":{"$ref":"#/$defs/label"},"required":{"type":"boolean"},
        "members":{"type":"array","minItems":2,"maxItems":32,"uniqueItems":true,"items":{"$ref":"#/$defs/id"}}}
    }
  }
}
```

**D2 (MUST) 의미 검증.** `page`는 1부터, `rect=[x0,y0,x1,y1]`는 회전 전 보이는 CropBox 왼쪽 위가 (0,0), 오른쪽·아래가 양수인 물리 pt(1/72인치)다. v2는 `/UserUnit=1`만 발급한다. CropBox 원점 이동과 Y축 반전은 PDF 사용자 좌표 입출력 때 한 번, 화면 회전은 표시 때 한 번 적용한다(`geometry.py`). 소수점 둘째 자리까지의 십진수를 정확히 검사한다. 실재 쪽, `0≤x0<x1≤폭` 및 `0≤y0<y1≤높이`, 칸 내부 비중첩, 테두리·라벨·인장 미포함이 발급 조건이다. ID는 필드·그룹 전체에서 유일, 탭 순서는 1…칸 수의 순열이다. 그룹 구성원은 같은 역할의 연속 탭 순서 체크박스이며 개별 `required=false`, 중복 소속 불가다. 서명 자리는 `required=false`다. 정책 문자열은 NFC, 앞뒤 공백·제어 문자·줄바꿈 금지, ID·날짜·해시는 전체 일치로 검사한다. 날짜는 실제 양력 날짜이며 시작일≤종료일이다.

**D3 (MUST) 기준 바이트.** 승인할 빈 원본을 R0, 정적 칸·글꼴과 정책을 넣은 완결 리비전을 R1이라 한다. 카탈로그 XMP `urn:pdf-patch:ns:1.0`의 `Policy`는 UTF-8 JCS JSON을 XML 문자 데이터로 이스케이프해 보관한다. 중복 JSON 키, 비정상 유니코드, 비유한 수, 미지 속성을 거부한다. 발급자는 발급 **전** 문자열을 NFC로 만든다. 검증자는 입력을 고쳐서 정규화하지 않는다. `policy_hash=SHA256(JCS(policy))`, `base_hash=SHA256(R1의 실제 전체 바이트)`다. 해시 표기는 소문자 hex 64자. XML·개행·EOF를 다시 직렬화해 파일 해시를 만들면 안 된다. R2에서만 `PolicyBase=base_hash`를 증분 추가한다. 이 절차로 자기 해시 순환을 피한다. 인증 서명을 선택하면 R2 뒤에 서명한다. 최종 빈 배포본 B는 R2 또는 그 서명 리비전이다. [RFC 8785 §§3.1–3.2](https://www.rfc-editor.org/rfc/rfc8785.html)

**D4 (MUST) 독립 신뢰 대장.** IT 관리자는 설치 시 고정한 기관 공개키로 서명 검증한 대장만 반입한다. 대장의 JCS 바이트에 Ed25519 분리 서명을 붙인다. 대장에는 순증 `serial`, 유효 시각(UTC), 업무별 허용 `issuer/form_id/version`과 활성·철회 상태, `policy_hash, base_len, base_hash, issued_len, issued_hash=SHA256(B)`, 검증 프로파일 빌드 ID, 인증 서명 요구 여부·허용 서명자 키 지문을 둔다. 승인한 B 원본도 보관한다. 폐지·키 교체는 기존 신뢰키 또는 별도 관리 절차로 승인한다. 대장 서명 불일치·만료·일련번호 후퇴 시 설치를 거부한다. 접수 시스템이 고른 업무와 신뢰할 접수시각(Asia/Seoul의 날짜, 양 끝 날짜 포함)으로 판을 확인한다. 신청인의 PC 시계·함께 보낸 JSON으로 대체할 수 없다.

**D5 (MUST) 개정·재사용.** `pages[i]`는 R0의 쪽 지문이다. §7의 고정 렌더러로 주석 포함 빈 쪽을 렌더해 `SHA256(JCS([프로파일빌드ID,MediaBox,CropBox,Rotate,UserUnit,픽셀폭,픽셀높이]) || 0x00 || RGB행우선바이트)`를 계산한다. 박스는 회전 전 PDF 좌표, 생략된 값은 상속·기본값을 해석한다. 템플릿 JSON은 정책 사본이며 키·값·서명은 담지 않는다. 같은 `issuer+form_id`, 동일 빌드에서 지문이 양쪽에 각각 한 번씩 있는 쪽만 위치와 ID를 초안에 복사한다. 순서가 바뀌면 새 쪽 번호를 제안한다. 중복·불일치·빌드 변경 쪽은 수동 매칭과 재검토가 필요하다. 동일 의미 칸만 ID를 유지하고 폐기 ID는 재사용하지 않는다. 쪽·라벨·규칙·기간·출력 프로파일 변경은 새 `version`으로 재발급한다. 동일 판 해시 교체 금지. v1은 발급 화면에서만 초안으로 가져오며 역할·ID·기간을 확인한 뒤 재발급한다. 접수 중 자동 승격·구판 값 이사는 금지한다.

## 4. 파일 저장, 호환성과 인증 서명

**I1 (MUST)** 기계 판단의 근거는 §3의 XMP와 별도 대장이다. R1에는 `Policy` 하나, R2부터는 `Policy`와 `PolicyBase`가 각각 하나여야 한다. RDF 접두사와 관계없이 URI와 로컬 이름으로 찾고 속성식·요소식 중복이나 모호한 RDF를 거부한다. 외부 개체·DTD·네트워크 참조를 끈 XML 파서를 쓴다. 내장 파일은 뷰어별 노출·추출 방식이 다르고 별도 파일을 운반할 수 있어 정책·템플릿을 첨부하지 않는다. 서식당 프로파일은 하나만 발급한다.

| 프로파일 | 발급 시 준비 | 제출 시 변경 가능한 내용 |
|---|---|---|
| `layer` (기본) | 쪽 내용 끝에 칸별 빈 Form XObject를 배치한다. 칸마다 고유 참조, BBox·클립·스타일·글꼴·칸 ID 대응표를 B에서 확정한다. | 신청인 칸의 지정 스트림 내용만 §7의 단일 값 표현으로 교체하고 값 없는 XMP 로그를 추가한다. 스캔 배경·기존 OCR은 보존한다. |
| `acroform` (선택) | `acroform.make_fillable`을 정책 ID 기반으로 내보낸다. `/T=id`, `/TU=label`, 단일 줄 `/Tx` 또는 `/Btn`, 빈 기본값, `/NeedAppearances=false`, 인쇄 가능 `/F`, 한글 포함 고정 글꼴과 정상 `/AP/N`을 준비한다. | 기존 신청인 위젯의 `/V`, 상태 `/AS`, 필요할 때 소유가 유일한 정상 외관 스트림만 허용한다. 페이지 본문·XMP 로그는 수정하지 않는다. |

**I2 (MUST)** `/Ff`의 ReadOnly(비트 1, 값 1)는 기관 칸·서명 자리에, Required(비트 2, 값 2)는 작성 대상 필수 칸에 둔다. 단일 체크는 `/Off`·`/Yes`, 택일은 부모 `/T=group.id`·Radio 플래그(비트 16)와 개별 자식 위젯의 on 이름 `/member_id`로 매핑한다. 필수 그룹은 부모에 Required를 둔다. 빈 선택은 `/Off`다. 툴팁·읽기 순서·탭 이동을 시험한다. 배포 전 기존 위젯의 ID·위치·값 충돌을 해결한다. 플래그는 외부 도구의 쓰기 권한 통제가 될 수 없다. [PDF 1.7 §§12.5, 12.7](https://opensource.adobe.com/dc-acrobat-sdk-docs/standards/pdfstandards/pdf/PDF32000_2008.pdf)

**I3 (MUST)** 인증 서명은 발급 시 마지막 변경이며 PDF의 첫 서명이다. PDF 1.7 DocMDP에서 P=1은 변경 금지, P=2는 양식 입력·페이지 템플릿 인스턴스 생성·서명 허용, P=3은 P=2에 주석 작성·변경·삭제를 더한다. 기관 작성용 발급은 `acroform`+명시적 P=2만 지원한다. 기관 칸은 발급 서명 필드의 `/Lock /Action /Include /Fields [...]`에 완전한 필드명으로 열거하고 서명 시 FieldMDP 참조에 반영한다. `/Lock`은 해당 필드 서명 시 효력이 생긴다. 접수는 서명의 ByteRange(서명값 자리만 제외한 해당 리비전 전체), CMS 무결성, 신뢰 체인·키 지문·시간·반입한 폐지 자료, DocMDP·FieldMDP 후속 변경을 모두 검사한다. 서명 유효여도 새 쪽·주석·신청인 서명 추가는 기관 정책 위반이다. P=1은 열람용, P=3은 시범 발급 범위 밖이다. 서명 검사기나 최신 증거가 없으면 확인 불가, 필수 서명 제거·깨진 서명·확인된 폐지는 불일치다. [PDF 표 233·254·256](https://opensource.adobe.com/dc-acrobat-sdk-docs/standards/pdfstandards/pdf/PDF32000_2008.pdf) · [pyHanko 증분 변경 검증](https://docs.pyhanko.eu/en/latest/lib-guide/validation/diff-analysis.html)

**I4 (MUST) 뷰어별 지원 약속.** 네 뷰어 모두 사용자 정의 XMP 정책 집행을 전제하지 않는다. 지원표는 OS·제품·빌드·저장 동작별로 아래 왕복 시험을 통과한 조합만 게시한다.

| 뷰어 | 안내할 동작 | 시범 인수에서 확인할 점 |
|---|---|---|
| Acrobat Reader/Acrobat | 대화형 양식 입력·저장, Acrobat의 인증 상태 확인 | 한글 외관, 기관 칸 잠금, 체크·택일, 증분 저장, P=2 판정. [Adobe 양식](https://helpx.adobe.com/acrobat/using/filling-pdf-forms.html) · [인증 서명](https://helpx.adobe.com/acrobat/using/certificate-based-signatures.html) |
| Chrome PDF 뷰어 | 로컬 사본에 변경사항을 포함해 저장 | 필드 입력과 주석 도구를 구별한다. 그리기·텍스트 추가·인쇄 PDF의 결과를 각각 검증한다. [Google Chrome 도움말](https://support.google.com/chrome/answer/16215622?co=GENIE.Platform%3DDesktop&hl=en-B) |
| macOS 미리보기 | 양식 칸 입력. 별도 텍스트 상자·손서명은 주석일 수 있음 | 저장 후 필드·외관·이력 보존 여부와 텍스트 상자 거부를 확인한다. [Apple 미리보기](https://support.apple.com/ko-kr/guide/preview/prvw35725/11.0/mac/27) |
| 한PDF | 로컬 열람·확대·주석 기능 | 양식 저장·DocMDP 판정 지원은 설치판별 실측 전까지 미확인으로 표시한다. 스티커·도장 추가본의 거부를 시험한다. [한컴 한PDF 도움말](https://help.hancom.com/docs/ko-KR/mergedProjects/hpdf/topics/hancomoffice/pdf/pdf_intro.html) |

**I5 (MUST)** 입력 100 MiB, 정책 JCS 256 KiB, XMP 해제 후 1 MiB, 50쪽·512칸·128그룹·32리비전(각각 포함)이 상한이다. 발급 화면은 저장 전에 예상 초과를 알리고, 접수기는 §7의 격리 한도를 적용한다.

## 5. 칸별 입력·표시 계약

**F1 (MUST)** UI·CLI·검증기는 동일한 순수 검증 함수를 쓴다. 문자열은 NFC, 전각 ASCII 숫자만 반각으로 변환하고 양끝 U+0020을 제거한다. 내부 공백은 보존한다. 줄바꿈·제어 문자·방향 제어·영폭 포맷 문자(Unicode Cc/Cf)·서로게이트는 거부한다. 정규식은 Unicode 모드의 **전체 문자열 일치**, 아래 `D=[0-9]`다. 길이는 NFC 뒤 유니코드 코드 포인트 수다. 빈 선택 칸은 추가 검증을 생략한다. 제출본의 값과 외관은 아래 **출력형**과 일치해야 한다. 추가 `constraints.pattern`은 RE2 문법으로 출력형 전체에 적용하고 `max_length`는 출력형 길이의 상한을 더 낮춘다. 두 옵션은 체크박스·서명 자리에는 허용하지 않는다. 사용자 제공 스크립트를 실행하지 않는다.

| 종류 | 입력 판정 → PDF에 쓰는 형식 | 오류 문구(그대로 표시) |
|---|---|---|
| `name` 성명 | 1~60자. `\p{L}[\p{L}\p{M}]*(?:[ ·'’-]\p{L}[\p{L}\p{M}]*)*`. 언어별 글자·복성·띄어쓰기 보존 | 이름에 쓸 수 없는 문자가 있어요. 글자와 이름 사이의 공백이나 기호를 확인해 주세요. |
| `date` 날짜, `birth_date` 생년월일 | `D{8}`(연월일), `D{4}-D{2}-D{2}` 또는 `D{4}\. ?D{1,2}\. ?D{1,2}\.`. 양력 0001~9999, 윤년·월별 일수 검사. 출력은 `YYYY. M. D.`(예 `2024. 2. 29.`). 생년월일은 기준일 이후 거부(작성은 작성일, 검증은 접수일) | 실제 달력에 있는 날짜를 입력해 주세요. / 생년월일은 오늘까지 입력할 수 있어요. |
| `rrn_masked` 주민등록번호 앞자리 | `D{6}` 또는 `D{6}-\*{7}`. YY·MM·DD가 1900+YY 또는 2000+YY에서 가능한 날짜인지 검사한다. 출력·검색 텍스트·`/V`는 `YYMMDD-*******`. UI 입력은 앞 6자리만, 뒷 7자리는 고정 표시. 13자리 붙여넣기·CLI 입력은 통째로 거부하며 자르거나 임시 저장하지 않는다. | 앞 6자리만 입력해 주세요. 뒷자리는 입력하지 마세요. |
| `mobile` 휴대전화 | `010` + 4 + 4자리. 입력은 연속 숫자 또는 올바른 두 하이픈 구분. 출력 `010-NNNN-NNNN` | 010으로 시작하는 휴대전화 번호 11자리를 입력해 주세요. |
| `phone` 연락처 | 이번 판의 국내 번호 범위는 `02` 또는 `0(?:3[1-3]\|4[1-4]\|5[1-5]\|6[1-4])` + 3~4 + 4자리, `070` 또는 `010` + 4 + 4자리다. 접두부를 먼저 분리하고 나머지 마지막 4자리 앞에서 나눈다. 숫자열 또는 정확한 그룹 사이에 하이픈 두 개 허용. 출력은 세 그룹을 `-`로 연결 | 지역번호나 010, 070을 포함해 전화번호를 입력해 주세요. |
| `business_no` 사업자등록번호 | 숫자 10자리 또는 3-2-5자리. 첫 아홉 자리 `d1…d9`와 가중치 `[1,3,7,1,3,7,1,3,5]`의 내적에 `floor(5*d9/10)`를 더해 S를 구한다. `d10=(10−S mod 10) mod 10`이고 전체가 0이 아니어야 한다. 출력 3-2-5, 등록 상태 조회는 별도 업무다. | 사업자등록번호 10자리와 마지막 숫자를 확인해 주세요. |
| `amount` 금액, `number` 정수 | 금액은 `0`, `[1-9]D{0,14}` 또는 첫 1~3자리 뒤 정확한 3자리 쉼표 그룹(총 15자리 이하). 부호·소수·통화기호 거부, 원 단위 정수를 오른쪽부터 3자리씩 쉼표로 표시. 정수는 `-?(?:0\|[1-9]D{0,14})`, `-0`은 `0`으로 출력, 구분자 없음 | 금액은 원 단위로 15자리까지 입력해 주세요. / 정수는 숫자 15자리까지 입력해 주세요. |
| `email` 이메일 | 이번 판은 ASCII 주소. `A=[A-Za-z0-9_%+-]+`, 로컬부 `A(?:\.A)*`(≤64자). 도메인 라벨 `[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?`이 점으로 이어진 2개 이상. 전체 ≤254자. 도메인만 소문자로 표시 | 이메일 주소의 아이디와 도메인을 확인해 주세요. |
| `address` 주소, `text` 자유 텍스트 | 한 줄, 각각 1~200자·1~256자. F1 금지 문자 외의 인쇄 가능한 문자(Unicode L/M/N/P/S와 U+0020). 내부 공백·문장부호 유지 | 주소를 한 줄로 200자 이내로 입력해 주세요. / 내용을 한 줄로 256자 이내로 입력해 주세요. |
| `checkbox` 체크·택일 | 입력은 JSON 불리언, CLI 단일 문자열은 `true`·`false`만 허용. 필수 단일은 true, 필수 그룹은 정확히 1개, 선택 그룹은 0~1개. 선택 변경은 이전 항목 해제와 한 번에 반영. 외부 위젯은 I2 상태로 해석 | 이 항목에 체크해 주세요. / 항목 하나를 선택해 주세요. / 항목은 하나만 선택할 수 있어요. |
| `signature_placeholder` 서명 자리 | 읽기 전용 위치 안내. 문자·그림·도장 입력 금지. 업무상 서명이 필요하면 별도 서명 절차를 안내 | 이 서명란은 기관이 안내한 방법으로 작성해 주세요. |

사업자등록번호의 검증번호는 오입력 검사용이다. [정부민원안내콜센터 번호 구성](https://www.110.go.kr/data/counselView.do?curPage=311&num=A01_659911&scCate1=&scCate2=&scIntt=&scText=&scType=) · [검산 구현](https://raw.githubusercontent.com/behzad-amini/presidio-pii-detection/main/presidio-analyzer/presidio_analyzer/predefined_recognizers/country_specific/korea/kr_brn_recognizer.py)

**F2 (MUST)** 입력 조합 중에는 검사하지 않고 포커스 이탈·적용 시 검사한다. 비어 있는 신청인 필수 칸은 편집 중 허용하고 ‘제출용 PDF 저장’과 접수 검증에서 차단한다. 기관 필수는 기관 기록 완료 단계에서만 검사한다. 오류 우선순위는 금지 문자·자료형 → 필수 → 프리셋 → 추가 길이·패턴 → 글자 맞춤이다. 각각 공통 문구는 “입력할 수 없는 문자나 값이 있어요.”, “필수 항목을 입력해 주세요.”, 표의 문구, “{N}자 이내로 입력해 주세요.” 또는 “이 칸의 입력 형식을 확인해 주세요.”, “내용이 칸을 벗어나요. 글자 수를 줄여 주세요.”다. 오버플로를 잘라 저장하면 안 된다. 오류 제목에 신뢰한 칸 라벨을 별도로 붙인다.

## 6. 편집 권한과 진입 경로

**E1 (MUST)** 기관 모드는 읽기 직후, 미리보기 전, 저장 직전 같은 정책·대장·역할 검사를 서버와 라이브러리 쓰기 경계에서 수행한다. UI 비활성화만으로 집행할 수 없다. 제출 파일에서 정책이 없어도 기관 모드는 일반 편집기로 자동 전환하지 않는다. 발급 권한으로 빈 원본을 등록하는 경로만 예외다. 일반 배포의 비기관 PDF 편집은 기존 진입점을 유지한다.

| 경로 | 허용 | 차단·결과 |
|---|---|---|
| 작성 UI, 세션 API | 신뢰한 신청인 ID에 입력, 체크, 현재 세션 값 변경·비우기, 실행 취소·다시 실행, §5 점검 | 자유 위치·스타일·칸 추가/삭제·역할 변경·인쇄 글자 수정·값 포함 레시피 가져오기/내보내기 거부. 직접 API 요청도 같은 오류 |
| CLI `fill` | `--values -`로 표준입력 JSON `{id:값}`. 서식의 ID로만 일괄 적용 | 기관 모드에서 셸 기록에 남는 `--set`, 임의 필드 목록·좌표·라벨 매칭·스타일 재정의 거부. 미지 ID나 오류 하나면 전체 취소 |
| `edit` / `edit-printed` / 지우기 | ‘입력 지우기’는 현재 초안의 자기 칸 값을 빈 상태로 되돌림 | 사각형 직접 편집, 글리프 복제, `fill --erase`·UI의 원본 잉크 지우기, 저수준 래스터 지우기 전부 차단. 원본 글리프로 폰트를 생성하지 않는다. |
| `fields`·`policy show/create` | 작성에서는 등록 칸만 읽기. 후보 감지·OCR·칸 지정·새 발급은 서식 설정에서만 | 제출본을 재발급 원본으로 사용하거나 같은 판 덮어쓰기 금지. 승인 전 산출물은 배포 목록에 올리지 않는다. |
| 저장·재시도 | 매 작업은 B에서 연 메모리 초안 기준. 제출용 사본은 B를 그대로 복사해 마지막 값만 한 번 증분 저장, 검증 후 원자적 이름 변경 | 원본·접수본 덮어쓰기 금지. 실패·취소·디스크 부족 시 부분 PDF를 배포하지 않는다. 저장 후 다시 고치려면 B에서 새 사본 작성. 동시 세션은 분리하고 낡은 세션 요청은 거부 |

**E2 (MUST)** 시범판의 신청인 PDF에는 기관 칸을 끝까지 잠근다. 접수 담당자는 관리 단말에서 기관 OS 계정·로컬 관리 그룹으로 인증한 뒤 검증을 통과한 접수본의 별도 업무 기록에 기관 값을 기재한다. 기록은 접수 시스템이 보관하는 제출본 SHA-256·접수 건과 연결하며 원본 PDF는 읽기 전용으로 보관한다. 신청인 PC의 ‘기관 모드’ 선택·PIN·설정 파일·XMP 역할값으로는 오프라인 신원이 증명되지 않는다. 관리 계정 확인이 불가능한 단말은 열람·신청인 작성만 허용한다. 기관 칸을 PDF에 다시 쓰는 기능은 별도의 담당자 서명·후속 검증 계약이 필요한 후속 범위다.

## 7. 접수 검증 알고리즘과 출력

**V1 (MUST) 입력·리비전.** 입력은 제출 PDF, 접수 업무, 기관 접수시각, D4의 대장·B·신뢰 자료 및 고정 빌드다. 임시 읽기 전용 핸들 한 개에서 해시와 파싱을 수행한다. 사전 격리 후 마지막 `startxref`에서 고전 xref 표·xref stream과 `/Prev`를 역추적한다. 객체 스트림·세대 번호를 풀고 각 xref에 대응하는 trailer·`startxref`·`%%EOF`를 문법으로 검증한다. 하이브리드의 `/XRefStm`은 같은 리비전의 보조 인덱스다. 순환·범위 초과·충돌·이중 해석·연결되지 않은 후속 바이트·자동 복구 파싱은 통과시키지 않는다. 스트림 속 EOF 문자열을 경계로 쓸 수 없다. 끝 개행을 포함한 R1·B의 정확한 길이는 대장에서 얻는다. 해당 길이가 실제 완결 경계인지, 두 접두부 해시, 각 순서의 XMP와 대장 정책 해시, 기대 업무·허용 판·기간·철회 여부를 확인한다. 서명이 있는 B는 I3도 필수다.

**V2 (MUST) 객체 변경.** R1→R2에는 해시 메타데이터와 필수 저장 구조, R2→서명 B에는 등록된 인증 서명 관련 변경만 허용한다. B 이후는 **인접 리비전마다** 변경·추가·삭제 객체를 열거한다. B와 최종본도 다시 대조한다. 신청인 입력을 허용하는 참조 경로와 객체 키만 다음처럼 연다.

| 대상 | 검사 규칙 |
|---|---|
| 쪽·자원 | 쪽 수·순서 있는 간접 참조(번호와 세대)·상속된 Media/Crop/기타 쪽 상자·Rotate·UserUnit·내용 스트림·공유 자원 동결. 동일하게 보이는 두 쪽의 교환도 실패. 글꼴 프로그램·Encoding·ToUnicode·ICC·이미지·마스크·OCG·접근성 구조와 기존 숨은 OCR도 동결 |
| `layer` | B의 칸별 전용 스트림만 갱신. 빈 스트림 또는 고정 작성기가 해당 ID·정규값으로 재생성한 디코딩 바이트와 정확히 같아야 한다. 텍스트 칸은 보이는 글자와 같은 `/ActualText`, 체크는 사전 정의 표시 하나. 글자 해석은 B의 글꼴·ToUnicode로, 새 숨은 텍스트·임의 도형·외부 참조 금지. 신청인용 객체가 다른 위치에서도 참조되면 발급 거부 |
| `acroform` | B에서 완전한 필드명·부모/자식·쪽·Rect·고정 플래그·글꼴·AP 소유권을 확정한다. `/V`와 `/AS`, 선택 외관, 검색되는 글자와 보이는 글자의 일치를 검사한다. 텍스트 외관은 §5 출력 문자열을 B의 글꼴로 한 번 표시·클립하는 연산만 허용하고 글리프열·잉크 경계·색/불투명도·페이지 합성 결과를 독립 생성한 기준 외관과 대조한다. 새 AP 객체는 해당 위젯 전용이며 같은 제약을 받는다. 값 없는 그림·검은 픽셀 수·OCR 추정으로 필수 충족 판정 금지 |
| 주석·동작·첨부 | 발급 원본의 정적 요소는 사전 심사. 등록 위젯 외 주석의 생성·삭제·변경, 도장, 링크 변경, 서명 추가, XFA·RichMedia·EmbeddedFiles·/AF·FileAttachment·JS·/AA·OpenAction·Launch·원격 이동·전송 동작은 거부. 도달 가능한 객체와 신규·재정의된 미참조 객체 모두 검사 |
| 메타데이터·저장 구조 | 카탈로그·Info·임의 XMP 변경 금지. `layer`는 기존 XMP 속성과 로그를 보존하고 실제 변경 필드당 `{field_id,page,rect,mode,when,tool}` 한 건만 추가(값 없음, mode=fill/clear, UTC 초, 등록 빌드). 범위·모드·건수 대조. `acroform`은 로그 없이 검증한다. xref/트레일러의 오프셋·크기·Prev 및 두 번째 파일 ID 갱신만 구조상 허용. 로그는 작성자 인증 자료가 아니다. |

**V3 (MUST) 픽셀 판정.** 발급 묶음의 매니페스트에 MuPDF/PyMuPDF·글꼴·ICC·래스터화 옵션의 버전과 바이너리 SHA-256을 고정한다. 시스템 글꼴 대체를 금지하고 발급 때 모든 글리프를 확인한다. 매 리비전을 같은 빌드·CropBox·회전으로 2 px/pt(144 dpi), 8비트 RGB, 백색 불투명 배경, 고정 sRGB 변환, AA 8비트, `alpha=False, annots=True`로 그린다. 별도 위젯 그리기가 필요한 엔진에서는 AP 합성까지 확인한다. 화면용 강조·선택·커서는 끈다. 독립 PDFium 렌더는 릴리스 교차 시험에 사용한다. 엔진 간 픽셀을 직접 빼지 않는다. [PyMuPDF Page.get_pixmap](https://pymupdf.readthedocs.io/en/latest/page.html)

쪽마다 B의 변환으로 신청인 **입력 가능** 칸만 회전·크롭·배율 적용한다. 표시 사각형 `[l,t,r,b]` 안에 단위 픽셀 사각형 전체가 들어가는 정수 범위 `[ceil(l),floor(r)) × [ceil(t),floor(b))`의 합집합을 마스크로 쓴다. 기관 칸과 서명 자리는 항상 보호한다. 경계 팽창 **0 pt/0 px**, 채널 차 허용 **0**, 허용 픽셀 수 **0**. 밖의 RGB 한 채널이 1만 달라도 `OUTSIDE_PIXEL`이다. 작성기는 안쪽 여백 1 pt와 명시적 클립을 사용한다. 칸 안도 V2와 정규값의 기준 외관 재생성 비교를 거친다. 작업 중 계산은 페이지 또는 타일 단위로 하고 경계 표본은 전체 쪽과 같아야 한다.

**V4 (MUST) 스캔 경로.** 발급받은 빈 스캔 PDF도 배경 이미지의 원래 압축 스트림·배치·마스크·색공간을 B에 고정한다. 기관 모드의 `fill`은 스캔이어도 원 이미지 재인코딩 대신 I1의 칸을 채운다. 빈 JPEG를 발급 전에 정규화해야 하면 R0 확정 전에 처리하고 새 B를 배포한다. 기존 일반 모드가 우리 도구로 저장한 CCITT/Flate·JPEG/JPX 페이지도 예외가 없다. B가 있으면 해제 전 이미지 스트림·속성 교체는 픽셀이 같아도 `OBJECT_CHANGE`, 보호 픽셀까지 달라지면 `OUTSIDE_PIXEL`도 기록한다. B·이력이 없는 재인코딩본·종이 재스캔본은 `HISTORY_MISSING`으로 수작업 확인한다. 평균 오차·JPEG 품질·같은 양자화 표·시각적 유사도로 통과시키지 않는다.

**V5 (MUST) 상태·보고서·CLI.** 확인된 위반은 `FAIL`(1), 검사 근거 부족은 `INDETERMINATE`(2), 전 검사 완료는 `PASS`(0)다. CLI 사용 오류·파일 I/O·예기치 않은 작업자 종료는 `ERROR`(3). 격리 실패 등 실행 자체가 실패하면 검증 보고서 대신 고정 오류 코드만 반환한다. 검사 중 여러 결과가 있으면 입증한 위반이 근거 부족보다 우선한다. B와 무관한 파일에서 업무 기대값을 입증하지 못하면 서식 변조를 단정하지 않는다. B가 남고 정책이 사라졌으면 `FAIL`, 전체 저장으로 B를 찾을 수 없으면 `INDETERMINATE`다. 지원하지 않는 증거를 통과로 승격하는 UI 버튼은 두지 않는다.

`verify 제출.pdf --registry <관리대장> --workflow <업무ID> --received-at <기관시각> --json`의 stdout은 UTF-8 JCS 보고서 하나와 LF다. 운영 시 업무·시각은 접수 시스템에서 제공한다. stderr와 UI 상세는 고정 문구 사전에서만 만든다. 다음은 보고서의 닫힌 계약이다. 모든 키가 필수이며 아래에 없는 키는 거부한다.

```text
report = {report_version:1, status:PASS|FAIL|INDETERMINATE, profile_build:id,
          registry_serial:int|null, as_of:UTC초, form:null|{issuer:id,form_id:id,version:int},
          checks:{trust:state,history:state,objects:state,pixels:state,fields:state,signature:state},
          revision_count:int|null, findings:[finding]}
state = OK | VIOLATION | UNKNOWN | NOT_RUN | NA
finding = {code:enum, revision:int|null, page:int|null, field_id:id|null,
           bbox_px:null|[left,top,right,bottom], pixel_count:int|null}
```

정수 인덱스는 리비전 0부터, 쪽 1부터다. `bbox_px`는 표시 좌표의 반열림 범위이며 쪽·리비전별 보호 픽셀 전체의 최소 경계 상자 한 개와 차이 픽셀 수만 내보낸다. `form`·`field_id`에는 대장에서 확인한 코드만 쓴다. 서명 미선택은 NA, 완료 전 중단한 단계는 NOT_RUN이다. 위반 코드는 `FORM_MISMATCH, EDITION_INVALID, POLICY_CHANGED, SIG_INVALID, PAGE_CHANGE, ACTIVE_CONTENT, OBJECT_CHANGE, LOG_INVALID, OFFICE_CHANGE, OUTSIDE_PIXEL, VALUE_MISMATCH, REQUIRED, FORMAT`, 미확정 코드는 `TRUST_UNKNOWN, HISTORY_MISSING, UNSUPPORTED, LIMIT, EVIDENCE_MISSING`다. 검증할 수 없는 외관은 `UNSUPPORTED`, 규칙으로 입증한 값·외관 불일치는 `VALUE_MISMATCH`다. findings는 `revision,page,field_id,code` 순(널 먼저, ASCII 오름차순), 동일 항목은 한 번만 출력한다. 동일 파일·대장·접수시각·빌드면 바이트가 같아야 한다. 파일명·경로·입력값·값 해시·자유 문자열·인증서 주체명·원문 픽셀은 출력 금지다. 위치도는 빈 쪽 윤곽에 경계와 쪽 번호만 표시한다.

**V6 (MUST) 자원 예산.** 격리 작업자에 네트워크·하위 프로세스·PDF 액션 권한을 주지 않는다. 쪽당 20 Mpx, 객체 10만 개, 참조 깊이 64, 스트림당 해제 64 MiB·작업당 누적 1 GiB, 작업 메모리 768 MiB, 벽시계 90초 제한. 입력 크기·예상 렌더 크기는 할당 전에 검사하고 한도 초과 시 `LIMIT`, 자동 재시도·부분 통과 금지. 4코어·8 GiB·SSD 기준 A4 10쪽/10 MiB/100칸, B 이후 1회 저장 자료 30건의 로컬 검증 p95 목표는 10초, 최대 RSS 목표는 512 MiB다. 진행 쪽·취소를 표시한다.
