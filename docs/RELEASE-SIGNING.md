# 배포 파일 서명 준비 (유지관리자가 직접 할 일)

## macOS — Apple Developer ID + 공증
1. https://developer.apple.com/programs/ 에서 Apple Developer Program 가입(개인, 연회비). Apple ID에 2단계 인증 필요.
2. Certificates → **Developer ID Application** 인증서 생성 → 키체인에서 `.p12`로 내보내기(암호 설정).
3. App Store Connect → Users and Access → Integrations → **App Store Connect API** 키 생성(.p8, Key ID, Issuer ID).
4. GitHub 저장소 비밀값 등록 — 값이 대화나 로그에 남지 않도록 터미널에서 직접:
   `gh secret set MACOS_CERT_P12 < cert.p12.base64`, `gh secret set MACOS_CERT_PASSWORD`, `gh secret set APPLE_API_KEY < AuthKey.p8`,
   `gh secret set APPLE_API_KEY_ID`, `gh secret set APPLE_API_ISSUER_ID`
   (`base64 -i cert.p12 -o cert.p12.base64`로 변환)
5. 등록이 끝나면 release.yml에 codesign(하드닝 런타임) + `xcrun notarytool submit --wait` + staple 단계를 켭니다.

## Windows — SignPath Foundation (오픈소스 무료)
1. GitHub 계정에 2단계 인증 확인.
2. https://signpath.org/apply 에서 신청: 저장소 URL, 라이선스 AGPL-3.0, 빌드 = GitHub Actions(release.yml), 이전 릴리스(v0.2.0) 링크.
3. 승인되면 SignPath 조직·프로젝트 슬러그와 API 토큰을 받습니다 → `gh secret set SIGNPATH_API_TOKEN`.
4. release.yml에 `signpath/github-action-submit-signing-request` 단계를 추가하고, 루트의 CODE_SIGNING_POLICY.md 문구를 확정합니다.
   게시자 이름은 "SignPath Foundation"으로 표시됩니다.

참고: 서명 후에도 Windows SmartScreen 평판은 다운로드가 쌓이며 생깁니다(초기에는 경고가 남을 수 있음).
