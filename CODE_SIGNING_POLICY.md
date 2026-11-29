# Code signing policy

Release binaries of pdf-patch are built only by GitHub Actions from this public repository (`.github/workflows/release.yml`).
Nothing built outside that workflow is signed.

- **Windows**: free code signing provided by [SignPath.io](https://about.signpath.io/), certificate by [SignPath Foundation](https://signpath.org/)
  (pending approval).
- **macOS**: signed with an Apple Developer ID and notarized by Apple (pending enrollment).

Roles: maintainers approve each signing request; committers and reviewers are listed in the repository's contributors.
All maintainers use multi-factor authentication on GitHub and the signing services.

Privacy: pdf-patch processes documents locally and makes no network requests, except downloading OCR models when the user runs
`pdf-patch ocr-models --fetch` explicitly. See README.
