# Bundled Korean Fonts (`src/pdf_patch/assets/fonts/`)

`pdf_patch.fonts.font_dirs()` searches this directory **first** before system font directories, so any `.ttf`, `.ttc`, or `.otf` font placed here is picked up automatically (and packaged into wheels/sdists by Hatchling via `pyproject.toml`).

## TODO: Bundle official SIL OFL 1.1 Korean fonts

Currently no font binaries are committed here.

**Why local macOS `NanumMyeongjo.ttc` / `NanumGothic.ttc` were not copied:**
The copies in `~/Library/Fonts` (`version 13.0d1e3; 2017-06-14`) are Apple's macOS Supplemental font collections. Their OpenType `name` tables contain only `nameID 13 = "NHN Corporation"` and `nameID 14 = "http://www.nhncorp.com"` with no SIL Open Font License (OFL) notice or accompanying `OFL.txt` on disk. To avoid redistributing font binaries without verified license provenance and verbatim license text, bundling was skipped.

**How to complete bundling (when network access is available):**
1. Download the official SIL OFL 1.1 releases (Regular weight TTFs keep the wheel compact) along with their verbatim `OFL.txt` license files from either:
   - Naver Nanum Fonts (`https://hangeul.naver.com/font`), or
   - Google Fonts (`https://github.com/google/fonts/tree/main/ofl/nanummyeongjo` and `https://github.com/google/fonts/tree/main/ofl/nanumgothic`).
2. Place the files here:
   - `NanumMyeongjo-Regular.ttf` (or `NanumMyeongjo.ttf`)
   - `NanumGothic-Regular.ttf` (or `NanumGothic.ttf`)
   - `OFL.txt` (verbatim license text from the upstream distribution, including copyright notices and reserved font names, if any)
3. Verify `fonts.resolve("", "serif")` and `fonts.resolve("", "sans")` resolve to the bundled files via `importlib.resources.files("pdf_patch").joinpath("assets", "fonts")`.
