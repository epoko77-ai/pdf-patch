# Fonts for Korean forms

The writer uses the form's installed face when it can match the name. The default primary faces are Nanum Myeongjo (serif) and Nanum Gothic (sans). For each missing glyph the writer tries same-class Nanum, same-class Noto KR, the other Noto KR, then the Latin and symbol supplements. Set `PDF_PATCH_FONT_DIRS` to this directory for a reproducible bundle-only chain.

## Shipped files

All six faces use SIL Open Font License 1.1. The Nanum files are unmodified. The four `Form*` files are renamed static regular subsets, losslessly XZ-compressed for distribution. Their combined size is **3,601,820 bytes** (3.43 MiB). PDF output embeds a further subset of each face used on a page.

| File | Original face | Bytes | SHA-256 of shipped bytes | Licence |
|---|---|---:|---|---|
| NanumMyeongjo-Regular.ttf | Nanum Myeongjo | 3,058,408 | `7ed9e8653a8ed04285d51dc343ffea6eb3d9c73afc27383ea8929ee4ffd03205` | [Nanum Myeongjo](OFL-NanumMyeongjo.txt) |
| NanumGothic-Regular.ttf | Nanum Gothic | 2,054,744 | `76f45ef4a6bcff344c837c95a7dcc26e017e38b5846d5ae0cdcb5b86be2e2d31` | [Nanum Gothic](OFL-NanumGothic.txt) |
| FormSerifKR.ttf.xz | Noto Serif KR | 2,165,992 | `751d59dced239eacc61422834e4c85462c87a4de73839afd29c1e3e5025723b7` | [Noto KR](OFL-NotoKR.txt) |
| FormSansKR.ttf.xz | Noto Sans KR | 1,412,324 | `c9e4031278964be0f6e7022548bc237ad0fc651a96a7eada7d06bb53c52bc6a0` | [Noto KR](OFL-NotoKR.txt) |
| FormLatin.ttf.xz | EB Garamond | 22,524 | `4d02740d17b23998667e0c16c7a8566151a413251b221f1e8f1780d5081326db` | [EB Garamond](OFL-EBGaramond.txt) |
| FormSymbols.ttf.xz | Spectral | 980 | `9a0664ca58aaa3ff536e620e83cd65642deb41a43d58443375500e3878f8ad3b` | [Spectral](OFL-Spectral.txt) |

The fallback chain covers 16,759 requested code points. These include 11,172 modern Hangul syllables, all 4,888 KS X 1001 Hanja (EUC-KR rows CA–FD), printable ASCII and Latin-1, Latin Extended-A/B, precomposed Vietnamese, and the public-form symbols listed in the builder. Existing Nanum faces also supply characters outside this set. `fonts.coverage(text, font_class)` returns the unsupported characters for the default chain. For a named form face, `fonts.resolve(name, font_class).paths` gives the ordered files. Fill checks the selected chain before creating the output.

Noto encodes some Korean compatibility ideographs at their canonical Unicode scalar. The build adds the corresponding compatibility cmap entries. The Sans source lacks 隙 (U+9699), which the Serif subset supplies. EB Garamond supplies 284 remaining Latin and mathematical characters, including ∼. Spectral supplies ☐ and ☑.

## Rebuilding

The source files are immutable blobs from the Google Fonts repository. The builder requests the raw blob and checks its SHA-256 before subsetting. Versions in this table are from each font's name table.

| Local source filename | Version | Source SHA-256 | Pinned upstream blob |
|---|---|---|---|
| NotoSerifKR[wght].ttf | 2.003-H1 | `11f8d5de6f1b79195efba3828aaa2ec95c1178f5ae976fb23c8d53250a9938f3` | [google/fonts](https://api.github.com/repos/google/fonts/git/blobs/cc85b383766708c9291f72baeeab05760774f492) |
| NotoSansKR[wght].ttf | 2.004-H2 | `194018e6b2b293a7964f037b25c0249ce1418bc9ab3c971060a03aa57861e252` | [google/fonts](https://api.github.com/repos/google/fonts/git/blobs/b386890ba945e1f39448a6b59f20c5d194f58808) |
| EBGaramond[wght].ttf | 1.003 | `ef9512f92f6d579e5dc75af59a5a4b1b8b47d2eda89e00b954d44520e5369027` | [google/fonts](https://api.github.com/repos/google/fonts/git/blobs/52d34b86ec20977f222ce37e8158e6b3002c0a31) |
| Spectral-Regular.ttf | 2.005 | `c89021dc20720c8d0dcf40b0b2f6e00c13665fa8041717f581396f51b8c78f5d` | [google/fonts](https://api.github.com/repos/google/fonts/git/blobs/25a6c47f8050e4ea3c9713a02a4843a8d6c503d5) |

From the repository root, choose the invocation that matches the source location. The shipped bytes were built with fontTools 4.69.1.

```sh
.venv/bin/python -I tools/make_font_subset.py --source-dir /path/to/upstream-files
.venv/bin/python -I tools/make_font_subset.py --download
```

Both the wheel and the PyInstaller one-folder spec include this directory. The application reads the subsets locally and unpacks them in memory on first use.

## Recognising the source face

`font_catalog.json.xz` holds glyph-shape fingerprints, not fonts. It covers 101 weights of 39 free Korean families: every Korean family on Google Fonts and Pretendard. All are SIL Open Font License 1.1. When an edit needs a character the PDF does not carry, `font_catalog.identify` compares printed glyphs with installed faces and this catalog. A close installed face is used as is. Otherwise the desktop app fetches the matching catalog file once into the user's cache (`~/Library/Caches/pdf-patch/fonts`, `%LOCALAPPDATA%\pdf-patch\fonts` or `~/.cache/pdf-patch/fonts`). It checks the pinned Git blob and SHA-256 before use. Variable files are cut to the matched weight.

Commercial faces (Hancom's 휴먼명조, HY신명조 and 함초롬, Windows and Apple system faces) cannot be fetched. They are used when installed, including Hancom Office's own font folders. Otherwise the edit names the face and offers the closest free face or a font file the person uploads.

`tools/font_catalog_sources.json` pins each source by repository, commit and blob. `tools/make_font_catalog.py` rebuilds the catalog from it.
