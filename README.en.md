<p align="center">
  <img src="assets/novel_formatter_banner.webp" alt="Novel Formatter" width="100%">
</p>

<h1 align="center">Novel Formatter</h1>

<p align="center">[简体中文](README.md) | English | [日本語](README.ja.md)</p>

<p align="center">
  <img alt="macOS" src="https://img.shields.io/badge/macOS-Apple%20Silicon%20%2F%20Intel-black?logo=apple">
  <img alt="Windows" src="https://img.shields.io/badge/Windows-x64-0078D4?logo=windows11&logoColor=white">
  <img alt="Linux" src="https://img.shields.io/badge/Linux-x86__64%20%2F%20ARM64-FCC624?logo=linux&logoColor=black">
  <img alt="PySide6" src="https://img.shields.io/badge/UI-PySide6-41CD52?logo=qt&logoColor=white">
  <img alt="Japanese OCR" src="https://img.shields.io/badge/OCR-Japanese-2f6feb">
  <img alt="EPUB" src="https://img.shields.io/badge/Output-EPUB-8A2BE2">
</p>

> Japanese vertical-text OCR · Multi-engine comparison and fusion · Image-text proofreading · Formatter · EPUB · AI review and repair packages · AI image-text processing

**Source version: 2.7.** The classic workspace layout is retained, with theme and language switches in the lower left.

## Key Features

- **Project workspace**: Keeps pages, OCR results, human decisions, formatting, and EPUB production in one project. Supports project recovery, backups, and file-integrity checks.
- **Image and PDF import**: Processes individual images, folders, and PDF pages; includes page classification and suggestions for separating text and image regions on mixed-content pages.
- **Japanese vertical-text OCR**: Handles vertical Japanese books, column-based layouts, and text spanning columns, with both per-column and full-page recognition.
- **Multi-engine OCR comparison and fusion**: Combines native system OCR, NDLOCR-Lite, Hayai OCR, 48px OCR, PaddleOCR, and other available engines while retaining their evidence and disagreements.
- **Image-text proofreading**: Links the original full page, physical columns, and sentences for manual decisions, candidate review, and text-size adjustment.
- **Ruby, headers, and page numbers**: Uses FindText CenterNet to help locate furigana and clean up headers, page numbers, column breaks, and fragments spanning pages.
- **PDF text-layer processing**: Uses the source PDF and physical-page mapping to organize vertical reading order, paragraphs, and page continuations, and helps identify abnormal glyphs.
- **Native glyph review (experimental)**: Uses same-series glyph collections and pixel-level matching as review aids. Glyph labels require human confirmation.
- **Publication review assistance**: Preserves original OCR evidence and suggests checks for model disagreements, numbers, and page boundaries. A model majority vote does not replace human review.
- **Formatter**: Post-processes OCR text, including paragraphs, punctuation, headings, and text continuing across pages.
- **EPUB production**: Organizes covers, illustrations, page breaks, metadata, and text structure; exports EPUB and supports TEI-related processing.
- **AI repair packages**: Imports and exports external AI review results for targeted repair and human verification based on original evidence.
- **AI image-text processing**: A separate multimodal workspace for extracting text and structure directly from images, optional translation, and EPUB creation.
- **Local-data-first design**: Model files, caches, logs, databases, and user outputs are not included in the source repository.

## OCR Engines

Supported or optional engines include:

- Apple Vision (macOS, Apple Silicon and Intel)
- Windows Snipping OCR (requires the relevant Windows OCR components)
- NDLOCR-Lite (local)
- Hayai OCR v2.7 Supernova (local ONNX INT8)
- 48px AR OCR (local)
- PaddleOCR (local)
- Paddle VL MLX (macOS on Apple Silicon)
- Gemini OCR (cloud API)
- PaddleOCR AI Studio (cloud API; synchronous and asynchronous jobs)
- ScreenAI 153.8 (experimental local OCR; macOS, Windows x64, and Linux x86_64)
- FindText CenterNet (Ruby-region assistance)

Apple Vision, Swift OCR Helper, and Apple Pencil handwriting recognition are available only on macOS. Windows Snipping OCR depends on the relevant Windows system components. Availability varies by platform, dependencies, and model configuration.

## Recommended Workflow

1. Import a PDF, images, or an image folder and create a project workspace.
2. Classify pages as cover, title page, table of contents, illustration, body text, afterword, and so on. Confirm mixed text-image regions when needed.
3. Select OCR engines and enable column segmentation according to the page layout.
4. Run per-column or full-page OCR. PDFs with a usable text layer can also use the text-layer workflow.
5. Review model disagreements, omissions, Ruby, page numbers, and page continuations in OCR comparison and image-text proofreading.
6. Apply the fused result, make human review decisions, and run Formatter.
7. Export an EPUB directly, or export an AI repair package for further review.

You can also process images, text structure, and optional translation in the separate AI image-text workspace, then create an EPUB.

## AI Repair Packages

AI repair packages provide OCR evidence, text, structure, and resources to a large language model for further review, instead of sending only plain text without page context. They support GPT, Gemini, GLM, DeepSeek, compatible services, and external AI workflows.

Use them for:

- Fixing OCR errors, omissions, and punctuation
- Checking consistency of names, places, and terminology
- Targeted review of numbers, dates, model disagreements, and page boundaries
- Exporting publication-review evidence and importing V5 review results (JSON / ZIP)
- Preserving the original OCR structure while checking stale, conflicting, or high-risk edits for human confirmation
- Reviewing EPUB structure and layout to help prepare a publication-ready result

Repair suggestions do not replace final human decisions.

## Installation and Startup

Python 3.10 or later is recommended.

### macOS

```bash
git clone https://github.com/Amster-Ilvil/Novel-formatter.git
cd Novel-formatter
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt
python gui_pyside6.py
```

You can also launch it directly:

```bash
./run_novel_formatter.command
```

### Windows

```powershell
git clone https://github.com/Amster-Ilvil/Novel-formatter.git
cd Novel-formatter
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
python -m pip install -r requirements.txt
python gui_pyside6.py
```

### Linux

```bash
git clone https://github.com/Amster-Ilvil/Novel-formatter.git
cd Novel-formatter
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt
python gui_pyside6.py
```

Linux builds support x86_64 and ARM64, with AppImage, DEB, and portable package formats.

Download installers from [Releases](https://github.com/Amster-Ilvil/Novel-formatter/releases). Available files may vary by release.

## Platform Support

| Feature | macOS | Windows | Linux |
|---|---:|---:|---:|
| Main interface | ✓ | ✓ | ✓ |
| PDF / image OCR | ✓ | ✓ | ✓ |
| Multi-engine OCR | ✓ | ✓ | ✓ |
| Formatter / EPUB | ✓ | ✓ | ✓ |
| AI repair / image-text processing | ✓ | ✓ | ✓ |
| Apple Vision | ✓ | — | — |
| Windows Snipping OCR | — | Requires system components | — |
| Paddle VL MLX | Apple Silicon | — | — |
| ScreenAI (experimental) | ✓ | x64 | x86_64 |
| Swift OCR Helper | ✓ | — | — |
| Apple Pencil handwriting recognition | ✓ | — | — |

## Models and Local Data

OCR model weights, caches, virtual environments, logs, databases, and user outputs are not included in the source repository.

When first using some OCR engines, the application prepares required dependencies or model files locally. The first-time download of ScreenAI resources requires confirmation.

- **Local processing**: Local OCR, proofreading, formatting, and EPUB creation process book data on your device.
- **Cloud services**: When you use cloud OCR or AI features, the selected images, text, prompts, and other necessary content are sent to the configured provider and are subject to that provider's privacy policy and terms. AI repair packages can be generated locally; you choose whether to share them.
- **Credential storage**: macOS uses Keychain, Windows uses DPAPI, and Linux stores credentials for the current session. Re-save settings from older versions to migrate credentials.
- **Privacy**: Logs and project data are stored locally. Review logs, projects, and repair packages for private information before sharing them. Prefer HTTPS service endpoints.

## References and Acknowledgements

The interface, OCR adapters, document processing, and handwriting-recognition features reference or use the following public projects and official documentation:

- [Qt for Python / PySide6](https://doc.qt.io/qtforpython/): Desktop GUI framework.
- [Apple Vision](https://developer.apple.com/documentation/vision): Native macOS OCR and vision capabilities.
- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR): General-purpose OCR engine and cross-platform reference.
- [NDLOCR-Lite](https://github.com/ndl-lab/ndlocr-lite): Japanese book OCR and layout-recognition reference.
- [Open Model Zoo](https://github.com/openvinotoolkit/open_model_zoo): Optional handwriting-recognition models and inference reference.
- [PyMuPDF](https://pymupdf.readthedocs.io/): PDF pages, images, and text-layer processing.
- [python-docx](https://python-docx.readthedocs.io/): DOCX reading and generation.
- [Pillow](https://python-pillow.org/): Image reading, cropping, and preprocessing.
- [jlect-jhr](https://github.com/ZacharyRead/jlect-jhr): Japanese handwriting-recognition resources. See `third_party/jlect_jhr/LICENSE.txt` for its license.

Third-party projects, models, and resources remain subject to their respective licenses. This repository does not redistribute OCR model weights.

## Star History

<p align="center">
  <a href="https://www.star-history.com/?type=date&repos=Amster-Ilvil%2FNovel-formatter">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=Amster-Ilvil/Novel-formatter&type=Date&theme=dark">
      <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=Amster-Ilvil/Novel-formatter&type=Date">
      <img alt="Novel Formatter Star History Chart" src="https://api.star-history.com/svg?repos=Amster-Ilvil/Novel-formatter&type=Date" width="800">
    </picture>
  </a>
</p>

## Purpose and License

The original code and documentation in this project are released under the [MIT License](LICENSE) and may be used for personal, educational, research, or commercial purposes in accordance with the license.

Third-party OCR engines, models, dependencies, and platform capabilities remain subject to their respective licenses and terms of use. See [ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md) for full acknowledgements.
