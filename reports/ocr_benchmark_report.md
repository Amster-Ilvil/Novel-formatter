# OCR Geometry and Batch Validation

## Result

The optimized detector eliminates synthetic tilted-layout false positives without reducing recall. Overall results changed from 9.74% to 0% false positives and from 0.782 to 0.821 mean matched IoU; recall and right-to-left order stayed at 100%, with no failed pages. Mean geometry/load time was 7.48 s before and 6.87 s after per 100-page run (trial ranges 7.14–7.94 s and 6.46–7.59 s), which overlap; no speedup is claimed. This measures only geometry and image loading, not OCR model inference or end-to-end batch throughput.

| Metric (mean of 3 runs) | `main` `777e19d` | Branch `9f66764` |
| --- | ---: | ---: |
| Pages per run | 100 | 100 |
| Column recall | 100.00% | 100.00% |
| False-positive rate | 9.74% | 0.00% |
| Matched column IoU | 0.782 | 0.821 |
| Right-to-left order | 100.00% | 100.00% |
| Failed pages | 0 / 100 | 0 / 100 |
| Geometry + image-load time | 7.48 s | 6.87 s |
| Peak RSS | 158.51 MB | 158.91 MB |

False-positive rate is `(predicted columns − matched columns) / predicted columns`. A prediction matches a ground-truth column at IoU ≥ 0.25. All runs used the same deterministic 100-page generated suite, with 10 pages each for single, multi, sparse, partial, tilted, noise, thin-stroke, edge, crowded, and resolution scenarios. The suite is seeded from the repository's OCR self-test asset; no user pages, model weights, or credentials are included.

| Scenario | Recall, before → after | False positives, before → after | Mean IoU, before → after |
| --- | ---: | ---: | ---: |
| Single | 100% → 100% | 0% → 0% | 0.824 → 0.824 |
| Multi | 100% → 100% | 0% → 0% | 0.896 → 0.896 |
| Sparse | 100% → 100% | 0% → 0% | 0.707 → 0.707 |
| Partial | 100% → 100% | 0% → 0% | 0.783 → 0.783 |
| Tilted | 100% → 100% | 50% → 0% | 0.474 → 0.839 |
| Noise | 100% → 100% | 0% → 0% | 0.796 → 0.796 |
| Thin strokes | 100% → 100% | 0% → 0% | 0.744 → 0.744 |
| Edge text | 100% → 100% | 0% → 0% | 0.922 → 0.922 |
| Crowded | 100% → 100% | 0% → 0% | 0.897 → 0.897 |
| Resolution | 100% → 100% | 0% → 0% | 0.817 → 0.817 |

![Synthetic OCR geometry comparison](ocr_benchmark_comparison.svg)

## Cache and batch-path measurements

The cache benchmark processes 454 synthetic crop keys per trial, three trials per revision. `main` measured 15.39 ms mean writes, 7.55 ms cold lookups, 6.47 ms warm lookups, and 66.96 MB peak RSS. Branch `9f66764` measured 14.58 ms, 7.70 ms, 6.47 ms, and 67.32 MB respectively; all 454 entries were found. These synthetic cache measurements do not establish a throughput improvement.

The geometry benchmark measures image loading and column detection only. Neither cache nor geometry benchmark invokes an OCR model. Paddle batch failure recovery, bounded crop submission/cancellation, cache invalidation, and cancellation state are covered by unit tests, but no real model batch throughput or full-volume OCR memory benchmark was possible without the model runtimes and weights.

## Workflow checks and limits

- `python -m unittest discover -s tests -p 'test_*.py'`: 28 tests pass, including mild and 15° tilt, left-tilted column IoU ≥0.50, opening-span retention, upright wide-header filtering, mixed per-column tilt, staggered/upright paired-column preservation, batch-failure isolation, bounded crop cancellation, PDF cache fingerprinting, checkpoint resume state, Apple Vision box retention, TXT Unicode export, and EPUB ZIP/content checks.
- TXT export preserved Japanese text exactly; EPUB generation produced a valid ZIP with XHTML content. EPUBCheck was unavailable, so this is not standards-validator acceptance.
- Checkpoint persistence/resume and runtime cancellation were tested at the state/API level. PySide6 is absent, so GUI controls were not operated; no interactive GUI acceptance is claimed.
- `fitz`, `python-docx`, and `epubcheck` are absent. PDF rasterization and DOCX export were not tested here.
- This environment is Linux x86_64. No native Windows or macOS tests were run; Linux results do not stand in for either platform.

## Design references and licensing

The work used public design references only; no upstream code or model weights were copied.

| Project | License observed | Reference |
| --- | --- | --- |
| manga-image-translator | GPL-3.0-only | <https://github.com/zyddnys/manga-image-translator/blob/main/LICENSE> |
| PaddleOCR | Apache-2.0 | <https://github.com/PaddlePaddle/PaddleOCR/blob/main/LICENSE> |
| Surya | Apache-2.0 | <https://github.com/VikParuchuri/surya/blob/master/LICENSE> |
| docTR | Apache-2.0 | <https://github.com/mindee/doctr/blob/main/LICENSE> |
| Tesseract | Apache-2.0 | <https://github.com/tesseract-ocr/tesseract/blob/main/LICENSE> |
| OCRmyPDF | MPL-2.0 | <https://github.com/ocrmypdf/OCRmyPDF/blob/main/LICENSE> |
| RapidOCR | Apache-2.0 | <https://github.com/RapidAI/RapidOCR/blob/main/LICENSE> |

Separate, unconfirmed distribution question: `adapters/manga_48px_runtime.py` obtains GPL-3.0-only Manga Image Translator source at runtime and generates a local cache module. This task did not alter that path; its packaging/licensing implications warrant maintainer review, but this report does not conclude that it is non-compliant.

## Reproduction

```bash
python scripts/benchmark_ocr_columns.py --pages 100 --repeats 3 --output reports/ocr_benchmark_after.json
python scripts/benchmark_ocr_cache.py --pages 100 --repeats 3 --output reports/ocr_cache_after.json
python scripts/render_ocr_benchmark_comparison.py
python -m unittest discover -s tests -p 'test_*.py'
```
