<p align="center">
  <img src="assets/novel_formatter_banner.webp" alt="Novel Formatter" width="100%">
</p>

<h1 align="center">Novel Formatter</h1>

<p align="center">[简体中文](README.md) | [English](README.en.md) | 日本語</p>

<p align="center">
  <img alt="macOS" src="https://img.shields.io/badge/macOS-Apple%20Silicon%20%2F%20Intel-black?logo=apple">
  <img alt="Windows" src="https://img.shields.io/badge/Windows-x64-0078D4?logo=windows11&logoColor=white">
  <img alt="Linux" src="https://img.shields.io/badge/Linux-x86__64%20%2F%20ARM64-FCC624?logo=linux&logoColor=black">
  <img alt="PySide6" src="https://img.shields.io/badge/UI-PySide6-41CD52?logo=qt&logoColor=white">
  <img alt="Japanese OCR" src="https://img.shields.io/badge/OCR-Japanese-2f6feb">
  <img alt="EPUB" src="https://img.shields.io/badge/Output-EPUB-8A2BE2">
</p>

> 日本語縦書きOCR · 複数エンジンの比較と統合 · 画像とテキストの校正 · Formatter · EPUB · AI校閲・修復パッケージ · AI画像テキスト処理

**ソースバージョン：2.7。** 従来の作業画面を維持し、左下でテーマと言語を切り替えられます。

## 主な機能

- **プロジェクトワークスペース**：ページ、OCR結果、手動判定、文章整形、EPUB制作を一つのプロジェクトで管理します。プロジェクトの復元、バックアップ、ファイル整合性チェックに対応します。
- **画像・PDFの読み込み**：画像ファイル、フォルダー、PDFページを処理できます。ページ分類や、画像とテキストが混在するページの領域分割案も利用できます。
- **日本語縦書きOCR**：縦書き書籍の列レイアウトや、列をまたぐ文章を処理し、列単位とページ全体の認識に対応します。
- **複数OCRエンジンの比較と統合**：OS標準OCR、NDLOCR-Lite、Hayai OCR、48px OCR、PaddleOCRなどを組み合わせ、各エンジンの認識根拠と相違点を確認できます。
- **画像とテキストの照合校正**：元ページ全体、物理的な列、文を連動させ、手動判定、候補の確認、文字サイズ調整を行えます。
- **ルビ・柱・ノンブル処理**：FindText CenterNetを補助に使用してルビを検出し、柱、ノンブル、列の切れ目、ページをまたぐ断片を整理します。
- **PDFテキストレイヤー処理**：元PDFと物理ページの対応を利用して、縦書きの読み順、段落、ページ間の続き方を整え、文字化けなどの異常字形の確認を補助します。
- **字形照合（実験的機能）**：同じシリーズの字形データとピクセル単位の照合を校正に利用します。字形ラベルは人が確認します。
- **出版向け校閲支援**：OCRの元データを保持し、モデル間の不一致、数字、ページ境界の確認箇所を提示します。多数決だけで人の確認を置き換えることはありません。
- **Formatterによる文章整形**：段落、句読点、見出し、ページをまたぐ文章など、OCRテキストを後処理します。
- **EPUB制作**：表紙、挿絵、改ページ、メタデータ、本文構造を整理し、EPUBを出力します。TEI関連の処理にも対応します。
- **AI修復パッケージ**：外部AIの校閲結果を入出力し、元の根拠をもとに対象箇所の修正と人による確認を行えます。
- **AI画像テキスト処理**：画像からテキストと構造を直接抽出し、必要に応じて翻訳してEPUBを作成できる独立したマルチモーダルワークスペースです。
- **ローカルデータを優先**：モデル、キャッシュ、ログ、データベース、ユーザーの出力ファイルはソースリポジトリに含めません。

## OCRエンジン

利用可能または選択可能なエンジン：

- Apple Vision（macOS、Apple Silicon / Intel）
- Windows Snipping OCR（対応するWindows OCRコンポーネントが必要）
- NDLOCR-Lite（ローカル）
- Hayai OCR v2.7 Supernova（ローカル、ONNX INT8）
- 48px AR OCR（ローカル）
- PaddleOCR（ローカル）
- Paddle VL MLX（macOS、Apple Silicon）
- Gemini OCR（クラウドAPI）
- PaddleOCR AI Studio（クラウドAPI、同期・非同期ジョブ）
- ScreenAI 153.8（実験的なローカルOCR、macOS、Windows x64、Linux x86_64）
- FindText CenterNet（ルビ領域の補助）

Apple Vision、Swift OCR Helper、Apple Pencilの手書き認識はmacOSのみで利用できます。Windows Snipping OCRはWindowsの該当システムコンポーネントに依存します。各エンジンの利用可否は、OS、依存関係、モデル設定によって異なります。

## 推奨ワークフロー

1. PDF、画像、または画像フォルダーを読み込み、プロジェクトを作成します。
2. 表紙、扉、目次、挿絵、本文、あとがきなどにページを分類します。必要に応じて、画像とテキストが混在する領域を確認します。
3. OCRエンジンを選び、ページレイアウトに応じて列分割を設定します。
4. 列単位またはページ全体のOCRを実行します。利用可能なテキストレイヤーを含むPDFでは、テキストレイヤー処理も利用できます。
5. OCR比較と画像・テキスト照合で、モデル間の不一致、認識漏れ、ルビ、ノンブル、ページ間のつながりを確認します。
6. 統合結果を適用し、人による判定とFormatterによる整形を行います。
7. EPUBを直接出力するか、AI修復パッケージを出力して追加校閲します。

独立したAI画像テキスト処理ワークスペースでは、画像、テキスト構造、必要に応じた翻訳を処理してEPUBを作成できます。

## AI修復パッケージ

AI修復パッケージは、ページの文脈を切り離したプレーンテキストだけではなく、OCRの根拠、テキスト、構造、関連リソースを大規模言語モデルに渡して追加確認するための機能です。GPT、Gemini、GLM、DeepSeekなどの互換サービスや外部AIワークフローに対応します。

用途：

- OCRの誤認識、脱落、句読点の修正
- 人名、地名、用語の表記統一
- 数字、日付、モデル間の不一致、ページ境界の重点確認
- 出版向け校閲用の根拠を出力し、V5の判定結果（JSON / ZIP）を取り込む
- 元のOCR構造を保ち、古い結果、競合、高リスクの修正を確認して人が承認
- EPUBの構造とレイアウトを確認し、出版用データの仕上げを支援

修正案は最終的な人の判断に代わるものではありません。

## インストールと起動

Python 3.10以降を推奨します。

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

次のコマンドから直接起動することもできます。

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

Linux版はx86_64とARM64に対応し、AppImage、DEB、ポータブル形式を提供します。

インストーラーは[Releases](https://github.com/Amster-Ilvil/Novel-formatter/releases)からダウンロードできます。利用できるファイルはリリースごとに異なる場合があります。

## プラットフォーム対応

| 機能 | macOS | Windows | Linux |
|---|---:|---:|---:|
| メイン画面 | ✓ | ✓ | ✓ |
| PDF / 画像OCR | ✓ | ✓ | ✓ |
| 複数エンジンOCR | ✓ | ✓ | ✓ |
| Formatter / EPUB | ✓ | ✓ | ✓ |
| AI修復 / 画像テキスト処理 | ✓ | ✓ | ✓ |
| Apple Vision | ✓ | — | — |
| Windows Snipping OCR | — | システムコンポーネントが必要 | — |
| Paddle VL MLX | Apple Silicon | — | — |
| ScreenAI（実験的機能） | ✓ | x64 | x86_64 |
| Swift OCR Helper | ✓ | — | — |
| Apple Pencil手書き認識 | ✓ | — | — |

## モデルとローカルデータ

OCRモデルの重み、キャッシュ、仮想環境、ログ、データベース、ユーザーの出力ファイルはソースリポジトリに含めません。

一部のOCRエンジンでは、初回使用時に必要な依存関係やモデルファイルをローカルに準備します。ScreenAIのリソースを初めてダウンロードする際は確認が必要です。

- **ローカル処理**：ローカルOCR、校正、文章整形、EPUB作成では、書籍データを端末内で処理します。
- **クラウドサービス**：クラウドOCRやAI機能を使用すると、選択した画像、テキスト、プロンプトなど必要なデータが設定済みのサービス提供元に送信されます。各提供元のプライバシーポリシーと利用規約が適用されます。AI修復パッケージはローカルで作成でき、共有するかどうかは利用者が選べます。
- **認証情報の保存**：macOSはKeychain、WindowsはDPAPIを使用し、Linuxでは現在のセッション中のみ認証情報を保持します。旧バージョンの設定は、再保存して認証情報を移行してください。
- **プライバシー**：ログとプロジェクトデータはローカルに保存されます。共有前にログ、プロジェクト、修復パッケージに個人情報が含まれていないか確認し、HTTPSのサービスURLを優先してください。

## 参考プロジェクトと謝辞

本プロジェクトのUI、OCRアダプター、文書処理、手書き認識機能は、以下の公開プロジェクトや公式ドキュメントを参考または利用しています。

- [Qt for Python / PySide6](https://doc.qt.io/qtforpython/)：デスクトップGUIフレームワーク。
- [Apple Vision](https://developer.apple.com/documentation/vision)：macOS標準のOCR・画像認識機能。
- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)：汎用OCRエンジンとクロスプラットフォーム対応の参考。
- [NDLOCR-Lite](https://github.com/ndl-lab/ndlocr-lite)：日本語書籍のOCRとレイアウト認識の参考。
- [Open Model Zoo](https://github.com/openvinotoolkit/open_model_zoo)：任意で利用できる手書き認識モデルと推論の参考。
- [PyMuPDF](https://pymupdf.readthedocs.io/)：PDFページ、画像、テキストレイヤーの処理。
- [python-docx](https://python-docx.readthedocs.io/)：DOCXの読み込みと生成。
- [Pillow](https://python-pillow.org/)：画像の読み込み、切り抜き、前処理。
- [jlect-jhr](https://github.com/ZacharyRead/jlect-jhr)：日本語手書き認識の補助リソース。ライセンスは`third_party/jlect_jhr/LICENSE.txt`を参照してください。

サードパーティのプロジェクト、モデル、リソースには、それぞれのライセンスが適用されます。このリポジトリではOCRモデルの重みを再配布しません。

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

## 用途とライセンス

本プロジェクトのオリジナルコードとドキュメントは[MIT License](LICENSE)で公開されており、ライセンスに従って個人、学習、研究、商用目的で利用できます。

サードパーティのOCR、モデル、依存関係、プラットフォーム機能には、それぞれのライセンスと利用規約が適用されます。詳細は[ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md)を参照してください。
