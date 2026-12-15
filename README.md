<p align="center">
  <img src="assets/novel_formatter_banner.webp" alt="Novel Formatter" width="100%">
</p>

<h1 align="center">Novel Formatter</h1>

<p align="center">简体中文 | <a href="README.en.md">English</a> | <a href="README.ja.md">日本語</a></p>

<p align="center">
  <img alt="macOS" src="https://img.shields.io/badge/macOS-Apple%20Silicon%20%2F%20Intel-black?logo=apple">
  <img alt="Windows" src="https://img.shields.io/badge/Windows-x64-0078D4?logo=windows11&logoColor=white">
  <img alt="Linux" src="https://img.shields.io/badge/Linux-x86__64%20%2F%20ARM64-FCC624?logo=linux&logoColor=black">
  <img alt="PySide6" src="https://img.shields.io/badge/UI-PySide6-41CD52?logo=qt&logoColor=white">
  <img alt="Japanese OCR" src="https://img.shields.io/badge/OCR-Japanese-2f6feb">
  <img alt="EPUB" src="https://img.shields.io/badge/Output-EPUB-8A2BE2">
</p>

> 日文竖排 OCR · 多模型对比与融合 · 图文对照 · Formatter · EPUB · AI 裁决与修复包 · AI 图文处理



**当前源码：2.7。** 保留旧版工作区布局；左下可切换浅色／深色及中日英。

## 主要特性

- **项目工作区**：统一保存页面、OCR、人工裁决、Formatter 和 EPUB 制作状态，支持项目恢复、备份及文件完整性校验。
- **图片 / PDF 导入**：支持图片、文件夹和 PDF 页面处理，提供页面分类及图文混排区域划分建议。
- **日文竖排 OCR**：针对日文书籍纵排、分列和跨列内容处理，支持逐列与全页识别。
- **多模型 OCR 对比与融合**：组合原生系统 OCR、NDLOCR-Lite、Hayai OCR、48px OCR、PaddleOCR 等模型，保留各模型识别证据及分歧。
- **图文对照校对**：原始全页、物理列与句子联动，支持人工裁决、候选结果复核和字体大小调整。
- **Ruby / 页眉页码处理**：使用 FindText CenterNet 辅助定位假名注音，并处理页眉、页码、跨列和跨页残片。
- **PDF 文字层处理**：结合原始 PDF 与物理页映射，整理竖排阅读顺序、段落及跨页接续，并辅助检查异常字形。
- **原生字形复核（实验）**：利用同系列字形库和原始像素匹配辅助复核，字形标签由人工确认。
- **出版级裁决辅助**：保留 OCR 原始证据，针对模型分歧、数字和跨页边界提供复核建议，不以模型多数票代替人工确认。
- **Formatter 文本整理**：对 OCR 文本进行段落、标点、标题和跨页接续等后处理。
- **EPUB 制作**：支持封面、插图、分页、元数据与正文结构整理，直接导出 EPUB，并支持 TEI 相关处理。
- **AI 修复包**：支持外部 AI 裁决结果导入与导出，以原始证据为基础进行定向修复与人工复核。
- **AI 图文处理**：独立的多模态图文处理工作区，支持直接从图像提取文字与结构、可选翻译及 EPUB 制作。
- **本地数据优先**：模型、缓存、日志、数据库和用户输出不作为项目源码提交。

## OCR 引擎

支持或可选：

- Apple Vision（macOS，Apple Silicon / Intel）
- Windows Snipping OCR（需支持相应系统 OCR 组件）
- NDLOCR-Lite（本地）
- Hayai OCR v2.7 Supernova（本地 ONNX INT8）
- 48px AR OCR（本地）
- PaddleOCR（本地）
- Paddle VL MLX（macOS Apple Silicon）
- Gemini OCR（云端 API）
- PaddleOCR AI Studio（云端 API，支持同步与异步任务）
- ScreenAI 153.8（实验性本地 OCR；macOS、Windows x64、Linux x86_64）
- FindText CenterNet（Ruby 区域辅助）

Apple Vision、Swift OCR Helper、Apple Pencil 手写识别仅在 macOS 可用；Windows Snipping OCR 依赖相应 Windows 系统组件。各引擎的可用性取决于平台、依赖及模型配置。

## 推荐流程

1. 导入 PDF、图片或图片文件夹，建立项目工作区。
2. 标记封面、扉页、目录、插图、正文、后记等页面类型，必要时确认图文混排区域。
3. 在 OCR 页面选择模型，并根据版面开启分列。
4. 运行逐列或全页 OCR；有可用文字层的 PDF 也可使用文字层处理流程。
5. 在 OCR 对比和图文对照中处理模型分歧、漏字、Ruby、页码和跨页连接。
6. 应用融合结果，完成人工裁决及 Formatter 整理。
7. 直接导出 EPUB，或导出 AI 修复包继续复核。

也可通过独立的 AI 图文处理工作区直接处理图像、文字结构及可选翻译，再制作 EPUB。

## AI 修复包

AI 修复包用于把 OCR 证据、文本、结构和资源交给大模型继续复核，而不是只提供一份脱离版面的纯文本。支持 GPT、Gemini、GLM、DeepSeek 等兼容服务及外部 AI 工作流。

可以用于：

- OCR 错字、漏字和标点修复
- 人名、地名、术语一致性检查
- 针对数字、日期、模型分歧及跨页边界进行定向复核
- 导出出版级复核证据，导入 V5 裁决结果（JSON / ZIP）
- 保留原始 OCR 结构，对过期、冲突或高风险修改进行检查及人工确认
- EPUB 结构与排版检查，辅助制作接近出版成品的最终 EPUB

修复建议不会代替人工最终裁决。

导出出版级裁决包后，从 `START_HERE.txt` 开始：逐组查看原图处理分歧，不以多数票确认。看不清则留待复核，封存盲裁结果后再对照电子版。

## 安装与启动

推荐使用 Python 3.10 或更高版本。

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

也可以直接运行：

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

Linux 构建支持 x86_64 / ARM64，包含 AppImage、DEB 和便携包格式。

安装包可从 [Releases](https://github.com/Amster-Ilvil/Novel-formatter/releases) 下载，以实际发布文件为准。

## 平台说明

| 功能 | macOS | Windows | Linux |
|---|---:|---:|---:|
| 主界面 | ✓ | ✓ | ✓ |
| PDF / 图片 OCR | ✓ | ✓ | ✓ |
| 多模型 OCR | ✓ | ✓ | ✓ |
| Formatter / EPUB | ✓ | ✓ | ✓ |
| AI 修复包 / AI 图文处理 | ✓ | ✓ | ✓ |
| Apple Vision | ✓ | — | — |
| Windows Snipping OCR | — | 需系统组件 | — |
| Paddle VL MLX | Apple Silicon | — | — |
| ScreenAI（实验） | ✓ | x64 | x86_64 |
| Swift OCR Helper | ✓ | — | — |
| Apple Pencil 手写识别 | ✓ | — | — |

## 模型与本地数据

OCR 模型权重、缓存、虚拟环境、日志、数据库和用户输出不作为项目源码提交。

首次使用部分 OCR 引擎时，程序会在本机准备所需依赖或模型文件；ScreenAI 的首次资源下载需确认。

- **本地识别**：本地 OCR、校对、排版及 EPUB 制作在本机处理书籍数据。
- **云端服务**：使用云端 OCR 或 AI 功能时，所选图像、文本及提示词等必要内容会发送至配置的服务提供方，适用其隐私政策与使用条款。AI 修复包也可在本地生成后自行选择是否分享。
- **密钥保存**：macOS 使用 Keychain，Windows 使用 DPAPI，Linux 采用会话级保存。旧版配置建议重新保存以迁移密钥。
- **隐私保护**：日志与项目数据保存在本地；分享日志、项目或裁决包前请检查其中是否包含私人信息，并优先使用 HTTPS 服务地址。

## 参考项目与引用

本项目的界面、OCR 适配、文档处理和手写识别能力参考或使用了以下公开项目与官方文档：

- [Qt for Python / PySide6](https://doc.qt.io/qtforpython/)：桌面 GUI 框架。
- [Apple Vision](https://developer.apple.com/documentation/vision)：macOS 原生 OCR 与视觉识别能力。
- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)：通用 OCR 引擎与跨平台识别参考。
- [NDLOCR-Lite](https://github.com/ndl-lab/ndlocr-lite)：日文书籍 OCR 与版面识别参考。
- [Open Model Zoo](https://github.com/openvinotoolkit/open_model_zoo)：可选手写识别模型与推理参考。
- [PyMuPDF](https://pymupdf.readthedocs.io/)：PDF 页面、图像与文字层处理。
- [python-docx](https://python-docx.readthedocs.io/)：DOCX 读取与生成。
- [Pillow](https://python-pillow.org/)：图像读取、裁切与预处理。
- [jlect-jhr](https://github.com/ZacharyRead/jlect-jhr)：日文手写识别辅助资源；许可证见 `third_party/jlect_jhr/LICENSE.txt`。

第三方项目、模型和资源仍适用其各自许可证；本仓库不重新发布 OCR 模型权重。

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

## 用途与许可

本项目原创代码与文档以 [MIT License](LICENSE) 开源，可在遵守许可证的前提下用于个人、学习、研究或商业用途。

第三方 OCR、模型、依赖和平台能力仍适用其各自许可证与使用条款；完整致谢见 [ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md)。
