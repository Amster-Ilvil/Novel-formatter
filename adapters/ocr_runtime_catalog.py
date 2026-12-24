#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Side-effect-free OCR environment/model detection.

Older releases only trusted ``.ocr-runtime-state/*.json`` markers written after
a successful run.  That made already-installed environments appear missing
when the project directory was copied or upgraded.  This catalog now combines:

* the successful-run marker (strongest signal),
* the actual virtualenv and installed package,
* known local model-cache locations,
* an optional deep import probe used by the GUI's “重新检测” button.

Detection never creates a venv and never downloads a model.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from adapters.paddle_ocr_models import (
    PADDLE_DETECTION_MODEL,
    PADDLE_RECOGNITION_MODEL,
    PADDLE_RUNTIME_SIGNATURE,
)
ROOT = Path(__file__).parent.parent
STATE_DIR = ROOT / ".ocr-runtime-state"
HAYAI_ONNX_VENV_DIR = ROOT / ".venv-ndlocr-lite"


@dataclass(frozen=True)
class RuntimeComponent:
    id: str
    label: str
    kind: str
    note: str
    venv_dir: str = ""


@dataclass(frozen=True)
class RuntimeProbe:
    component_id: str
    ready: bool
    installed: bool
    detail: str
    source: str = ""


COMPONENTS: dict[str, RuntimeComponent] = {
    "paddle_ocr": RuntimeComponent(
        "paddle_ocr", "PaddleOCR / PP-OCR", "本地模型",
        "会创建独立 Python 环境；日文竖排使用 japan，简体中文横排使用 ch，模型缓存彼此按上游语言配置加载。",
        ".venv-paddle",
    ),
    "paddle_structure": RuntimeComponent(
        "paddle_structure", "PP-StructureV3", "本地模型",
        "会安装 paddlex[ocr] 并下载版面分析模型，通常比纯 OCR 更大。",
        ".venv-paddle",
    ),
    "paddle_vl": RuntimeComponent(
        "paddle_vl", "PaddleOCR-VL-1.6", "本地大模型",
        "Apple Silicon 默认使用 PaddleOCR 官方 MLX-VLM 后端（独立 .venv-mlx-vlm）；"
        "其它平台或 MLX 失败自动回退原生 Paddle，PP-OCRv6 / PP-Structure 不受影响。",
        ".venv-paddle",
    ),
    "ndlocr_lite": RuntimeComponent(
        "ndlocr_lite", "NDLOCR-Lite 2.0.0", "本地模型",
        "固定官方 2.0.0 源码与四个 ONNX 权重；共用本地 ONNX Python 环境。",
        ".venv-ndlocr-lite",
    ),
    "findtext_centernet_ruby": RuntimeComponent(
        "findtext_centernet_ruby", "findtextCenterNet Ruby 新版 ONNX", "本地模型",
        "与其它本地 OCR 使用同一套运行环境检测和安装确认；使用固定提交的上游 ONNX 推理代码，"
        "由长期存活的 adapter worker 直接 import 原项目 run_ocr.py，Detector/Transformer 仅加载一次。"
        "Novel Formatter 只提供 Smart ROI 与解析上游 Ruby JSON，不改主 OCR、OCR 对比或 Fusion。",
        ".venv-findtext-centernet",
    ),
    "hayai_ocr_supernova": RuntimeComponent(
        "hayai_ocr_supernova", "Hayai OCR v2.7 Supernova · ONNX INT8", "本地模型",
        "官方 v2.7 ONNX INT8 权重；复用 Novel Formatter 的 ONNX OCR 环境，CPU 推理。",
        str(HAYAI_ONNX_VENV_DIR),
    ),
    "manga_48px": RuntimeComponent(
        "manga_48px", "Manga 48px AR OCR", "本地模型",
        "首次使用下载 Manga Image Translator 官方 48px 自回归权重（约 195 MB）、字符表和独立 PyTorch 环境。",
        ".venv-manga-48px",
    ),
    "screen_ai": RuntimeComponent(
        "screen_ai", "ScreenAI", "本地模型",
        "首次使用前会先征求确认；确认后从 Google Chromium CIPD 获取对应平台的 ScreenAI 153.8 资源，"
        "并在项目内独立安装 Pillow / protobuf。资源或依赖缺失时可再次确认修复。",
        ".ocr-runtimes/screenai",
    ),
}

_PACKAGE_MARKERS = {
    "paddle_ocr": ("paddle", "paddleocr"),
    "paddle_structure": ("paddle", "paddleocr", "paddlex"),
    "paddle_vl": ("paddle", "paddleocr", "paddlex"),
    "ndlocr_lite": ("onnxruntime", "cv2", "yaml"),
    "findtext_centernet_ruby": ("numpy", "huggingface_hub", "PIL", "onnxruntime"),
    "hayai_ocr_supernova": ("onnxruntime", "numpy", "PIL", "tokenizers"),
    "manga_48px": ("torch", "einops", "PIL"),
}
_DEEP_IMPORTS = {
    "paddle_ocr": "import paddle, paddleocr",
    "paddle_structure": "import paddle, paddleocr, paddlex",
    "paddle_vl": "import paddle, paddleocr, paddlex",
    "ndlocr_lite": "import onnxruntime, cv2, yaml",
    "findtext_centernet_ruby": "import numpy, huggingface_hub, onnxruntime; from PIL import Image",
    "hayai_ocr_supernova": "import onnxruntime, numpy, tokenizers; from PIL import Image; assert callable(getattr(tokenizers.Tokenizer, 'decode', None))",
    "manga_48px": "import torch, einops; from PIL import Image",
}
_PROBE_CACHE: dict[tuple[str, bool], RuntimeProbe] = {}


def _venv_root(component_id: str) -> Path:
    component = COMPONENTS[component_id]
    if not component.venv_dir:
        return ROOT
    path = Path(component.venv_dir).expanduser()
    return path if path.is_absolute() else ROOT / path


def _venv_python_path(component_id: str) -> Path | None:
    root = _venv_root(component_id)
    for path in (root / "bin" / "python", root / "Scripts" / "python.exe"):
        if path.exists():
            return path
    return None


def _venv_python_exists(venv_dir: str) -> bool:
    if not venv_dir:
        return True
    value = Path(venv_dir).expanduser()
    root = value if value.is_absolute() else ROOT / value
    return any(path.exists() for path in (root / "bin" / "python", root / "Scripts" / "python.exe"))


def _site_package_roots(component_id: str) -> list[Path]:
    root = _venv_root(component_id)
    candidates = [root / "Lib" / "site-packages"]
    candidates.extend((root / "lib").glob("python*/site-packages") if (root / "lib").exists() else [])
    return [path for path in candidates if path.is_dir()]


def _module_marker_exists(component_id: str, module: str) -> bool:
    normalized = module.replace(".", "/")
    package_leaf = normalized.split("/")[0]
    for site in _site_package_roots(component_id):
        if (site / normalized).exists() or (site / f"{normalized}.py").exists():
            return True
        prefix = package_leaf.replace("_", "-").lower()
        for item in site.iterdir():
            name = item.name.lower().replace("_", "-")
            if name.startswith(prefix + "-") and (name.endswith(".dist-info") or name.endswith(".egg-info")):
                return True
    return False


def _distribution_version_from_site(component_id: str, distribution: str) -> str:
    """Read an installed distribution version without importing its runtime."""
    prefix = str(distribution or "").strip().lower().replace("-", "_") + "_"
    for site in _site_package_roots(component_id):
        try:
            for item in site.iterdir():
                normalized = item.name.lower().replace("-", "_")
                if not (normalized.startswith(prefix) and normalized.endswith(".dist_info")):
                    continue
                metadata = item / "METADATA"
                if metadata.is_file():
                    for line in metadata.read_text(encoding="utf-8", errors="ignore").splitlines():
                        if line.lower().startswith("version:"):
                            return line.split(":", 1)[1].strip()
                # Fall back to the canonical dist-info directory name.
                raw = item.name[:-len(".dist-info")] if item.name.endswith(".dist-info") else item.name
                if "-" in raw:
                    return raw.rsplit("-", 1)[1].strip()
        except OSError:
            continue
    return ""


def _manga_48px_effective_python() -> tuple[Path | None, str]:
    """Return a verified 48px Python without installing or downloading.

    Runtime readiness must match the adapter's actual launch policy. A stale
    project-local venv marker used to report READY even when that venv had no
    torch, while the adapter later fell back to another interpreter or failed.
    Probe explicit override, private venv, then the current interpreter and
    accept only a process that can import every required package (and PyTorch
    2.14+ on M6).
    """
    candidates: list[tuple[Path, str]] = []
    explicit = os.environ.get("NOVEL_FORMATTER_MANGA_48PX_PYTHON", "").strip()
    if explicit:
        candidates.append((Path(explicit).expanduser(), "explicit"))
    private = _venv_python_path("manga_48px")
    if private is not None:
        candidates.append((private, "private"))
    candidates.append((Path(sys.executable).resolve(), "current"))
    marker = "import torch, einops, numpy; from PIL import Image; assert torch.__version__"
    try:
        from utils.apple_silicon_runtime import is_m6
        m6 = bool(is_m6())
    except Exception:
        m6 = False
    if m6:
        marker += (
            "; v=torch.__version__.split('+',1)[0].split('.'); "
            "n=tuple(int(''.join(c for c in p if c.isdigit()) or 0) for p in v[:2]); "
            "assert n >= (2,14)"
        )
    seen: set[str] = set()
    for python, source in candidates:
        key = str(python)
        if key in seen or not python.is_file():
            continue
        seen.add(key)
        try:
            proc = subprocess.run(
                [str(python), "-c", marker],
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=20,
            )
        except Exception:
            continue
        if proc.returncode == 0:
            return python, source
    return None, ""


def _ndlocr_environment_installed(*, deep: bool = False) -> tuple[bool, str]:
    # Mirror setup_venv's precedence. An invalid explicit interpreter must not
    # fall back to a different venv and appear READY in the UI.
    from adapters import ndlocr_lite_adapter as ndl
    explicit = os.environ.get("NOVEL_FORMATTER_NDLOCR_PYTHON", "").strip()
    if explicit:
        python = Path(explicit).expanduser().resolve()
        source = "explicit"
        if not python.is_file():
            return False, "指定的 NDLOCR Python 不存在"
    else:
        try:
            local_source = ndl._explicit_local_source()
            if local_source is None:
                local_source = ROOT / ".ocr-runtimes" / "ndlocr-lite"
            current_ready = ndl._runtime_assets_ready(local_source) and ndl._current_interpreter_ready()
        except (OSError, RuntimeError, ValueError):
            current_ready = False
        if current_ready:
            return True, "NDLOCR 当前 Python 与离线源码可用"
        python = _venv_python_path("ndlocr_lite")
        source = "private"
        if python is None:
            return False, "未找到独立运行环境或可用的当前 Python"
    # The executable may exist even when dependencies do not. Probe the actual
    # interpreter (with its inherited offline environment), never install.
    if source == "private" and not deep:
        if not all(_module_marker_exists("ndlocr_lite", marker) for marker in _PACKAGE_MARKERS["ndlocr_lite"]):
            return False, "NDLOCR 运行环境存在，但所需依赖不完整"
        return True, f"NDLOCR 运行环境已安装（{source}: {python}）"
    try:
        result = subprocess.run([str(python), "-c", "import onnxruntime, cv2, yaml, numpy; from PIL import Image; assert onnxruntime.__version__.split('.')[0] == '1'"], capture_output=True, text=True, timeout=15)
        if result.returncode != 0:
            return False, "NDLOCR 指定环境无法导入必需依赖"
    except (OSError, subprocess.SubprocessError):
        return False, "NDLOCR Python 导入检测失败"
    return True, f"NDLOCR 运行环境已验证（{source}: {python}）"


def _environment_installed(component_id: str, *, deep: bool = False) -> tuple[bool, str]:
    if component_id == "ndlocr_lite":
        return _ndlocr_environment_installed(deep=deep)
    if component_id == "manga_48px":
        python, source = _manga_48px_effective_python()
        if python is None:
            return False, "48px 运行环境存在标记，但 torch/einops/Pillow 无法实际导入"
        if deep:
            try:
                result = subprocess.run(
                    [str(python), "-c", _DEEP_IMPORTS[component_id]],
                    capture_output=True, text=True, timeout=20,
                )
            except Exception as exc:
                return False, f"48px 环境导入检测失败：{exc}"
            if result.returncode != 0:
                detail = (result.stderr or result.stdout or "导入失败").strip().splitlines()[-1]
                return False, f"48px 环境存在但无法导入：{detail}"
        return True, f"48px 运行环境已验证（{source}: {python}）"
    python = _venv_python_path(component_id)
    python_source = "private"
    if component_id == "hayai_ocr_supernova":
        from adapters.hayai_ocr_adapter import _onnx_effective_python
        python, python_source = _onnx_effective_python()
        if python is None:
            return False, ("Hayai ONNX 指定的 Python 环境不可用（检查 Tokenizer.decode；建议 tokenizers 0.22.2）" if python_source == "invalid-explicit"
                           else "缺少 Hayai ONNX Runtime 环境或依赖")
        return True, f"Hayai ONNX Runtime 环境已验证（{python_source}: {python}）"
    if python is None:
        return False, "未找到独立运行环境"
    markers = _PACKAGE_MARKERS.get(component_id, ())
    if markers and not all(_module_marker_exists(component_id, marker) for marker in markers):
        return False, "运行环境存在，但所需 OCR 包不完整"
    if deep:
        try:
            result = subprocess.run(
                [str(python), "-c", _DEEP_IMPORTS[component_id]],
                capture_output=True, text=True, timeout=15,
            )
        except Exception as exc:
            return False, f"环境导入检测失败：{exc}"
        if result.returncode != 0:
            detail = (result.stderr or result.stdout or "导入失败").strip().splitlines()[-1]
            return False, f"环境存在但无法导入：{detail}"
    return True, "OCR 运行环境已安装"


def _has_large_file(root: Path, minimum: int = 500_000, name_tokens: tuple[str, ...] = ()) -> bool:
    if not root.exists():
        return False
    try:
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            if path.stat().st_size < minimum:
                continue
            lowered = str(path).lower()
            if not name_tokens or any(token.lower() in lowered for token in name_tokens):
                return True
    except OSError:
        return False
    return False


def _model_cache_ready(component_id: str) -> tuple[bool, str]:
    home = Path.home()
    if component_id == "findtext_centernet_ruby":
        from adapters import findtext_centernet_ruby as ruby
        override = os.environ.get("NOVEL_FORMATTER_FINDTEXT_CENTERNET_DIR", "").strip()
        source = Path(override).expanduser() if override else ROOT / ".ocr-runtimes" / "findtext-centernet" / ruby.DEFAULT_SOURCE_DIR.name
        ready = ruby._source_tree_ready(source) and ruby._linedetect_path(source).is_file() and ruby._ready_backend(source) == "onnx"
        return (True, "检测到完整新版 findtextCenterNet Ruby ONNX（c1061f171e11）") if ready else (False, "新版 Ruby ONNX 源码/权重/linedetect 未准备完整；旧模型不再可用")
    if component_id == "manga_48px":
        # Resolve the same offline directory as Manga48pxSession and the inspector.
        from utils.model_inventory import manga_48px_cache_dir
        cache = manga_48px_cache_dir()
        model = cache / "ocr_ar_48px.ckpt"
        dictionary = cache / "alphabet-all-v7.txt"
        part = cache / "ocr_ar_48px.ckpt.part"
        try:
            ready = model.stat().st_size == 204_290_192 and dictionary.stat().st_size >= 1_000
        except OSError:
            ready = False
        if ready:
            return True, "检测到完整 48px AR 官方权重与字符表"
        try:
            partial_mb = part.stat().st_size / 1024 / 1024
        except OSError:
            partial_mb = 0.0
        if partial_mb > 0:
            return False, f"48px AR 权重已下载 {partial_mb:.1f}/194.8 MiB，下次会断点续传"
        return False, "环境已安装，但 48px AR 权重尚未下载完整"

    if component_id == "hayai_ocr_supernova":
        from adapters.hayai_ocr_adapter import _onnx_assets_ready, _resolved_model_cache
        if _onnx_assets_ready():
            return True, f"Hayai v2.7 ONNX INT8 权重和配置齐全（{_resolved_model_cache().resolve()}）"
        return False, "Hayai v2.7 ONNX INT8 权重或配置不完整"

    if component_id == "ndlocr_lite":
        from adapters import ndlocr_lite_adapter as ndl
        try:
            source_dir = ndl._explicit_local_source() or ROOT / ".ocr-runtimes" / "ndlocr-lite"
            ready = ndl._runtime_assets_ready(source_dir)
        except (OSError, RuntimeError, ValueError):
            ready = False
        return (True, "NDLOCR-Lite 源码、配置和四个 ONNX 模型齐全") if ready else (False, "NDLOCR-Lite 源码、配置或所需 ONNX 权重不完整")

    if component_id.startswith("paddle"):
        roots = [
            home / ".paddlex" / "official_models",
            home / ".paddleocr",
            home / ".cache" / "paddle",
            home / ".cache" / "PaddleX",
        ]
        if component_id == "paddle_vl":
            tokens = ("vl", "vision-language", "paddleocr-vl")
            ready = any(_has_large_file(root, 1_000_000, tokens) for root in roots)
            # Official MLX-VLM downloads the model through Hugging Face rather
            # than PaddleX caches. Recognize that cache as a valid reusable VL
            # model without requiring a project-local state marker.
            mlx_hf = (
                home / ".cache" / "huggingface" / "hub"
                / "models--PaddlePaddle--PaddleOCR-VL-1.6"
            )
            ready = ready or _has_large_file(mlx_hf, 1_000_000)
        else:
            v6_ready = all(
                any(_has_large_file(root, 1_000_000, (model_name,)) for root in roots)
                for model_name in (PADDLE_DETECTION_MODEL, PADDLE_RECOGNITION_MODEL)
            )
            default_ready = any(
                _has_large_file(root, 1_000_000, ("ocr", "det", "rec", "japan", "PP-OCR"))
                for root in roots
            )
            ready = v6_ready or default_ready
            if component_id == "paddle_structure":
                ready = ready and any(
                    _has_large_file(root, 1_000_000, ("layout", "doclayout", "structure"))
                    for root in roots
                )
        label = {"paddle_ocr": "PaddleOCR", "paddle_structure": "PP-StructureV3 + PaddleOCR", "paddle_vl": "PaddleOCR-VL"}[component_id]
        return (True, f"检测到 {label} 本地模型缓存") if ready else (False, f"环境已安装，但未检测到 {label} 模型缓存")


    return True, "本地组件可用"


def _user_state_dir() -> Path:
    """Stable per-user state that survives replacing/upgrading the source tree.

    The project-local marker is kept for backwards compatibility, but GUI
    readiness must not regress merely because the application directory was
    replaced.  This directory contains only tiny readiness metadata, never
    model files or user content.
    """
    override = os.environ.get("NOVEL_FORMATTER_RUNTIME_STATE_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    home = Path.home()
    if sys.platform == "darwin":
        return home / "Library" / "Caches" / "NovelFormatter" / "ocr-runtime-state"
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA", "").strip()
        return (Path(base) if base else home / "AppData" / "Local") / "NovelFormatter" / "ocr-runtime-state"
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    return (Path(xdg).expanduser() if xdg else home / ".cache") / "novel-formatter" / "ocr-runtime-state"


def _state_path(component_id: str) -> Path:
    """Legacy/project-local marker path kept for compatibility/tests."""
    return STATE_DIR / f"{component_id}.json"


def _state_paths(component_id: str) -> list[Path]:
    paths = [_state_path(component_id), _user_state_dir() / f"{component_id}.json"]
    unique: list[Path] = []
    seen: set[str] = set()
    for path in paths:
        try:
            key = str(path.expanduser().resolve())
        except OSError:
            key = str(path.expanduser())
        if key not in seen:
            seen.add(key)
            unique.append(Path(key))
    return unique


def _read_ready_payload(component_id: str) -> dict | None:
    candidates: list[tuple[int, dict]] = []
    for path in _state_paths(component_id):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if bool(payload.get("ready")):
                candidates.append((path.stat().st_mtime_ns, payload))
        except Exception:
            continue
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def _runtime_python_exists(component_id: str) -> bool:
    """Check the effective runtime while preserving legacy test/plugin hooks."""
    if component_id == "ndlocr_lite":
        return _ndlocr_environment_installed()[0]
    if component_id == "manga_48px":
        return _manga_48px_effective_python()[0] is not None
    if component_id == "hayai_ocr_supernova":
        from adapters.hayai_ocr_adapter import _onnx_effective_python
        return _onnx_effective_python()[0] is not None
    return _venv_python_exists(COMPONENTS[component_id].venv_dir)


def _state_marker_ready(component_id: str) -> bool:
    try:
        payload = _read_ready_payload(component_id)
        if not payload or not _runtime_python_exists(component_id):
            return False
        if component_id == "findtext_centernet_ruby":
            from adapters.findtext_centernet_ruby import UPSTREAM_WEIGHT_REVISION
            return (payload.get("weight_revision") == UPSTREAM_WEIGHT_REVISION
                    and payload.get("backend") == "onnx" and _model_cache_ready(component_id)[0])
        if component_id == "manga_48px":
            # A READY marker is only advisory. Verify the effective Python and
            # local weights every time so an empty/stale venv cannot masquerade
            # as a usable 48px runtime after copying/upgrading the app.
            env_ready, _detail = _environment_installed(component_id, deep=False)
            return bool(env_ready and _model_cache_ready(component_id)[0])
        if component_id == "ndlocr_lite":
            # READY and scanning must use the same actual source/config/weights.
            return _model_cache_ready(component_id)[0]
        # PaddleOCR v6 medium 在部分网络环境中不可下载；当前运行时允许
        # worker 自动回退到 PaddleOCR 默认日文模型，因此只核对“新版
        # PaddleOCR 运行时”签名，不再把 v6 medium 权重作为唯一 ready 条件。
        if component_id in {"paddle_ocr", "paddle_structure"}:
            return payload.get("runtime_signature") == PADDLE_RUNTIME_SIGNATURE
        if component_id == "hayai_ocr_supernova":
            from adapters.hayai_ocr_adapter import SUPERNOVA_RUNTIME_VERSION
            return (payload.get("version") == SUPERNOVA_RUNTIME_VERSION and
                    payload.get("backend") == "onnx_int8" and
                    _model_cache_ready(component_id)[0])
        return True
    except Exception:
        return False


def mark_runtime_ready(component_id: str, **details) -> None:
    if component_id not in COMPONENTS:
        return
    component = COMPONENTS[component_id]
    if not _runtime_python_exists(component_id):
        return
    payload = {"component": component_id, "ready": True, **details}
    encoded = json.dumps(payload, ensure_ascii=False, indent=2)
    wrote = False
    for path in _state_paths(component_id):
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".tmp")
            tmp.write_text(encoded, encoding="utf-8")
            tmp.replace(path)
            wrote = True
        except OSError:
            continue
    if wrote:
        _PROBE_CACHE.clear()


def clear_runtime_ready(component_id: str) -> None:
    """Invalidate successful-run markers after a verified runtime failure."""
    for path in _state_paths(component_id):
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
    _PROBE_CACHE.clear()


def probe_runtime(component_id: str, *, deep: bool = False, refresh: bool = False) -> RuntimeProbe:
    if component_id == "screen_ai":
        from adapters.screenai_adapter import resolve_resources, check_runtime
        from adapters.screenai_installer import dependency_status
        resource_ok = False
        resource_detail = "ScreenAI 153.8 本地资源缺失或不完整"
        try:
            resource_root = resolve_resources()
            resource_ok = True
            resource_detail = f"ScreenAI 153.8 资源可用：{resource_root}"
        except Exception as exc:
            resource_detail = str(exc)
        dependencies_ok, dependencies_detail = dependency_status()
        installed = resource_ok or dependencies_ok
        if not resource_ok or not dependencies_ok:
            detail = "；".join(
                text for text, ready in ((resource_detail, resource_ok), (dependencies_detail, dependencies_ok))
                if not ready
            )
            return RuntimeProbe(component_id, False, installed, detail, "screenai")
        if deep:
            try:
                check_runtime()
            except Exception as exc:
                return RuntimeProbe(component_id, False, True, str(exc), "screenai")
        return RuntimeProbe(component_id, True, True, "ScreenAI 153.8 资源与依赖可用", "screenai")
    if component_id not in COMPONENTS:
        return RuntimeProbe(component_id, False, False, "未知或已移除的 OCR 组件", "unknown")
    key = (component_id, deep)
    if not refresh and key in _PROBE_CACHE:
        return _PROBE_CACHE[key]

    override = os.environ.get(f"NOVEL_FORMATTER_{component_id.upper()}_READY", "").strip().lower()
    if override in {"1", "true", "yes", "on"}:
        probe = RuntimeProbe(component_id, True, True, "由环境变量标记为可用", "override")
    elif _state_marker_ready(component_id):
        probe = RuntimeProbe(component_id, True, True, "已通过实际 OCR 推理验证", "state")
    else:
        installed, env_detail = _environment_installed(component_id, deep=deep)
        if not installed:
            probe = RuntimeProbe(component_id, False, False, env_detail, "environment")
        else:
            model_ready, model_detail = _model_cache_ready(component_id)
            probe = RuntimeProbe(component_id, model_ready, True, model_detail if not model_ready else model_detail, "scan")
    _PROBE_CACHE[key] = probe
    return probe


def runtime_ready(component_id: str) -> bool:
    probe = probe_runtime(component_id)
    # Negative probes are intentionally short-lived.  A first OCR attempt may
    # have downloaded the model after the confirmation dialog was shown but
    # before a success marker could be written.  Re-scan real files on the next
    # start instead of serving a stale False forever from _PROBE_CACHE.
    if not probe.ready:
        probe = probe_runtime(component_id, refresh=True)
    return probe.ready


def runtime_status_text(component_id: str, *, deep: bool = False, refresh: bool = False) -> str:
    if component_id == "screen_ai":
        from adapters.screenai_adapter import runtime_status
        return runtime_status(deep=deep)
    if component_id == "windows_snipping_ocr":
        try:
            from adapters.windows_snipping_ocr_adapter import runtime_status
            return runtime_status()
        except Exception as exc:
            return f"Windows Snipping OCR 检测失败：{exc}"
    if component_id == "apple_vision":
        try:
            import platform
            from adapters.vision_backends import BackendFactory
            native_ready, _ = BackendFactory.create("native_helper").is_available()
            live_ready, _ = BackendFactory.create("live_text").is_available()
            shortcut_ready, _ = BackendFactory.create("shortcut").is_available()
            arch = platform.machine() or "unknown"
            ready = []
            if native_ready:
                ready.append("原生 Vision")
            if live_ready:
                ready.append("Live Text")
            if shortcut_ready:
                ready.append("快捷指令")
            return (f"{arch} · " + " / ".join(ready) + " 可用") if ready else f"{arch} · Apple OCR 通道均不可用"
        except Exception:
            return "Apple Vision 检测失败"
    probe = probe_runtime(component_id, deep=deep, refresh=refresh)
    if not probe.ready and not refresh:
        # Keep status labels consistent with the install-confirmation path: a
        # model that appeared on disk after the previous probe should become
        # "本地可用" without requiring the user to press a separate refresh button.
        probe = probe_runtime(component_id, deep=deep, refresh=True)
    if probe.ready:
        return "本地可用"
    if probe.installed:
        return "环境已安装·模型待确认"
    return "未安装·运行时先确认"


def clear_probe_cache() -> None:
    _PROBE_CACHE.clear()


def required_components(
    adapter_id: str,
    *,
    paddle_pipeline: str = "ocr",
    layout_engine: str = "",
    recognition_engine: str = "",
    engine_options: dict | None = None,
) -> list[str]:
    del layout_engine
    engine = recognition_engine or adapter_id
    if engine == "paddle_ocr":
        return [{"ocr":"paddle_ocr","structure":"paddle_structure","vl":"paddle_vl"}.get(paddle_pipeline,"paddle_ocr")]
    if engine == "hayai_ocr":
        return ["hayai_ocr_supernova"]
    if engine == "screen_ai":
        return ["screen_ai"]
    if engine in {"ndlocr_lite","manga_48px"}:
        return [engine]
    return []


def missing_components(component_ids: list[str]) -> list[RuntimeComponent]:
    missing: list[RuntimeComponent] = []
    for cid in component_ids:
        if cid not in COMPONENTS:
            continue
        if runtime_ready(cid):
            continue
        if cid == "hayai_ocr_supernova":
            # Cached weights are more important than source-local environment
            # location.  A new source ZIP may only need its persistent venv
            # created/repaired; never prompt as if already-local weights must be
            # downloaded again.
            # Hayai weights are much larger/more important than the small Python
            # environment.  Once the required model assets are already cached,
            # do not show a misleading "install model" confirmation just
            # because a newly unpacked Novel Formatter version has not yet
            # created its persistent venv.  ensure_venv() will idempotently
            # prepare/repair the shared per-user venv when OCR actually starts.
            try:
                if _model_cache_ready(cid)[0]:
                    continue
            except Exception:
                pass
        missing.append(COMPONENTS[cid])
    return missing


def confirmation_text(components: list[RuntimeComponent]) -> str:
    lines = ["检测到以下 OCR 运行环境或模型尚未完成首次安装/加载：", ""]
    any_cached_model = False
    for component in components:
        probe = probe_runtime(component.id, refresh=True)
        lines.append(f"• {component.label}（{component.kind}）")
        if component.id == "screen_ai":
            lines.append(f"  当前状态：{probe.detail}")
            if "资源" in probe.detail:
                lines.append("  将按当前系统及 CPU 下载 ScreenAI 153.8 原生资源（Linux x86-64 / Mac ARM64 或 Intel / Windows x64）；已有完整资源不重复下载。")
            if "依赖" in probe.detail or "Python" in probe.detail or "环境" in probe.detail or "编译器" in probe.detail:
                lines.append("  将在 Novel-formatter/.ocr-runtimes/screenai 内安装独立 Python 依赖，不修改其它 OCR 环境。")
            continue
        if probe.installed and not probe.ready:
            lines.append(f"  已检测到运行环境，但模型尚未确认完整：{probe.detail}")
        else:
            # Do not hide the actual environment failure behind a generic model
            # description.  In particular, Hayai weights can already be cached
            # globally while a newly unpacked app folder is only missing its
            # small Python venv.
            lines.append(f"  运行环境状态：{probe.detail}")
            try:
                model_ready, model_detail = _model_cache_ready(component.id)
            except Exception:
                model_ready, model_detail = False, ""
            if model_ready:
                any_cached_model = True
                lines.append(f"  模型已在本地：{model_detail}；不会重复下载模型。")
            else:
                lines.append(f"  {component.note}")
    if any_cached_model:
        lines.extend(["", "本地模型已存在的项目只会修复/创建缺失运行环境，不会重新下载权重。"] )
    else:
        button = "确认下载并继续" if any(component.id == "screen_ai" for component in components) else "安装并继续"
        lines.extend(["", f"只有点击“{button}”后才会创建环境、联网下载并启动识别；点击取消不会下载任何模型。"] )
    if any(component.id == "screen_ai" for component in components):
        lines.extend(["", "ScreenAI 使用 Google Chromium CIPD 和 Python 包源下载；OCR 图片不会上传。只有点击“确认下载并继续”后才开始下载，取消后不会改动本地文件。"])
    return "\n".join(lines)


def installed_local_layout_engines() -> list[str]:
    candidates = ["ndlocr_lite", "paddle_ocr", "paddle_structure"]
    return [item for item in candidates if runtime_ready(item)]


def installed_local_recognition_engines() -> list[str]:
    # The UI engine remains ``hayai_ocr``; its actual runtime is ONNX INT8.
    candidates = ["manga_48px", "ndlocr_lite", "paddle_ocr"]
    installed = [item for item in candidates if runtime_ready(item)]
    if runtime_ready("hayai_ocr_supernova"):
        installed.insert(0, "hayai_ocr")
    try:
        from adapters.windows_snipping_ocr_adapter import availability
        if availability()[0]:
            installed.append("windows_snipping_ocr")
    except Exception:
        pass
    return installed
