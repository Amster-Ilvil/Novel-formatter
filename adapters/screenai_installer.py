"""Explicit, project-local installer for the pinned ScreenAI runtime."""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
import urllib.request
import venv
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent.parent
SCREENAI_ROOT = ROOT / ".ocr-runtimes" / "screenai"
RESOURCE_ROOT = SCREENAI_ROOT / "resources"
PYTHON_ROOT = SCREENAI_ROOT / "python"
REQUIREMENTS = ROOT / "requirements-screenai.txt"
CIPD_VERSION = "version:153.08"
CIPD_BASE_URL = "https://chrome-infra-packages.appspot.com/client"
PACKAGE_BASE = "chromium/third_party/screen-ai/"


def _report(callback: Callable[[str], None] | None, message: str) -> None:
    if callable(callback):
        try:
            callback(message)
        except Exception:
            pass


def _offline_requested() -> bool:
    yes = {"1", "true", "yes", "on"}
    names = (
        "NOVEL_FORMATTER_OCR_OFFLINE",
        "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE",
        "PIP_NO_INDEX",
    )
    return any(os.environ.get(name, "").strip().lower() in yes for name in names)


def _cipd_platform() -> tuple[str, str, str]:
    system = platform.system()
    machine = platform.machine().lower()
    if system == "Darwin" and machine in {"arm64", "aarch64"}:
        return "mac-arm64", "mac-arm64", "cipd"
    if system == "Darwin" and machine in {"x86_64", "amd64"}:
        return "mac-amd64", "mac-amd64", "cipd"
    if system == "Linux" and machine in {"x86_64", "amd64"}:
        return "linux", "linux-amd64", "cipd"
    if system == "Windows" and machine in {"x86_64", "amd64"}:
        return "windows-amd64", "windows-amd64", "cipd.exe"
    raise RuntimeError(f"ScreenAI 153.8 暂不支持此平台：{system} / {machine}")


def _download(url: str, destination: Path, callback: Callable[[str], None] | None) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".download")
    request = urllib.request.Request(url, headers={"User-Agent": "NovelFormatter-ScreenAI-Setup/1"})
    try:
        _report(callback, "正在下载 Google CIPD 安装器…")
        with urllib.request.urlopen(request, timeout=90) as response, temporary.open("wb") as output:
            total = int(response.headers.get("Content-Length") or 0)
            downloaded = 0
            last_report = 0
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)
                downloaded += len(chunk)
                if downloaded - last_report >= 8 * 1024 * 1024:
                    if total:
                        _report(callback, f"正在下载 Google CIPD 安装器… {downloaded // (1024 * 1024)} / {total // (1024 * 1024)} MB")
                    last_report = downloaded
            output.flush()
            os.fsync(output.fileno())
        if temporary.stat().st_size < 1024 * 1024:
            raise RuntimeError("下载的 CIPD 安装器文件过小，拒绝执行。")
        os.replace(temporary, destination)
        if os.name != "nt":
            destination.chmod(0o755)
    finally:
        temporary.unlink(missing_ok=True)


def _run(command: list[str], *, label: str, env: dict[str, str], timeout: int = 1800) -> None:
    try:
        result = subprocess.run(command, capture_output=True, text=True, env=env, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"{label}超时；可以再次选择 ScreenAI 并确认修复后重试。") from exc
    except OSError as exc:
        raise RuntimeError(f"无法启动{label}：{exc}") from exc
    if result.returncode:
        detail = (result.stderr or result.stdout or "未知错误").strip()
        raise RuntimeError(f"{label}失败：\n{detail[-4000:]}")


def _resource_ready() -> bool:
    try:
        from adapters.screenai_adapter import resolve_resources
        resolve_resources()
        return True
    except Exception:
        return False


def _python_executable() -> Path:
    return PYTHON_ROOT / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _probe_python(python: Path) -> tuple[bool, str]:
    if not python.is_file():
        return False, "项目内 Python 环境不存在"
    code = (
        "import sys; from PIL import __version__ as p; "
        "from google.protobuf import __version__ as b; "
        "v=lambda s: tuple(int(x) for x in s.split('.')[:3]); "
        "assert sys.version_info >= (3,10); assert (10,0,0) <= v(p) < (13,0,0); "
        "assert (6,33,1) <= v(b) < (7,0,0)"
    )
    try:
        result = subprocess.run([str(python), "-c", code], capture_output=True, text=True, timeout=20)
    except Exception as exc:
        return False, f"项目内 Python 无法运行：{exc}"
    if result.returncode:
        detail = (result.stderr or result.stdout or "ScreenAI 依赖版本不符合").strip().splitlines()[-1]
        return False, f"ScreenAI 依赖不完整：{detail}"
    return True, "Pillow 与 protobuf 版本符合要求"


def dependency_status() -> tuple[bool, str]:
    """Check the managed worker Python without importing into the GUI process."""
    explicit = os.environ.get("NOVEL_FORMATTER_SCREENAI_PYTHON", "").strip()
    python = Path(explicit).expanduser() if explicit else _python_executable()
    ready, detail = _probe_python(python)
    if ready and platform.system() == "Linux":
        from adapters.screenai_native_runtime.native import linux_stub_status
        shim_ok, shim_detail = linux_stub_status()
        if not shim_ok:
            return False, shim_detail
    return ready, detail


def _ensure_python_environment(callback: Callable[[str], None] | None) -> Path:
    explicit = os.environ.get("NOVEL_FORMATTER_SCREENAI_PYTHON", "").strip()
    if explicit:
        python = Path(explicit).expanduser()
        ready, _ = _probe_python(python)
        if ready:
            return python
        _report(callback, "正在为已指定的 ScreenAI Python 环境安装依赖…")
        env = dict(os.environ)
        env["PIP_CACHE_DIR"] = str(SCREENAI_ROOT / "pip-cache")
        command = [str(python), "-m", "pip", "install", "--only-binary=:all:", "-r", str(REQUIREMENTS)]
        _run(command, label="ScreenAI Python 依赖安装", env=env)
        ready, detail = _probe_python(python)
        if not ready:
            raise RuntimeError(detail)
        return python

    python = _python_executable()
    if python.is_file():
        try:
            result = subprocess.run(
                [str(python), "-c", "import sys,sysconfig; print(f'{sys.version_info.major}.{sys.version_info.minor}'); print(sysconfig.get_paths()['purelib'])"],
                capture_output=True, text=True, timeout=15,
            )
        except Exception:
            result = None
        lines = result.stdout.splitlines() if result and result.returncode == 0 else []
        same_python = bool(lines and lines[0] == f"{sys.version_info.major}.{sys.version_info.minor}")
        if not same_python:
            shutil.rmtree(PYTHON_ROOT, ignore_errors=True)
            python = Path()

    if not python.is_file():
        _report(callback, "正在创建 ScreenAI 独立 Python 环境…")
        shutil.rmtree(PYTHON_ROOT, ignore_errors=True)
        venv.EnvBuilder(with_pip=False, clear=True).create(PYTHON_ROOT)
        python = _python_executable()

    ready, detail = _probe_python(python)
    if ready:
        return python

    site_result = subprocess.run(
        [str(python), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
        capture_output=True, text=True, timeout=15,
    )
    if site_result.returncode or not site_result.stdout.strip():
        raise RuntimeError("无法定位 ScreenAI 独立环境的 site-packages：" + (site_result.stderr or ""))
    site_packages = Path(site_result.stdout.strip())
    site_packages.mkdir(parents=True, exist_ok=True)
    _report(callback, "正在安装 ScreenAI 所需 Pillow 与 protobuf…")
    env = dict(os.environ)
    env["PIP_CACHE_DIR"] = str(SCREENAI_ROOT / "pip-cache")
    env.pop("PIP_TARGET", None)
    env.pop("PIP_PREFIX", None)
    command = [
        sys.executable, "-m", "pip", "install", "--upgrade", "--only-binary=:all:",
        "--target", str(site_packages), "-r", str(REQUIREMENTS),
    ]
    _run(command, label="ScreenAI Python 依赖安装", env=env)
    ready, detail = _probe_python(python)
    if not ready:
        raise RuntimeError(detail)
    return python


def _ensure_native_resources(callback: Callable[[str], None] | None) -> Path:
    from adapters.screenai_adapter import resolve_resources
    explicit = os.environ.get("NOVEL_FORMATTER_SCREENAI_RESOURCES", "").strip()
    if explicit:
        try:
            return resolve_resources()
        except Exception as exc:
            raise RuntimeError(
                "已设置 NOVEL_FORMATTER_SCREENAI_RESOURCES，但目录不完整；"
                "请修复该目录或清除此设置后重试。\n" + str(exc)
            ) from exc
    try:
        return resolve_resources()
    except Exception:
        pass

    package, cipd_platform, executable_name = _cipd_platform()
    tools_dir = SCREENAI_ROOT / "tools" / cipd_platform
    client = tools_dir / executable_name
    # Reuse the already-installed Mac/Windows client from the old layout on
    # the same platform only; Linux uses an architecture-specific cache.
    if platform.system() != "Linux" and not client.is_file():
        old_client = SCREENAI_ROOT / "tools" / executable_name
        from adapters.screenai_adapter import _magic_matches
        if old_client.is_file() and _magic_matches(old_client):
            client = old_client
    if not client.is_file():
        _download(
            f"{CIPD_BASE_URL}?platform={cipd_platform}&version=latest",
            client,
            callback,
        )
    RESOURCE_ROOT.mkdir(parents=True, exist_ok=True)
    cache = SCREENAI_ROOT / "cipd-cache"
    env = dict(os.environ)
    env["CIPD_CACHE_DIR"] = str(cache)
    _report(callback, "正在下载并安装 ScreenAI 153.8 本地模型资源…")
    _run(
        [str(client), "install", "-force", "-root", str(RESOURCE_ROOT), PACKAGE_BASE + package, CIPD_VERSION],
        label="ScreenAI 官方运行资源安装",
        env=env,
    )
    try:
        return resolve_resources()
    except Exception as exc:
        raise RuntimeError("ScreenAI 资源安装后校验失败：" + str(exc)) from exc


def ensure_screenai_runtime(*, progress_callback: Callable[[str], None] | None = None) -> dict[str, str]:
    """Install only after the GUI's explicit confirmation; safe to rerun for repair."""
    if _offline_requested():
        raise RuntimeError("当前已启用离线模式，ScreenAI 缺少资源或依赖；关闭离线模式后再确认下载。")
    if not hasattr(sys, "executable") or not sys.executable:
        raise RuntimeError("找不到 Novel Formatter 当前 Python，无法安装 ScreenAI 依赖。")
    _cipd_platform()  # reject unsupported platforms before any writes/downloads
    if platform.system() == "Linux":
        from adapters.screenai_native_runtime.native import linux_stub_status
        shim_ok, shim_detail = linux_stub_status()
        if not shim_ok:
            raise RuntimeError(shim_detail)
    SCREENAI_ROOT.mkdir(parents=True, exist_ok=True)
    python = _ensure_python_environment(progress_callback)
    resources = _ensure_native_resources(progress_callback)
    ok, detail = _probe_python(python)
    if not ok:
        raise RuntimeError(detail)
    # Native worker is isolated. A successful pip/CIPD exit is not proof the
    # ABI and pinned model can run. Only resume OCR after the actual self-test.
    from adapters.screenai_adapter import ScreenAISession
    _report(progress_callback, "正在验证 ScreenAI 原生模型与日文识别…")
    with ScreenAISession(verbose=False) as session:
        sample = ROOT / "assets" / "screenai" / "selftest_ja_vertical.png"
        _, blocks, error = next(session.iter_recognize([str(sample)]))
    if error or not blocks or "".join(b["text"] for b in blocks) != "日本語の文字認識を確認":
        raise RuntimeError("ScreenAI 日文离线自检未通过：" + str(error or "识别结果不匹配"))
    return {"python": str(python), "resources": str(resources), "status": "ready"}
