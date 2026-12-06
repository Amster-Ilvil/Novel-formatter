"""ScreenAI 153.8 native ABI. Linux tested; Mac/Windows require local self-test."""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any


PACKAGE_DIR = Path(__file__).resolve().parent
RESOURCE_DIR = PACKAGE_DIR / "engine" / "resources"
LIBRARY_NAME = "libchromescreenai.so"

_K_BGRA_8888 = 6
_K_PREMUL = 2
_GetFileSizeFn = ctypes.CFUNCTYPE(ctypes.c_uint32, ctypes.c_char_p)
_GetFileContentFn = ctypes.CFUNCTYPE(
    None, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_void_p
)


class _SkImageInfo(ctypes.Structure):
    _fields_ = [
        ("fColorSpace", ctypes.c_void_p),
        ("fColorType", ctypes.c_int32),
        ("fAlphaType", ctypes.c_int32),
        ("fWidth", ctypes.c_int32),
        ("fHeight", ctypes.c_int32),
    ]


class _SkPixmap(ctypes.Structure):
    _fields_ = [
        ("fPixels", ctypes.c_void_p),
        ("fRowBytes", ctypes.c_size_t),
        ("fInfo", _SkImageInfo),
    ]


class _SkBitmap(ctypes.Structure):
    _fields_ = [
        ("fPixelRef", ctypes.c_void_p),
        ("fPixmap", _SkPixmap),
        ("fFlags", ctypes.c_uint8),
    ]


class _FakeSkPixelRef(ctypes.Structure):
    """Small SkPixelRef stand-in matching the tested 64-bit layout."""

    _fields_ = [
        ("vtable_ptr", ctypes.c_void_p),
        ("refcount", ctypes.c_int32),
        ("_pad", ctypes.c_int32),
        ("fWidth", ctypes.c_int32),
        ("fHeight", ctypes.c_int32),
        ("fPixels", ctypes.c_void_p),
        ("fRowBytes", ctypes.c_size_t),
        ("_extra", ctypes.c_uint8 * 64),
    ]


_FAKE_VTABLE = (ctypes.c_void_p * 16)()


def _make_bitmap(bgra_pixels: bytes, width: int, height: int) -> _SkBitmap:
    if width <= 0 or height <= 0 or len(bgra_pixels) != width * height * 4:
        raise ValueError("BGRA buffer length must equal width * height * 4")

    pixel_buf = ctypes.create_string_buffer(bgra_pixels, len(bgra_pixels))
    pixels_addr = ctypes.addressof(pixel_buf)
    row_bytes = width * 4
    info = _SkImageInfo(
        fColorSpace=0,
        fColorType=_K_BGRA_8888,
        fAlphaType=_K_PREMUL,
        fWidth=width,
        fHeight=height,
    )
    pixmap = _SkPixmap(
        fPixels=pixels_addr,
        fRowBytes=row_bytes,
        fInfo=info,
    )
    pixel_ref = _FakeSkPixelRef(
        vtable_ptr=ctypes.addressof(_FAKE_VTABLE),
        refcount=1,
        fWidth=width,
        fHeight=height,
        fPixels=pixels_addr,
        fRowBytes=row_bytes,
    )
    bitmap = _SkBitmap(
        fPixelRef=ctypes.addressof(pixel_ref),
        fPixmap=pixmap,
        fFlags=0,
    )
    bitmap._prevent_gc = (pixel_buf, pixel_ref)
    return bitmap


_STUBS_SOURCE = PACKAGE_DIR / "chromium_stubs.c"
_STUBS_NAME = "_chromium_stubs.so"
_stubs_loaded = False


def _linux_stub_path() -> Path:
    # Cache compiled ABI repair by source, machine and OS. Never share it with
    # other OCR engines or with a different CPU architecture.
    key = hashlib.sha256(_STUBS_SOURCE.read_bytes() + b"\0" +
                         platform.machine().lower().encode() + b"\0linux-v1").hexdigest()[:20]
    return PACKAGE_DIR.parent.parent / ".ocr-runtimes" / "screenai" / "repair-cache" / key / _STUBS_NAME


def linux_stub_status() -> tuple[bool, str]:
    if platform.system() != "Linux":
        return True, "无需 Linux 符号修复"
    from adapters.screenai_adapter import _magic_matches
    stub = _linux_stub_path()
    if stub.is_file() and _magic_matches(stub):
        return True, "Linux 本地修复缓存可用"
    if shutil.which("cc") or shutil.which("gcc") or shutil.which("clang"):
        return True, "Linux 可离线构建修复缓存"
    return False, "Linux 缺少本地 C 编译器（cc/gcc/clang）及 ScreenAI 修复缓存；请先安装系统编译器。"


def _load_chromium_stubs() -> None:
    """Compile once into a project-local cache; no network or system writes."""
    global _stubs_loaded
    if _stubs_loaded:
        return
    from adapters.screenai_adapter import _magic_matches
    stub = _linux_stub_path()
    if not (stub.is_file() and _magic_matches(stub)):
        compiler = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        if not compiler:
            raise RuntimeError(linux_stub_status()[1])
        stub.parent.mkdir(parents=True, exist_ok=True)
        # Atomic publish also prevents another worker from loading a partial ELF.
        with tempfile.TemporaryDirectory(prefix="build-", dir=stub.parent) as temporary:
            candidate = Path(temporary) / _STUBS_NAME
            subprocess.run([compiler, "-shared", "-fPIC", "-O2", "-o", str(candidate), str(_STUBS_SOURCE)],
                           check=True, timeout=60, cwd=temporary)
            if not _magic_matches(candidate):
                raise RuntimeError("ScreenAI Linux 修复库架构不匹配")
            os.replace(candidate, stub)
    ctypes.CDLL(str(stub), mode=os.RTLD_LAZY | os.RTLD_GLOBAL)
    _stubs_loaded = True


class ScreenAINative:
    """Direct binding to InitOCRUsingCallback and PerformOCR."""

    def __init__(self, resource_dir: Path = RESOURCE_DIR):
        if platform.system() not in {"Linux", "Darwin", "Windows"} or ctypes.sizeof(ctypes.c_void_p) != 8:
            raise RuntimeError("ScreenAI requires a supported 64-bit native runtime.")
        self.resource_dir = Path(resource_dir).resolve()
        from adapters.screenai_adapter import _magic_matches
        self.library_path = next((self.resource_dir / name for name in ({"Windows": ("chrome_screen_ai.dll",), "Darwin": ("libchromescreenai.so", "libchromescreenai.dylib"), "Linux": ("libchromescreenai.so",)}[platform.system()]) if (self.resource_dir / name).is_file() and _magic_matches(self.resource_dir / name)), self.resource_dir / LIBRARY_NAME)
        if not self.library_path.is_file() or not _magic_matches(self.library_path):
            raise FileNotFoundError(self.library_path)

        self._file_cache: dict[str, bytes] = {}
        self._missing_files: set[str] = set()
        self._size_callback, self._content_callback = self._make_file_callbacks()

        if platform.system() == "Linux":
            _load_chromium_stubs()
        self._dll = ctypes.CDLL(str(self.library_path))
        self._bind_exports()

    def _make_file_callbacks(self):
        def read_resource(path_bytes: bytes | None) -> bytes:
            if not path_bytes:
                return b""
            relative = path_bytes.decode("utf-8", errors="replace").replace("\\", "/")
            if relative in self._file_cache:
                return self._file_cache[relative]
            path = (self.resource_dir / relative).resolve()
            try:
                path.relative_to(self.resource_dir)
            except ValueError:
                self._missing_files.add(relative)
                return b""
            try:
                data = path.read_bytes()
            except OSError:
                self._missing_files.add(relative)
                return b""
            self._file_cache[relative] = data
            return data

        @_GetFileSizeFn
        def get_size(path):
            return len(read_resource(path))

        @_GetFileContentFn
        def get_content(path, buffer_size, buffer):
            data = read_resource(path)
            size = min(len(data), int(buffer_size))
            if size and buffer:
                ctypes.memmove(buffer, data, size)

        return get_size, get_content

    def _bind_exports(self) -> None:
        dll = self._dll
        dll.GetLibraryVersion.argtypes = [
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        dll.GetLibraryVersion.restype = None
        dll.SetFileContentFunctions.argtypes = [
            _GetFileSizeFn,
            _GetFileContentFn,
        ]
        dll.SetFileContentFunctions.restype = None
        dll.InitOCRUsingCallback.argtypes = []
        dll.InitOCRUsingCallback.restype = ctypes.c_bool
        dll.SetOCRLightMode.argtypes = [ctypes.c_bool]
        dll.SetOCRLightMode.restype = None
        dll.GetMaxImageDimension.argtypes = []
        dll.GetMaxImageDimension.restype = ctypes.c_uint32
        dll.PerformOCR.argtypes = [
            ctypes.POINTER(_SkBitmap),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        dll.PerformOCR.restype = ctypes.c_void_p
        dll.FreeLibraryAllocatedCharArray.argtypes = [ctypes.c_void_p]
        dll.FreeLibraryAllocatedCharArray.restype = None

    @property
    def version(self) -> tuple[int, int]:
        major, minor = ctypes.c_uint32(), ctypes.c_uint32()
        self._dll.GetLibraryVersion(ctypes.byref(major), ctypes.byref(minor))
        return major.value, minor.value

    @property
    def max_image_dimension(self) -> int:
        return int(self._dll.GetMaxImageDimension())

    @property
    def missing_model_files(self) -> list[str]:
        return sorted(self._missing_files)

    def init_ocr(self) -> bool:
        self._dll.SetFileContentFunctions(self._size_callback, self._content_callback)
        return bool(self._dll.InitOCRUsingCallback())

    def set_light_mode(self, enabled: bool) -> None:
        self._dll.SetOCRLightMode(enabled)

    def perform_ocr_bgra(self, pixels: bytes, width: int, height: int) -> bytes:
        bitmap = _make_bitmap(pixels, width, height)
        output_length = ctypes.c_uint32(0)
        started = time.perf_counter()
        pointer = self._dll.PerformOCR(ctypes.byref(bitmap), ctypes.byref(output_length))
        self.last_performocr_seconds = time.perf_counter() - started
        if not pointer:
            raise RuntimeError("PerformOCR returned a null result.")
        try:
            return ctypes.string_at(pointer, output_length.value)
        finally:
            self._dll.FreeLibraryAllocatedCharArray(pointer)

    def perform_ocr_image(self, image: Any) -> tuple[bytes, tuple[int, int]]:
        from PIL import Image

        if not isinstance(image, Image.Image):
            raise TypeError("image must be a PIL.Image.Image")
        image = image.convert("RGB")
        width, height = image.size
        limit = self.max_image_dimension
        if max(width, height) > limit:
            scale = limit / max(width, height)
            image = image.resize(
                (max(1, int(width * scale)), max(1, int(height * scale))),
                Image.Resampling.LANCZOS,
            )
        width, height = image.size
        bgra = image.convert("RGBA").tobytes("raw", "BGRA")
        return self.perform_ocr_bgra(bgra, width, height), (width, height)
