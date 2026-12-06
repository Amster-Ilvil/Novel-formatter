from __future__ import annotations

"""Per-engine OCR transport profiles.

Geometry is shared across engines; final recognizer input is not.  This module
contains only stable capability/transport facts so GUI, cache and adapters can
agree without hard-coding engine names in several places.
"""

import os
from dataclasses import dataclass, replace
from core.model_native_column_input import HAYAI_NATIVE, MANGA_NATIVE


@dataclass(frozen=True, slots=True)
class OcrEngineProfile:
    engine_id: str
    transport_profile: str
    input_role: str
    viewport_mode: str
    resource_class: str
    pad_x_ratio: float = 0.50
    pad_y_ratio: float = 0.30
    min_pad_x: int = 12
    min_pad_y: int = 10
    short_block_max_columns: int = 2
    min_canvas_width_ratio: float = 0.0
    min_canvas_height_ratio: float = 0.0
    notes: str = ""


# input_role describes the engine-native transport preference.  The role-based
# scheduler may still place an engine in column/page/sentence/review, but the
# final recognizer pixels remain engine-specific rather than slot-specific.
_PROFILES: dict[str, OcrEngineProfile] = {
    "screen_ai": OcrEngineProfile("screen_ai", "screenai-native-context-v1", "column", "context", "cpu_model",
        0.75, 0.55, 20, 24, notes="Local ScreenAI native geometry; opt-in, no automatic Ruby removal."),
    "ndlocr_lite": OcrEngineProfile(
        "ndlocr_lite", "ndl-page-projection-v1", "page", "context", "onnx_model",
        0.60, 0.35, 14, 10,
        notes="Native whole-page OCR; shared geometry is used for projection/fallback only.",
    ),
    "apple_vision": OcrEngineProfile(
        "apple_vision", "apple-vision-context-v1", "column", "context", "native_vision",
        0.85, 0.50, 18, 14,
        notes="Native pixels with generous paper context; avoids narrow manual-crop regression.",
    ),
    "windows_snipping_ocr": OcrEngineProfile(
        "windows_snipping_ocr", "windows-oneocr-context-v2", "column", "context", "cpu_model",
        # OneOCR is unusually sensitive to punctuation close to the vertical
        # edge of a compact input.  A 12 px top/bottom margin caused a real
        # opening Japanese quote to disappear even though the glyph was present
        # in the crop.  Native-pixel tests on the same column recover it with a
        # 56 px vertical paper margin.  Scale that margin with the body-column
        # width for higher-resolution scans; horizontal padding remains modest.
        0.70, 1.40, 16, 56,
        notes=(
            "Windows Snipping Tool OneOCR using the installed system model and "
            "native pixels; generous vertical paper context protects edge punctuation."
        ),
    ),
    "macocr": OcrEngineProfile(
        "macocr", "apple-vision-context-v1", "column", "context", "native_vision",
        0.85, 0.50, 18, 14,
    ),
    "mac_ocr": OcrEngineProfile(
        "mac_ocr", "apple-vision-context-v1", "column", "context", "native_vision",
        0.85, 0.50, 18, 14,
    ),
    "macos_ocr": OcrEngineProfile(
        "macos_ocr", "apple-vision-context-v1", "column", "context", "native_vision",
        0.85, 0.50, 18, 14,
    ),
    "gemini_ocr": OcrEngineProfile(
        "gemini_ocr", "gemini-anchored-column-v1", "column", "context", "remote_model",
        0.70, 0.40, 16, 12,
        notes="Gemini reads only locally detected and masked physical columns; no page scan.",
    ),
    "hayai_ocr": OcrEngineProfile(
        "hayai_ocr", HAYAI_NATIVE, "column", "compact", "mps_model",
        0.36, 0.22, 10, 8,
        min_canvas_width_ratio=1.85, min_canvas_height_ratio=4.50,
        notes="Tight isolated ink plus blank paper context; never reintroduce neighbouring glyphs.",
    ),
    "manga_48px": OcrEngineProfile(
        "manga_48px", MANGA_NATIVE, "column", "line", "mps_model",
        0.24, 0.16, 8, 6,
        min_canvas_height_ratio=3.50,
        notes="Tight source column with blank end-context; recognizer performs rotate/48px normalization.",
    ),
    "paddle_ocr": OcrEngineProfile(
        "paddle_ocr", "paddle-context-v1", "column", "context", "onnx_model",
        0.70, 0.40, 16, 12,
    ),
}

_DEFAULT = OcrEngineProfile(
    "unknown", "generic-context-v1", "column", "context", "cpu_model",
    0.60, 0.35, 14, 10,
)


_LEGACY_NATIVE_IDS = {"hayai_ocr": "hayai-tight-native-v2", "manga_48px": "48px-line-native-v2"}


def get_ocr_engine_profile(engine_id: str) -> OcrEngineProfile:
    key = str(engine_id or "").strip().lower()
    # The real-book A/B test found a possible Hayai omission on a normal column.
    # Keep the validated previous default until the candidate clears wider tests.
    if key in _LEGACY_NATIVE_IDS and os.environ.get("NOVEL_FORMATTER_MODEL_NATIVE_INPUT", "0") != "1":
        return replace(_PROFILES[key], transport_profile=_LEGACY_NATIVE_IDS[key])
    return _PROFILES.get(key, OcrEngineProfile(
        key or _DEFAULT.engine_id,
        _DEFAULT.transport_profile,
        _DEFAULT.input_role,
        _DEFAULT.viewport_mode,
        _DEFAULT.resource_class,
        _DEFAULT.pad_x_ratio,
        _DEFAULT.pad_y_ratio,
        _DEFAULT.min_pad_x,
        _DEFAULT.min_pad_y,
        _DEFAULT.short_block_max_columns,
        _DEFAULT.min_canvas_width_ratio,
        _DEFAULT.min_canvas_height_ratio,
        _DEFAULT.notes,
    ))



def get_ocr_transport_profile(transport_profile: str) -> OcrEngineProfile | None:
    key = str(transport_profile or "").strip()
    if not key:
        return None
    # Historical review/cache descriptors remain reconstructible.
    legacy = {"hayai-tight-native-v2": "hayai_ocr", "48px-line-native-v2": "manga_48px"}
    if key in legacy:
        return replace(_PROFILES[legacy[key]], transport_profile=key)
    seen: set[str] = set()
    for profile in _PROFILES.values():
        if profile.transport_profile in seen:
            continue
        seen.add(profile.transport_profile)
        if profile.transport_profile == key:
            return profile
    return None

def preferred_input_role(engine_id: str) -> str:
    return get_ocr_engine_profile(engine_id).input_role


def transport_profile_id(engine_id: str) -> str:
    return get_ocr_engine_profile(engine_id).transport_profile


def resource_class(engine_id: str) -> str:
    return get_ocr_engine_profile(engine_id).resource_class
