"""Native-resolution transport of already isolated vertical body pixels.
No official mandatory white margin: use a minimal engineering border.
Hayai owns its patch grid; 48px AR owns rotation and resampling.
"""
from PIL import Image, ImageChops, ImageOps
HAYAI_NATIVE = 'hayai-naflex-native-v3'
MANGA_NATIVE = '48px-native-strip-v3'
NATIVE_PROFILES = frozenset((HAYAI_NATIVE, MANGA_NATIVE))

def native_column_canvas(image: Image.Image, profile: str) -> Image.Image:
    """Trim only exactly white exterior pixels; preserve all other pixels."""
    if profile not in NATIVE_PROFILES:
        raise ValueError(f'not a native strip profile: {profile}')
    with image.convert('RGB') as rgb, Image.new('RGB', rgb.size, 'white') as white:
        with ImageChops.difference(rgb, white) as delta:
            bounds = delta.getbbox()
        if bounds is None:
            return rgb.copy()
        with rgb.crop(bounds) as body:
            # Approximately one normalized pixel for 48px AR. No forced aspect
            # ratio. Hayai allocates patches dynamically, so avoid large margins.
            pad = max(1, round(body.width / 48)) if profile == MANGA_NATIVE else 1
            return ImageOps.expand(body, border=pad, fill=(255,255,255))
