"""Conservative, approval-only tonal suggestions for album photos."""

from PIL import Image, ImageEnhance, ImageOps, ImageStat


def suggest_effect(path: str) -> dict | None:
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail((256, 256))
        stats = ImageStat.Stat(image.convert("L"))

    mean_luminance = stats.mean[0]
    contrast = stats.stddev[0]
    if mean_luminance < 75:
        return {"kind": "brightness", "factor": 1.1, "label": "Brighten slightly"}
    if mean_luminance > 190:
        return {"kind": "brightness", "factor": 0.92, "label": "Darken slightly"}
    if contrast < 32:
        return {"kind": "contrast", "factor": 1.08, "label": "Add a little contrast"}
    return None


def apply_effect(image: Image.Image, effect: dict | None) -> Image.Image:
    if effect is None:
        return image
    kind = effect.get("kind")
    factor = effect.get("factor")
    if kind not in {"brightness", "contrast"}:
        raise ValueError(f"Unsupported photo effect: {kind!r}")
    if not isinstance(factor, (int, float)) or not 0.85 <= factor <= 1.15:
        raise ValueError("Photo effect factor must be between 0.85 and 1.15")
    enhancer = ImageEnhance.Brightness(image) if kind == "brightness" else ImageEnhance.Contrast(image)
    return enhancer.enhance(factor)
