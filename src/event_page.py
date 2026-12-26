"""Generate an optional title page for the exported album."""

from PIL import Image, ImageDraw, ImageFont, ImageOps

from layout_geometry import get_geometry
from style_stage import get_style


def _font(font_path: str | None, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if font_path:
        try:
            return ImageFont.truetype(font_path, size)
        except OSError:
            pass
    return ImageFont.load_default()


def _draw_centered(draw: ImageDraw.ImageDraw, canvas: Image.Image, text: str,
                   y: int, font, color) -> None:
    bounds = draw.textbbox((0, 0), text, font=font)
    x = (canvas.width - (bounds[2] - bounds[0])) / 2
    draw.text((x, y), text, fill=color, font=font)


def _fit_font(draw: ImageDraw.ImageDraw, text: str, font_path: str | None,
              max_width: int, max_size: int):
    for size in range(max_size, 23, -4):
        font = _font(font_path, size)
        if draw.textbbox((0, 0), text, font=font)[2] <= max_width:
            return font
    return _font(font_path, 22)


def render_opening_page(details: dict, photo_path: str, size: str,
                        orientation: str, style_name: str) -> Image.Image:
    geometry = get_geometry(size, orientation)
    style = get_style(style_name)
    canvas = Image.new("RGB", (geometry.canvas_w, geometry.canvas_h), style["background_color"])
    draw = ImageDraw.Draw(canvas)
    title_color = style["caption_color"]
    h, w = canvas.height, canvas.width

    title = details["function_name"]
    title_font = _fit_font(draw, title, style["caption_font"], round(w * 0.9), round(h * 0.07))
    _draw_centered(draw, canvas, title, round(h * 0.07), title_font, title_color)
    names = " & ".join(name for name in (details.get("bride_name", ""), details.get("groom_name", "")) if name)
    if names:
        names_font = _fit_font(draw, names, style["caption_font"], round(w * 0.9), round(h * 0.04))
        _draw_centered(draw, canvas, names, round(h * 0.18), names_font, title_color)

    with Image.open(photo_path) as source:
        photo = ImageOps.exif_transpose(source).convert("RGB")
        photo.thumbnail((round(w * 0.72), round(h * 0.48)), Image.LANCZOS)
    photo_x = (w - photo.width) // 2
    photo_y = round(h * 0.28) + (round(h * 0.48) - photo.height) // 2
    frame = round(h * 0.008)
    draw.rectangle(
        (photo_x - frame, photo_y - frame, photo_x + photo.width + frame, photo_y + photo.height + frame),
        fill=style["mat_color"] or (255, 255, 255),
    )
    canvas.paste(photo, (photo_x, photo_y))

    details_lines = [
        value for value in (
            details.get("venue", ""),
            " · ".join(value for value in (details.get("event_date", ""), details.get("event_time", "")) if value),
        ) if value
    ]
    font = _fit_font(
        draw, max(details_lines, key=len, default=""), style["caption_font"],
        round(w * 0.9), round(h * 0.026),
    )
    line_y = round(h * 0.82)
    for line in details_lines:
        _draw_centered(draw, canvas, line, line_y, font, title_color)
        line_y += round(h * 0.045)
    return canvas
