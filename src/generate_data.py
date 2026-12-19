"""Generate a clean, zero-PII synthetic KYC document quality dataset.

Creates 500 base mock ID cards, splits them 70% train / 15% val / 15% test
BEFORE applying class transforms (zero data leakage), and produces 5 balanced
classes per split under ``data/{train,val,test}/{valid,blur,glare,cropped,rotated}``.

Also saves:
- ``data/dataset_summary.json``: exact class counts per split and metadata
- ``artifacts/sample_grid.png``: 1 example of each class side-by-side
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont

CLASSES: Tuple[str, ...] = ("valid", "blur", "glare", "cropped", "rotated")
SPLITS: Tuple[str, ...] = ("train", "val", "test")

# Output frame size (4:3, similar to typical KYC camera capture)
FRAME_W = 640
FRAME_H = 480

# Standard ID-1 / CR80-like card proportions
CARD_W = 520
CARD_H = 328

# Strictly fictional, zero-PII placeholder values
ISSUER_TITLES: Tuple[str, ...] = (
    "DEMO REPUBLIC",
    "MOCK NATIONAL ID",
    "SAMPLE IDENTITY",
    "SYNTHETIC ID CARD",
    "TEST CITIZEN PASS",
    "EXAMPLE VERIFY ID",
)

SUBTITLES: Tuple[str, ...] = (
    "SPECIMEN - NO REAL DATA",
    "SYNTHETIC TEST DOCUMENT",
    "DEMO IDENTIFICATION",
    "NON-OFFICIAL SAMPLE",
)

DUMMY_NAMES: Tuple[str, ...] = (
    "DEMO USER",
    "SAMPLE HOLDER",
    "TEST APPLICANT",
    "MOCK CITIZEN",
    "DEMO PERSON",
    "SAMPLE USER",
    "SYNTHETIC USER",
    "PLACEHOLDER ID",
)

DUMMY_ID_PREFIXES: Tuple[str, ...] = ("XXXX", "DEMO", "MOCK", "TEST", "SMPL")

DUMMY_CATEGORIES: Tuple[str, ...] = (
    "SAMPLE",
    "DEMO-A",
    "MOCK-1",
    "TEST-B",
)

# Card surface base tints (soft, realistic paper/PVC tones)
CARD_TINTS: Tuple[Tuple[int, int, int], ...] = (
    (232, 240, 248),  # cool ice blue
    (242, 244, 246),  # light slate
    (232, 245, 240),  # pale mint
    (248, 244, 234),  # warm ivory
    (239, 236, 248),  # soft lavender
    (234, 243, 246),  # misty teal
    (247, 239, 236),  # pale blush/sand
    (240, 245, 232),  # light sage
)

# Header accent palettes (header_bg, secondary_accent)
HEADER_PALETTES: Tuple[Tuple[Tuple[int, int, int], Tuple[int, int, int]], ...] = (
    ((22, 56, 99), (58, 134, 204)),     # navy / cobalt
    ((20, 83, 75), (46, 158, 140)),     # deep teal / seafoam
    ((46, 52, 64), (94, 129, 172)),     # charcoal / slate blue
    ((88, 38, 63), (168, 76, 112)),     # burgundy / rose
    ((48, 62, 112), (104, 124, 198)),   # indigo / periwinkle
    ((62, 74, 48), (118, 148, 84)),     # olive / moss
)

# Dark / neutral tabletop backgrounds
BACKGROUNDS: Tuple[Tuple[int, int, int], ...] = (
    (28, 32, 38),
    (38, 42, 48),
    (48, 52, 58),
    (62, 60, 56),
    (76, 78, 82),
    (96, 94, 90),
    (124, 122, 118),
    (156, 158, 162),
    (205, 206, 208),
)


def _load_font(candidates: Sequence[str], size: int) -> ImageFont.ImageFont:
    """Load the first available TrueType font, falling back to Pillow's default."""
    win_fonts = Path("C:/Windows/Fonts")
    linux_fonts = Path("/usr/share/fonts")
    for name in candidates:
        for base in (Path("."), win_fonts, linux_fonts / "truetype" / "dejavu"):
            font_path = base / name
            if font_path.exists():
                try:
                    return ImageFont.truetype(str(font_path), size=size)
                except OSError:
                    continue
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def get_fonts() -> Dict[str, ImageFont.ImageFont]:
    """Load a cohesive set of sans-serif and monospace fonts."""
    sans_bold = ("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf")
    sans_reg = ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf")
    mono_bold = ("consolab.ttf", "courbd.ttf", "DejaVuSansMono-Bold.ttf")
    mono_reg = ("consola.ttf", "cour.ttf", "DejaVuSansMono.ttf")
    return {
        "title": _load_font(sans_bold, 21),
        "subtitle": _load_font(sans_reg, 11),
        "badge": _load_font(sans_bold, 11),
        "label": _load_font(sans_bold, 11),
        "value": _load_font(sans_bold, 16),
        "small": _load_font(sans_reg, 12),
        "mrz": _load_font(mono_bold, 14),
        "chip": _load_font(mono_reg, 10),
        "grid_title": _load_font(sans_bold, 28),
        "grid_sub": _load_font(sans_reg, 15),
        "grid_label": _load_font(sans_bold, 17),
    }


def _mix_color(
    c1: Tuple[int, int, int], c2: Tuple[int, int, int], t: float
) -> Tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    return (
        int(round(c1[0] * (1.0 - t) + c2[0] * t)),
        int(round(c1[1] * (1.0 - t) + c2[1] * t)),
        int(round(c1[2] * (1.0 - t) + c2[2] * t)),
    )


def _draw_background_pattern(
    draw: ImageDraw.ImageDraw,
    w: int,
    h: int,
    accent: Tuple[int, int, int],
    tint: Tuple[int, int, int],
    pattern_type: int,
) -> None:
    """Draw a subtle security-style background pattern on the card."""
    line_color = _mix_color(tint, accent, 0.14)
    if pattern_type == 0:
        # Subtle wavy guilloche lines
        for y0 in range(52, h - 50, 14):
            pts = [
                (x, y0 + math.sin((x + y0 * 1.3) * 0.035) * 4.5)
                for x in range(0, w + 16, 16)
            ]
            draw.line(pts, fill=line_color, width=1)
    elif pattern_type == 1:
        # Fine diagonal hatching
        for x0 in range(-h, w + h, 18):
            draw.line([(x0, 48), (x0 + h, h)], fill=line_color, width=1)
    else:
        # Concentric security arcs anchored on the right
        cx, cy = int(w * 0.84), int(h * 0.48)
        for r in range(28, 300, 18):
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=line_color, width=1)


def _draw_placeholder_photo(
    card: Image.Image,
    box: Tuple[int, int, int, int],
    accent: Tuple[int, int, int],
    tint: Tuple[int, int, int],
    rng: random.Random,
) -> None:
    """Draw an abstract silhouette placeholder portrait (zero real faces/PII)."""
    x0, y0, x1, y1 = box
    pw, ph = x1 - x0, y1 - y0
    photo = Image.new("RGB", (pw, ph), _mix_color(tint, accent, 0.16))
    pdraw = ImageDraw.Draw(photo)

    # Soft vertical gradient backdrop
    top_col = _mix_color((225, 232, 240), accent, 0.15)
    bot_col = _mix_color((200, 210, 222), accent, 0.28)
    for y in range(ph):
        pdraw.line([(0, y), (pw, y)], fill=_mix_color(top_col, bot_col, y / max(1, ph - 1)))

    # Silhouette avatar
    sil_col = _mix_color(accent, (40, 48, 60), rng.uniform(0.15, 0.55))
    hi_col = _mix_color(sil_col, (255, 255, 255), 0.18)
    cx = pw // 2
    head_r = int(pw * 0.22)
    head_cy = int(ph * 0.38)

    # Shoulders
    sh_w = int(pw * 0.78)
    sh_h = int(ph * 0.54)
    pdraw.ellipse(
        (cx - sh_w // 2, int(ph * 0.60), cx + sh_w // 2, int(ph * 0.60) + sh_h),
        fill=sil_col,
    )
    # Collar notch
    pdraw.polygon(
        [(cx - 12, int(ph * 0.61)), (cx + 12, int(ph * 0.61)), (cx, int(ph * 0.76))],
        fill=_mix_color(top_col, (255, 255, 255), 0.35),
    )
    # Head
    pdraw.ellipse(
        (cx - head_r, head_cy - head_r, cx + head_r, head_cy + head_r),
        fill=sil_col,
    )
    # Subtle highlight arc on head
    pdraw.ellipse(
        (cx - head_r + 6, head_cy - head_r + 5, cx + 2, head_cy + 1),
        fill=hi_col,
    )

    # Subtle framing corner ticks
    tick_col = (255, 255, 255)
    t = 10
    for (tx, ty, dx, dy) in (
        (6, 6, 1, 1),
        (pw - 7, 6, -1, 1),
        (6, ph - 7, 1, -1),
        (pw - 7, ph - 7, -1, -1),
    ):
        pdraw.line([(tx, ty), (tx + dx * t, ty)], fill=tick_col, width=2)
        pdraw.line([(tx, ty), (tx, ty + dy * t)], fill=tick_col, width=2)

    card.paste(photo, (x0, y0))
    cdraw = ImageDraw.Draw(card)
    cdraw.rectangle(box, outline=_mix_color(accent, (30, 35, 45), 0.4), width=2)


def _draw_barcode(
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    rng: random.Random,
    dark_col: Tuple[int, int, int],
) -> None:
    """Draw a mock 1D barcode strip."""
    x0, y0, x1, y1 = box
    draw.rectangle(box, fill=(255, 255, 255), outline=(210, 214, 220), width=1)
    x = x0 + 12
    bar_y0 = y0 + 8
    bar_y1 = y1 - 8
    # Guard bars
    for _ in range(2):
        draw.rectangle((x, bar_y0, x + 2, bar_y1), fill=dark_col)
        x += 5
    while x < x1 - 24:
        bar_w = rng.choice((2, 2, 3, 4, 6))
        gap_w = rng.choice((2, 3, 4, 5))
        if x + bar_w < x1 - 22:
            draw.rectangle((x, bar_y0, x + bar_w - 1, bar_y1), fill=dark_col)
        x += bar_w + gap_w
    # End guard bars
    for _ in range(2):
        if x + 2 < x1 - 8:
            draw.rectangle((x, bar_y0, x + 2, bar_y1), fill=dark_col)
        x += 5


def _draw_mrz(
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    fonts: Dict[str, ImageFont.ImageFont],
    prefix: str,
    digits: str,
) -> None:
    """Draw a mock 2-line OCR-style MRZ strip with zero real PII."""
    x0, y0, x1, y1 = box
    draw.rectangle(box, fill=(249, 250, 252), outline=(210, 215, 222), width=1)
    line1 = f"ID{prefix}<<<<DEMO<<USER<<<<<<<<<<<<<<<<"[:38]
    line2 = f"{prefix}{digits}<0XXX0000000<0000000<<<<<<0"[:38]
    draw.text((x0 + 14, y0 + 7), line1, fill=(32, 38, 46), font=fonts["mrz"])
    draw.text((x0 + 14, y0 + 27), line2, fill=(32, 38, 46), font=fonts["mrz"])


def _draw_chip_and_seal(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    accent: Tuple[int, int, int],
    include_chip: bool,
) -> None:
    """Draw a metallic mock chip or holographic seal graphic."""
    if include_chip:
        chip_box = (x, y, x + 46, y + 34)
        draw.rounded_rectangle(chip_box, radius=5, fill=(214, 188, 122), outline=(148, 122, 64), width=2)
        draw.line([(x + 15, y), (x + 15, y + 34)], fill=(148, 122, 64), width=1)
        draw.line([(x + 31, y), (x + 31, y + 34)], fill=(148, 122, 64), width=1)
        draw.line([(x, y + 17), (x + 46, y + 17)], fill=(148, 122, 64), width=1)
        draw.rounded_rectangle((x + 17, y + 10, x + 29, y + 24), radius=3, outline=(148, 122, 64), width=1)
    else:
        cx, cy, r = x + 22, y + 20, 19
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=_mix_color(accent, (210, 235, 240), 0.65), outline=accent, width=2)
        draw.ellipse((cx - r + 5, cy - r + 5, cx + r - 5, cy + r - 5), outline=(255, 255, 255), width=1)
        draw.polygon(
            [(cx, cy - 8), (cx + 7, cy), (cx, cy + 8), (cx - 7, cy)],
            outline=accent,
            fill=_mix_color(accent, (255, 255, 255), 0.35),
        )


def generate_base_card(rng: random.Random, fonts: Dict[str, ImageFont.ImageFont]) -> Image.Image:
    """Render a single realistic mock ID card image (RGBA with rounded corners)."""
    w, h = CARD_W, CARD_H
    tint_base = rng.choice(CARD_TINTS)
    # Slight per-card color jitter for diversity
    tint = tuple(
        max(200, min(252, c + rng.randint(-6, 6))) for c in tint_base
    )
    header_col, accent_col = rng.choice(HEADER_PALETTES)
    text_dark = (26, 32, 42)
    text_muted = _mix_color(header_col, (90, 98, 110), 0.55)

    card = Image.new("RGB", (w, h), tint)
    draw = ImageDraw.Draw(card)

    # Subtle security background pattern
    _draw_background_pattern(draw, w, h, accent_col, tint, rng.randint(0, 2))

    # Top header bar
    header_h = 62
    draw.rectangle((0, 0, w, header_h), fill=header_col)
    draw.rectangle((0, header_h - 5, w, header_h), fill=accent_col)

    # Small geometric emblem in header
    ex, ey, er = 36, 29, 16
    draw.ellipse((ex - er, ey - er, ex + er, ey + er), fill=accent_col, outline=(255, 255, 255), width=2)
    draw.polygon(
        [(ex, ey - 9), (ex + 8, ey + 6), (ex - 8, ey + 6)],
        fill=(255, 255, 255),
    )

    # Header titles (zero PII)
    title = rng.choice(ISSUER_TITLES)
    subtitle = rng.choice(SUBTITLES)
    draw.text((64, 11), title, fill=(255, 255, 255), font=fonts["title"])
    draw.text((65, 38), subtitle, fill=(215, 228, 244), font=fonts["subtitle"])

    # Corner specimen pill
    pill_w, pill_h = 92, 24
    px0, py0 = w - pill_w - 18, 17
    draw.rounded_rectangle(
        (px0, py0, px0 + pill_w, py0 + pill_h),
        radius=12,
        fill=_mix_color(header_col, (255, 255, 255), 0.16),
        outline=(230, 238, 248),
        width=1,
    )
    draw.text((px0 + 17, py0 + 5), "SPECIMEN", fill=(255, 255, 255), font=fonts["badge"])

    # Layout variant: photo on left (common) or right (variety)
    photo_on_left = rng.random() < 0.72
    photo_w, photo_h = 122, 152
    photo_y = header_h + 22
    if photo_on_left:
        photo_box = (24, photo_y, 24 + photo_w, photo_y + photo_h)
        fields_x = 24 + photo_w + 26
        badge_x = w - 72
    else:
        photo_box = (w - 24 - photo_w, photo_y, w - 24, photo_y + photo_h)
        fields_x = 28
        badge_x = photo_box[0] - 68

    _draw_placeholder_photo(card, photo_box, accent_col, tint, rng)
    draw = ImageDraw.Draw(card)

    # Mock chip / holographic seal
    _draw_chip_and_seal(draw, badge_x, photo_y + 4, accent_col, include_chip=rng.random() < 0.55)

    # Strictly dummy text fields (no real names, numbers, or dates)
    name = rng.choice(DUMMY_NAMES)
    prefix = rng.choice(DUMMY_ID_PREFIXES)
    digits = f"{rng.randint(0, 9999):04d}" if rng.random() < 0.5 else "0000"
    doc_id = f"{prefix}-{digits}"
    category = rng.choice(DUMMY_CATEGORIES)

    fields = [
        ("NAME", name, True),
        ("ID NUMBER", doc_id, True),
        ("DOB", "XX/XX/XXXX", False),
        ("EXPIRY", "XX/XX/XXXX", False),
        ("CLASS", category, False),
    ]

    fy = photo_y + 2
    for label, value, bold_large in fields[:2]:
        draw.text((fields_x, fy), label, fill=text_muted, font=fonts["label"])
        draw.text((fields_x, fy + 13), value, fill=text_dark, font=fonts["value"])
        fy += 41

    # Compact two-column lower row
    col2_x = fields_x + 126
    draw.text((fields_x, fy), "DOB", fill=text_muted, font=fonts["label"])
    draw.text((fields_x, fy + 13), "XX/XX/XXXX", fill=text_dark, font=fonts["small"])
    draw.text((col2_x, fy), "EXPIRY", fill=text_muted, font=fonts["label"])
    draw.text((col2_x, fy + 13), "XX/XX/XXXX", fill=text_dark, font=fonts["small"])
    fy += 36

    draw.text((fields_x, fy), "TYPE", fill=text_muted, font=fonts["label"])
    draw.text((fields_x, fy + 13), f"MOCK / {category}", fill=text_dark, font=fonts["small"])
    draw.text((col2_x, fy), "ISSUED", fill=text_muted, font=fonts["label"])
    draw.text((col2_x, fy + 13), "DEMO OFFICE", fill=text_dark, font=fonts["small"])

    # Faint signature line under photo
    sig_x0, sig_y = photo_box[0] + 6, photo_box[3] + 15
    draw.line([(sig_x0, sig_y), (photo_box[2] - 6, sig_y)], fill=(140, 148, 158), width=1)
    # Tiny stylized loop representing a mock signature
    pts = [
        (sig_x0 + 8 + i * 7, sig_y - 5 - math.sin(i * 1.15) * 4.5 - (i % 2) * 1.5)
        for i in range(13)
    ]
    draw.line(pts, fill=_mix_color(header_col, (50, 55, 65), 0.35), width=2)

    # Bottom strip: alternating MRZ strip or mock 1D barcode
    strip_box = (20, h - 66, w - 20, h - 16)
    if rng.random() < 0.55:
        _draw_mrz(draw, strip_box, fonts, prefix, digits)
    else:
        _draw_barcode(draw, strip_box, rng, (24, 28, 34))

    # Crisp outer card border and subtle inner line
    draw.rounded_rectangle((0, 0, w - 1, h - 1), radius=18, outline=_mix_color(header_col, (60, 68, 78), 0.45), width=3)
    draw.rounded_rectangle((6, 6, w - 7, h - 7), radius=13, outline=_mix_color(accent_col, tint, 0.55), width=1)

    # Apply rounded-corner alpha mask
    mask = Image.new("L", (w, h), 0)
    mdraw = ImageDraw.Draw(mask)
    mdraw.rounded_rectangle((0, 0, w - 1, h - 1), radius=18, fill=255)
    card_rgba = card.convert("RGBA")
    card_rgba.putalpha(mask)
    return card_rgba


def make_background(
    rng: random.Random,
    w: int = FRAME_W,
    h: int = FRAME_H,
    base_color: Tuple[int, int, int] | None = None,
) -> Image.Image:
    """Create a realistic dark/neutral tabletop background with faint grain."""
    if base_color is None:
        c = rng.choice(BACKGROUNDS)
        base_color = tuple(max(12, min(230, ch + rng.randint(-8, 8))) for ch in c)
    bg = np.full((h, w, 3), base_color, dtype=np.float32)

    # Soft vignette so the frame feels photographed
    yy, xx = np.mgrid[0:h, 0:w]
    nx = (xx - w / 2.0) / (w / 2.0)
    ny = (yy - h / 2.0) / (h / 2.0)
    vig = 1.0 - 0.14 * np.clip(nx * nx + ny * ny, 0.0, 1.5)
    bg *= vig[:, :, None]

    # Subtle sensor/surface noise
    noise = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0.0, 2.2, (h, w, 3))
    bg = np.clip(bg + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(bg, mode="RGB")


def place_card_on_canvas(
    card_rgba: Image.Image,
    bg_rgb: Image.Image,
    center: Tuple[int, int] | None = None,
    shadow: bool = True,
) -> Image.Image:
    """Composite a rounded RGBA card onto an RGB background with a subtle drop shadow."""
    canvas = bg_rgb.convert("RGBA")
    cw, ch = card_rgba.size
    bw, bh = canvas.size
    cx, cy = center if center is not None else (bw // 2, bh // 2)
    px = cx - cw // 2
    py = cy - ch // 2

    if shadow:
        shadow_layer = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
        sdraw = ImageDraw.Draw(shadow_layer)
        # Layered soft shadow
        for pad, alpha in ((10, 22), (6, 36), (2, 48)):
            sdraw.rounded_rectangle(
                (px - pad + 4, py - pad + 6, px + cw + pad + 4, py + ch + pad + 6),
                radius=20,
                fill=(0, 0, 0, alpha),
            )
        shadow_arr = np.array(shadow_layer)
        shadow_arr[:, :, 3] = cv2.GaussianBlur(shadow_arr[:, :, 3], (17, 17), 5.0)
        canvas = Image.alpha_composite(canvas, Image.fromarray(shadow_arr, mode="RGBA"))

    canvas.alpha_composite(card_rgba, (px, py))
    return canvas.convert("RGB")


def _apply_slight_variation(img: Image.Image, rng: random.Random) -> Image.Image:
    """Apply subtle realistic brightness/contrast/JPEG compression variation."""
    out = ImageEnhance.Brightness(img).enhance(rng.uniform(0.92, 1.08))
    out = ImageEnhance.Contrast(out).enhance(rng.uniform(0.95, 1.06))
    # Simulate realistic JPEG compression pass
    arr = cv2.cvtColor(np.array(out), cv2.COLOR_RGB2BGR)
    quality = rng.randint(84, 96)
    ok, enc = cv2.imencode(".jpg", arr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if ok:
        dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        out = Image.fromarray(cv2.cvtColor(dec, cv2.COLOR_BGR2RGB))
    return out


def transform_valid(
    card_rgba: Image.Image,
    bg_color: Tuple[int, int, int],
    rng: random.Random,
) -> Image.Image:
    """Valid card: slight offset, gentle brightness/compression variation only."""
    bg = make_background(rng, FRAME_W, FRAME_H, bg_color)
    scale = rng.uniform(0.94, 1.04)
    nw, nh = int(round(card_rgba.width * scale)), int(round(card_rgba.height * scale))
    scaled = card_rgba.resize((nw, nh), Image.Resampling.LANCZOS)
    cx = FRAME_W // 2 + rng.randint(-14, 14)
    cy = FRAME_H // 2 + rng.randint(-12, 12)
    img = place_card_on_canvas(scaled, bg, center=(cx, cy))
    return _apply_slight_variation(img, rng)


def transform_blur(
    card_rgba: Image.Image,
    bg_color: Tuple[int, int, int],
    rng: random.Random,
) -> Image.Image:
    """Blur: random Gaussian blur or directional motion blur."""
    base = transform_valid(card_rgba, bg_color, rng)
    bgr = cv2.cvtColor(np.array(base), cv2.COLOR_RGB2BGR)

    if rng.random() < 0.5:
        # Gaussian blur
        ksize = rng.choice((9, 11, 13, 15, 17, 19))
        sigma = rng.uniform(2.5, 5.5)
        blurred = cv2.GaussianBlur(bgr, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)
    else:
        # Directional motion blur
        ksize = rng.choice((13, 17, 21, 25, 29))
        angle = rng.uniform(0.0, 180.0)
        kernel = np.zeros((ksize, ksize), dtype=np.float32)
        kernel[ksize // 2, :] = 1.0
        rot = cv2.getRotationMatrix2D((ksize / 2 - 0.5, ksize / 2 - 0.5), angle, 1.0)
        kernel = cv2.warpAffine(kernel, rot, (ksize, ksize))
        s = float(kernel.sum())
        if s > 0:
            kernel /= s
        blurred = cv2.filter2D(bgr, -1, kernel)

    return Image.fromarray(cv2.cvtColor(blurred, cv2.COLOR_BGR2RGB))


def transform_glare(
    card_rgba: Image.Image,
    bg_color: Tuple[int, int, int],
    rng: random.Random,
) -> Image.Image:
    """Glare: bright white/warm-yellow radial specular highlight ellipses."""
    base = transform_valid(card_rgba, bg_color, rng)
    arr = np.array(base, dtype=np.float32)
    h, w, _ = arr.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Card region bounds so glare clearly hits the document itself
    x_min, x_max = (FRAME_W - CARD_W) // 2 + 45, (FRAME_W + CARD_W) // 2 - 45
    y_min, y_max = (FRAME_H - CARD_H) // 2 + 35, (FRAME_H + CARD_H) // 2 - 35

    n_spots = rng.randint(1, 3)
    overlay = np.zeros_like(arr)
    for i in range(n_spots):
        cx = rng.uniform(x_min, x_max)
        cy = rng.uniform(y_min, y_max)
        # Main specular ellipse larger; secondary spots smaller
        rx = rng.uniform(70, 145) if i == 0 else rng.uniform(40, 88)
        ry = rng.uniform(38, 82) if i == 0 else rng.uniform(22, 55)
        theta = math.radians(rng.uniform(-45, 45))
        cos_t, sin_t = math.cos(theta), math.sin(theta)

        dx = xx - cx
        dy = yy - cy
        u = (dx * cos_t + dy * sin_t) / rx
        v = (-dx * sin_t + dy * cos_t) / ry
        dist2 = u * u + v * v

        # Smooth core + wide soft bloom
        core = np.exp(-dist2 * 2.2)
        bloom = np.exp(-dist2 * 0.55) * 0.45
        intensity = np.clip(core * rng.uniform(0.88, 1.0) + bloom, 0.0, 1.0)

        # Bright white or warm yellow-white specular tint
        if rng.random() < 0.65:
            color = np.array([255.0, 255.0, 248.0], dtype=np.float32)
        else:
            color = np.array([255.0, 246.0, 198.0], dtype=np.float32)

        overlay = np.maximum(overlay, intensity[:, :, None] * color[None, None, :])

    # Screen-like additive blend so underlying text washes out realistically
    strength = np.max(overlay, axis=2, keepdims=True) / 255.0
    blended = arr * (1.0 - 0.85 * strength) + overlay * 0.98
    blended = np.clip(blended, 0, 255).astype(np.uint8)
    return Image.fromarray(blended, mode="RGB")


def transform_cropped(
    card_rgba: Image.Image,
    bg_color: Tuple[int, int, int],
    rng: random.Random,
) -> Image.Image:
    """Cropped: cut off 18%–35% of one side or corner of the card."""
    bg = make_background(rng, FRAME_W, FRAME_H, bg_color)
    cw, ch = card_rgba.size
    frac = rng.uniform(0.18, 0.35)
    mode = rng.choice(
        ("left", "right", "top", "bottom", "top_left", "top_right", "bottom_left", "bottom_right")
    )

    cut_x = int(round(cw * frac))
    cut_y = int(round(ch * frac))

    # Position the card so 18%–35% genuinely extends past the frame border
    cx = FRAME_W // 2
    cy = FRAME_H // 2
    if mode == "left":
        px, py = -cut_x, (FRAME_H - ch) // 2 + rng.randint(-12, 12)
    elif mode == "right":
        px, py = FRAME_W - cw + cut_x, (FRAME_H - ch) // 2 + rng.randint(-12, 12)
    elif mode == "top":
        px, py = (FRAME_W - cw) // 2 + rng.randint(-16, 16), -cut_y
    elif mode == "bottom":
        px, py = (FRAME_W - cw) // 2 + rng.randint(-16, 16), FRAME_H - ch + cut_y
    elif mode == "top_left":
        px, py = -cut_x, -cut_y
    elif mode == "top_right":
        px, py = FRAME_W - cw + cut_x, -cut_y
    elif mode == "bottom_left":
        px, py = -cut_x, FRAME_H - ch + cut_y
    else:  # bottom_right
        px, py = FRAME_W - cw + cut_x, FRAME_H - ch + cut_y

    # Composite with clip at frame boundaries
    canvas = bg.convert("RGBA")
    shadow_layer = Image.new("RGBA", (FRAME_W, FRAME_H), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shadow_layer)
    sdraw.rounded_rectangle(
        (px + 2, py + 4, px + cw + 6, py + ch + 8),
        radius=20,
        fill=(0, 0, 0, 95),
    )
    sarr = np.array(shadow_layer)
    sarr[:, :, 3] = cv2.GaussianBlur(sarr[:, :, 3], (17, 17), 5.0)
    canvas = Image.alpha_composite(canvas, Image.fromarray(sarr, mode="RGBA"))

    # Paste card using alpha channel so out-of-frame pixels clip cleanly
    temp = Image.new("RGBA", (FRAME_W, FRAME_H), (0, 0, 0, 0))
    temp.paste(card_rgba, (px, py))
    canvas = Image.alpha_composite(canvas, temp)
    return _apply_slight_variation(canvas.convert("RGB"), rng)


def transform_rotated(
    card_rgba: Image.Image,
    bg_color: Tuple[int, int, int],
    rng: random.Random,
) -> Image.Image:
    """Rotated: rotate 15°–45° (either direction) or 90°/180° with dark/neutral padding."""
    # Prefer dark/neutral padding that contrasts nicely with the rotated card
    pad_color = rng.choice(BACKGROUNDS[:6]) if rng.random() < 0.7 else bg_color
    bg = make_background(rng, FRAME_W, FRAME_H, pad_color)

    choice = rng.random()
    if choice < 0.60:
        angle = rng.uniform(15.0, 45.0) * rng.choice((-1.0, 1.0))
    elif choice < 0.80:
        angle = 90.0
    else:
        angle = 180.0

    rotated = card_rgba.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)

    # Fit cleanly inside frame with comfortable margin so card is never clipped
    max_w = int(FRAME_W * 0.86)
    max_h = int(FRAME_H * 0.86)
    rw, rh = rotated.size
    scale = min(1.0, max_w / rw, max_h / rh)
    if scale < 1.0:
        rotated = rotated.resize(
            (int(round(rw * scale)), int(round(rh * scale))),
            Image.Resampling.LANCZOS,
        )

    img = place_card_on_canvas(rotated, bg, center=(FRAME_W // 2, FRAME_H // 2), shadow=True)
    return _apply_slight_variation(img, rng)


TRANSFORMS = {
    "valid": transform_valid,
    "blur": transform_blur,
    "glare": transform_glare,
    "cropped": transform_cropped,
    "rotated": transform_rotated,
}


def save_sample_grid(
    samples: Dict[str, Image.Image],
    out_path: Path,
    fonts: Dict[str, ImageFont.ImageFont],
) -> None:
    """Save a crisp side-by-side showcase grid of all 5 classes."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tile_w, tile_h = 320, 240
    gap = 18
    pad_x = 28
    header_h = 92
    label_h = 44
    footer_pad = 24

    total_w = pad_x * 2 + tile_w * len(CLASSES) + gap * (len(CLASSES) - 1)
    total_h = header_h + tile_h + label_h + footer_pad

    grid = Image.new("RGB", (total_w, total_h), (15, 20, 28))
    draw = ImageDraw.Draw(grid)

    # Header text
    draw.text(
        (pad_x, 22),
        "DocGuard KYC — Synthetic Document Quality Classes",
        fill=(244, 247, 252),
        font=fonts["grid_title"],
    )
    draw.text(
        (pad_x, 58),
        "Zero-PII mock ID cards  •  500 base templates  •  70/15/15 split prior to augmentation  •  2,500 total images",
        fill=(154, 168, 188),
        font=fonts["grid_sub"],
    )

    badge_colors = {
        "valid": (34, 197, 94),
        "blur": (245, 158, 11),
        "glare": (234, 179, 8),
        "cropped": (239, 68, 68),
        "rotated": (99, 102, 241),
    }

    for idx, cls_name in enumerate(CLASSES):
        x0 = pad_x + idx * (tile_w + gap)
        y0 = header_h
        tile = samples[cls_name].resize((tile_w, tile_h), Image.Resampling.LANCZOS)

        # Card frame
        accent = badge_colors[cls_name]
        draw.rounded_rectangle(
            (x0 - 2, y0 - 2, x0 + tile_w + 1, y0 + tile_h + label_h + 1),
            radius=12,
            fill=(24, 31, 43),
            outline=(48, 60, 78),
            width=2,
        )
        grid.paste(tile, (x0, y0))

        # Status dot + class label
        dot_x = x0 + 16
        dot_y = y0 + tile_h + label_h // 2
        draw.ellipse((dot_x - 6, dot_y - 6, dot_x + 6, dot_y + 6), fill=accent)
        draw.text(
            (dot_x + 15, y0 + tile_h + 12),
            cls_name.upper(),
            fill=(238, 243, 249),
            font=fonts["grid_label"],
        )

    grid.save(out_path, format="PNG")


def build_dataset(
    output_dir: Path,
    artifacts_dir: Path,
    num_base: int = 500,
    seed: int = 42,
    clean: bool = True,
) -> dict:
    """Generate the full synthetic dataset, summary JSON, and sample grid."""
    rng = random.Random(seed)
    fonts = get_fonts()

    # Prepare clean split/class directories
    if clean:
        for split in SPLITS:
            split_dir = output_dir / split
            if split_dir.exists():
                shutil.rmtree(split_dir)

    for split in SPLITS:
        for cls_name in CLASSES:
            (output_dir / split / cls_name).mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # 1. Generate base mock ID cards (no transforms yet)
    base_cards: List[Tuple[int, Image.Image, Tuple[int, int, int]]] = []
    for base_idx in range(num_base):
        card = generate_base_card(rng, fonts)
        bg_color = rng.choice(BACKGROUNDS)
        base_cards.append((base_idx, card, bg_color))

    # 2. Shuffle and split 70% train / 15% val / 15% test BEFORE class transforms
    rng.shuffle(base_cards)
    n_train = int(round(num_base * 0.70))
    n_val = int(round(num_base * 0.15))
    split_cards = {
        "train": base_cards[:n_train],
        "val": base_cards[n_train : n_train + n_val],
        "test": base_cards[n_train + n_val :],
    }

    counts: Dict[str, Dict[str, int]] = {
        split: {cls_name: 0 for cls_name in CLASSES} for split in SPLITS
    }
    grid_samples: Dict[str, Image.Image] = {}

    # 3. Apply all 5 class transforms per base card inside its assigned split
    for split, items in split_cards.items():
        for base_idx, card_rgba, bg_color in items:
            for cls_name in CLASSES:
                img = TRANSFORMS[cls_name](card_rgba, bg_color, rng)
                filename = f"doc_{base_idx:04d}_{cls_name}.jpg"
                out_file = output_dir / split / cls_name / filename
                img.save(out_file, format="JPEG", quality=92)
                counts[split][cls_name] += 1

            # Capture one crisp visual set from the first val base card for sample_grid.png
            if split == "val" and not grid_samples:
                # Re-render fresh variants from this exact card so all 5 match side-by-side
                preview_rng = random.Random(seed + 101)
                grid_samples = {
                    "valid": transform_valid(card_rgba, (44, 49, 58), preview_rng),
                    "blur": transform_blur(card_rgba, (44, 49, 58), preview_rng),
                    "glare": transform_glare(card_rgba, (44, 49, 58), preview_rng),
                    "cropped": transform_cropped(card_rgba, (44, 49, 58), preview_rng),
                    "rotated": transform_rotated(card_rgba, (44, 49, 58), preview_rng),
                }

    # Save sample grid image
    grid_path = artifacts_dir / "sample_grid.png"
    save_sample_grid(grid_samples, grid_path, fonts)

    # Save dataset summary JSON
    split_totals = {split: sum(counts[split].values()) for split in SPLITS}
    base_counts = {split: len(items) for split, items in split_cards.items()}
    summary = {
        "project": "docguard-kyc",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "pii_free": True,
        "split_strategy": "split base mock ID cards 70/15/15 before class transforms (zero data leakage)",
        "image_size": {"width": FRAME_W, "height": FRAME_H},
        "classes": list(CLASSES),
        "num_base_images": num_base,
        "base_images_per_split": base_counts,
        "class_counts_per_split": counts,
        "total_images_per_split": split_totals,
        "total_images": sum(split_totals.values()),
        "sample_grid_path": str(grid_path.as_posix()),
    }
    summary_path = output_dir / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic KYC document quality dataset.")
    parser.add_argument("--output-dir", type=Path, default=Path("data"), help="Root directory for dataset.")
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"), help="Directory for sample_grid.png.")
    parser.add_argument("--num-base", type=int, default=500, help="Number of base mock ID cards.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--no-clean", action="store_true", help="Do not delete existing split directories first.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = build_dataset(
        output_dir=args.output_dir,
        artifacts_dir=args.artifacts_dir,
        num_base=args.num_base,
        seed=args.seed,
        clean=not args.no_clean,
    )
    print(f"Generated {summary['total_images']} images from {summary['num_base_images']} base cards.")
    for split in SPLITS:
        print(f"  {split}: {summary['total_images_per_split'][split]} total -> {summary['class_counts_per_split'][split]}")
    print(f"Saved summary: {args.output_dir / 'dataset_summary.json'}")
    print(f"Saved sample grid: {args.artifacts_dir / 'sample_grid.png'}")


if __name__ == "__main__":
    main()
