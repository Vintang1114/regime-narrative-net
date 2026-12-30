"""Draw the 1024px Regime Dashboard app icon as a PNG (Pillow only).

Usage: python scripts/make_icon.py OUT.png
A dark navy-to-purple rounded square with a glowing line chart that breaks into a
"regime shift" spike. scripts/build_mac_app.sh turns it into AppIcon.icns.
"""

import sys

from PIL import Image, ImageChops, ImageDraw, ImageFilter

S = 1024
MARGIN = 100          # macOS icon grid: art sits inside ~824px
RADIUS = 185


def _gradient() -> Image.Image:
    top, bottom = (16, 20, 52), (62, 26, 98)        # navy -> purple
    grad = Image.new("RGB", (1, S))
    for y in range(S):
        t = y / (S - 1)
        grad.putpixel((0, y), tuple(round(a + (b - a) * t) for a, b in zip(top, bottom, strict=True)))
    return grad.resize((S, S))


def draw(path: str) -> None:
    box = (MARGIN, MARGIN, S - MARGIN, S - MARGIN)
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).rounded_rectangle(box, RADIUS, fill=255)

    art = _gradient().convert("RGBA")
    d = ImageDraw.Draw(art)
    for i in range(1, 4):                            # faint grid lines
        y = MARGIN + i * (S - 2 * MARGIN) // 4
        d.line([(MARGIN + 60, y), (S - MARGIN - 60, y)], fill=(255, 255, 255, 22), width=3)

    # Calm, low-volatility line, then the regime-shift spike, then a new, higher regime.
    pts = [(180, 640), (250, 610), (310, 650), (370, 600), (430, 630), (490, 590),
           (545, 615), (590, 300), (640, 720), (690, 470), (750, 500), (810, 440), (850, 460)]

    glow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    ImageDraw.Draw(glow).line(pts, fill=(160, 120, 255, 255), width=46, joint="curve")
    glow = glow.filter(ImageFilter.GaussianBlur(28))
    art = Image.alpha_composite(art, glow)

    d = ImageDraw.Draw(art)
    d.line(pts[:7], fill=(120, 200, 255, 255), width=22, joint="curve")     # calm: cyan
    d.line(pts[6:], fill=(255, 120, 190, 255), width=22, joint="curve")     # shift: pink
    x, y = pts[7]
    d.ellipse((x - 26, y - 26, x + 26, y + 26), fill=(255, 235, 245, 255))   # spike marker

    alpha = ImageChops.multiply(art.getchannel("A"), mask)
    art.putalpha(alpha)
    shadow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    shadow.putalpha(mask.filter(ImageFilter.GaussianBlur(18)).point(lambda v: v * 0.45))
    out = Image.alpha_composite(shadow, art)
    out.save(path, "PNG")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: make_icon.py OUT.png")
    draw(sys.argv[1])
