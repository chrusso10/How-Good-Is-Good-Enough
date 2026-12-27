"""Generate original public graphics for the portfolio README and social posts."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "assets" / "social"
OUT.mkdir(parents=True, exist_ok=True)

NAVY = "#17365D"
INK = "#101010"
GREY = "#4B5563"
LIGHT = "#E8EDF4"
WHITE = "#FFFFFF"
ACCENT = "#D55E00"
BG = "#F7F7F7"
MARGIN = 72
CONTENT_W = 1200 - MARGIN * 2


def font(size: int, bold: bool = False):
    names = ["arialbd.ttf", "Arial Bold.ttf"] if bold else ["arial.ttf", "Arial.ttf"]
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def text_w(draw, text, fnt) -> float:
    return draw.textlength(text, font=fnt)


def fit_font(draw, text, max_width, size, bold=False, min_size=18):
    while size > min_size:
        fnt = font(size, bold)
        if text_w(draw, text, fnt) <= max_width:
            return fnt
        size -= 2
    return font(min_size, bold)


def wrap(draw, text, fnt, max_width):
    words = text.split()
    lines, current = [], ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if text_w(draw, candidate, fnt) <= max_width or not current:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def draw_centered(draw, cx, y, text, fnt, fill):
    w = text_w(draw, text, fnt)
    draw.text((cx - w / 2, y), text, font=fnt, fill=fill)


def draw_centered_lines(draw, cx, y, lines, fnt, fill, leading):
    for line in lines:
        draw_centered(draw, cx, y, line, fnt, fill)
        y += leading
    return y


def new_card(size, bg=BG):
    img = Image.new("RGB", size, bg)
    return img, ImageDraw.Draw(img)


def header(d, W, title, kicker=None, dark=False):
    ink = WHITE if dark else NAVY
    if kicker:
        f = fit_font(d, kicker, CONTENT_W, 22, True, 16)
        draw_centered(d, W / 2, 46, kicker, f, ACCENT)
    f = fit_font(d, title, CONTENT_W, 52 if W == 1200 else 44, True, 30)
    draw_centered(d, W / 2, 86 if kicker else 64, title, f, ink)
    return 86 if kicker else 64


def cover():
    W, H = 1200, 630
    img, d = new_card((W, H), NAVY)
    d.rectangle([0, 0, W, 12], fill=ACCENT)
    cx = W / 2
    kicker = "NFL BIG DATA BOWL 2027"
    fk = fit_font(d, kicker, CONTENT_W, 24, True, 16)
    draw_centered(d, cx, 120, kicker, fk, ACCENT)

    title_lines = ["How Good Is", "Good Enough?"]
    ft = fit_font(d, title_lines[0], CONTENT_W, 78, True, 40)
    leading = int(ft.size * 1.08)
    y = 178
    for line in title_lines:
        draw_centered(d, cx, y, line, ft, WHITE)
        y += leading
    d.rectangle([cx - 110, y + 18, cx + 110, y + 24], fill=ACCENT)

    sub = "An honest null result on Combine movement traits and WR route fit."
    fs = fit_font(d, sub, CONTENT_W - 80, 30, False, 20)
    lines = wrap(d, sub, fs, CONTENT_W - 80)
    sy = y + 58
    for line in lines:
        draw_centered(d, cx, sy, line, fs, LIGHT)
        sy += int(fs.size * 1.25)

    url = "github.com/chrusso10/how-good-is-good-enough"
    fu = fit_font(d, url, CONTENT_W - 120, 22, True, 16)
    draw_centered(d, cx, H - 112, url, fu, ACCENT)

    foot = "CHRIS RUSSO"
    ff = fit_font(d, foot, CONTENT_W, 22, True, 16)
    draw_centered(d, cx, H - 72, foot, ff, LIGHT)
    img.save(OUT / "cover-1200x630.png")


def question():
    W, H = 1200, 675
    img, d = new_card((W, H))
    d.rectangle([0, 0, W, 12], fill=NAVY)
    header(d, W, "Same 40. Different route fit.", kicker="NFL BIG DATA BOWL 2027")
    fs = fit_font(d, "What does Combine tracking add?", CONTENT_W, 32, False, 22)
    draw_centered(d, W / 2, 198, "What does Combine tracking add?", fs, GREY)

    box = [MARGIN, 258, W - MARGIN, 518]
    d.rounded_rectangle(box, radius=18, fill=WHITE, outline=LIGHT, width=3)

    inner_x = MARGIN + 34
    rows = [
        ("VERTICAL", NAVY, "GO / POST / CORNER"),
        ("BREAKING", ACCENT, "SLANT / OUT / HITCH / IN / CROSS"),
    ]
    for i, (label, chip_fill, routes) in enumerate(rows):
        ry = box[1] + 36 + i * 68
        fl = fit_font(d, label, 160, 20, True, 16)
        cw = text_w(d, label, fl) + 32
        d.rounded_rectangle([inner_x, ry, inner_x + cw, ry + 46], radius=23, fill=chip_fill)
        draw_centered(d, inner_x + cw / 2, ry + (46 - fl.size) / 2 - 2, label, fl, WHITE)
        fr = fit_font(d, routes, W - MARGIN - 34 - (inner_x + cw + 26), 26, False, 20)
        d.text((inner_x + cw + 26, ry + (46 - fr.size) / 2 - 3), routes, font=fr, fill=INK)

    qy = box[1] + 176
    d.line([inner_x, qy, W - MARGIN - 34, qy], fill=LIGHT, width=2)
    fq = fit_font(d, "Can tracking traits predict family fit?", CONTENT_W - 80, 27, True, 20)
    draw_centered(d, W / 2, qy + 26, "Can tracking traits predict family fit?", fq, NAVY)

    foot = fit_font(d, "Explore the methods and results in the repo.", CONTENT_W, 22, False, 16)
    draw_centered(d, W / 2, H - 64, "Explore the methods and results in the repo.", foot, GREY)
    img.save(OUT / "question-1200x675.png")


def method():
    W, H = 1200, 675
    img, d = new_card((W, H))
    d.rectangle([0, 0, W, 12], fill=NAVY)
    header(d, W, "How I tested it", kicker="METHOD")
    steps = [
        ("1", "Reliability gate", "Keep only traits that repeat across Combine attempts."),
        ("2", "Held-out classes", "Train on two draft classes, predict the third."),
        ("3", "Ridge vs baseline", "Compare tracking models to a simple training mean."),
    ]
    box_w, box_h, gap = 280, 300, 80
    total = box_w * 3 + gap * 2
    x0 = (W - total) // 2
    y = 235
    for i, (num, title, body) in enumerate(steps):
        x = x0 + i * (box_w + gap)
        d.rounded_rectangle([x, y, x + box_w, y + box_h], radius=18, fill=WHITE, outline=LIGHT, width=3)
        d.ellipse([x + 26, y + 26, x + 74, y + 74], fill=NAVY)
        fn = fit_font(d, num, 48, 30, True, 20)
        nw = text_w(d, num, fn)
        d.text((x + 50 - nw / 2, y + 35), num, font=fn, fill=WHITE)
        ft = fit_font(d, title, box_w - 52, 25, True, 18)
        d.text((x + 26, y + 102), title, font=ft, fill=NAVY)
        fb = fit_font(d, body, box_w - 52, 20, False, 16)
        lines = wrap(d, body, fb, box_w - 52)
        by = y + 158
        for line in lines:
            d.text((x + 26, by), line, font=fb, fill=GREY)
            by += int(fb.size * 1.45)
        if i < 2:
            ly = y + box_h // 2
            d.line([(x + box_w + 10, ly), (x + box_w + gap - 10, ly)], fill=LIGHT, width=4)
            ax = x + box_w + gap / 2
            fa = font(44, True)
            aw = text_w(d, "→", fa)
            d.text((ax - aw / 2, ly - 25), "→", font=fa, fill=NAVY)
    foot = fit_font(d, "Equal player weights. Bootstrap confidence intervals for associations.", CONTENT_W, 21, False, 16)
    draw_centered(d, W / 2, H - 58, "Equal player weights. Bootstrap confidence intervals for associations.", foot, GREY)
    img.save(OUT / "method-1200x675.png")


def result():
    W, H = 1200, 675
    img, d = new_card((W, H), NAVY)
    d.rectangle([0, 0, W, 12], fill=ACCENT)
    header(d, W, "No improvement", kicker="RESULT", dark=True)
    fs = fit_font(d, "Adding Combine tracking did not lower prediction error.", CONTENT_W - 60, 29, False, 20)
    lines = wrap(d, "Adding Combine tracking did not lower prediction error.", fs, CONTENT_W - 60)
    sy = 225
    for line in lines:
        draw_centered(d, W / 2, sy, line, fs, LIGHT)
        sy += int(fs.size * 1.3)

    stats = [
        ("Separation gap MAE", "+0.024 yd worse"),
        ("Early-speed gap MAE", "+0.011 yd/s worse"),
        ("Bootstrap CIs", "Most include zero"),
    ]
    y = 300
    for label, value in stats:
        d.rounded_rectangle([MARGIN, y, W - MARGIN, y + 84], radius=16, fill=WHITE)
        fl = fit_font(d, label, 560, 27, True, 20)
        d.text((MARGIN + 30, y + (84 - fl.size) / 2 - 4), label, font=fl, fill=NAVY)
        fv = fit_font(d, value, 500, 27, True, 20)
        vw = text_w(d, value, fv)
        d.text((W - MARGIN - 30 - vw, y + (84 - fv.size) / 2 - 4), value, font=fv, fill=ACCENT)
        y += 98
    foot = fit_font(d, "n = 61 WRs · leave-one-draft-class-out vs training-mean baseline.", CONTENT_W, 21, False, 16)
    draw_centered(d, W / 2, H - 54, "n = 61 WRs · leave-one-draft-class-out vs training-mean baseline.", foot, LIGHT)
    img.save(OUT / "result-1200x675.png")


def draw_check(d, cx, cy, color=WHITE, size=4):
    d.line([(cx - 8, cy + 1), (cx - 2, cy + 8), (cx + 9, cy - 8)], fill=color, width=size, joint="curve")


def draw_cross(d, cx, cy, color=WHITE, size=4):
    d.line([(cx - 6, cy - 6), (cx + 6, cy + 6)], fill=color, width=size)
    d.line([(cx - 6, cy + 6), (cx + 6, cy - 6)], fill=color, width=size)


def implication():
    W, H = 1200, 675
    img, d = new_card((W, H))
    d.rectangle([0, 0, W, 12], fill=NAVY)
    header(d, W, "What I would still use", kicker="PRACTICAL READ")

    sub = "The basics still matter. The extra tracking did not help here."
    fs = fit_font(d, sub, CONTENT_W, 27, False, 20)
    draw_centered(d, W / 2, 168, sub, fs, GREY)

    keep = [
        "The 40-yard dash and 10-yard split",
        "The gauntlet drill",
        "Film evaluation and on-field production",
        "Usage and opportunity context",
    ]
    skip = [
        "Tracking traits as a route-fit signal",
        "Sub-40 movement detail as a tiebreaker",
        "Fine-grained metric stacking",
    ]

    pw = 508
    x0 = MARGIN
    x1 = MARGIN + pw + 40
    y, ph = 220, 330

    d.rounded_rectangle([x0, y, x0 + pw, y + ph], radius=20, fill=WHITE, outline=LIGHT, width=3)
    fh = fit_font(d, "STILL USEFUL", pw - 68, 24, True, 18)
    d.text((x0 + 34, y + 30), "STILL USEFUL", font=fh, fill=NAVY)
    iy = y + 100
    for item in keep:
        d.ellipse([x0 + 34, iy + 6, x0 + 62, iy + 34], fill=NAVY)
        draw_check(d, x0 + 48, iy + 20)
        fl = fit_font(d, item, pw - 116, 25, False, 18)
        d.text((x0 + 82, iy), item, font=fl, fill=INK)
        iy += 58

    d.rounded_rectangle([x1, y, x1 + pw, y + ph], radius=20, fill=NAVY)
    fh2 = fit_font(d, "DIDN'T ADD SIGNAL", pw - 68, 24, True, 18)
    d.text((x1 + 34, y + 30), "DIDN'T ADD SIGNAL", font=fh2, fill=ACCENT)
    iy = y + 112
    for item in skip:
        d.ellipse([x1 + 34, iy + 6, x1 + 62, iy + 34], fill=ACCENT)
        draw_cross(d, x1 + 48, iy + 20)
        fl = fit_font(d, item, pw - 116, 25, False, 18)
        d.text((x1 + 82, iy), item, font=fl, fill=LIGHT)
        iy += 78

    foot = "In this sample, extra tracking did not beat the simple baseline."
    ff = fit_font(d, foot, CONTENT_W - 80, 24, True, 18)
    fw = text_w(d, foot, ff)
    pill_w, pill_h = fw + 56, 46
    px = (W - pill_w) / 2
    py = H - 92
    d.rounded_rectangle([px, py, px + pill_w, py + pill_h], radius=pill_h / 2, fill=NAVY)
    d.text(((W - fw) / 2, py + (pill_h - ff.size) / 2 - 3), foot, font=ff, fill=WHITE)
    img.save(OUT / "implication-1200x675.png")


if __name__ == "__main__":
    cover()
    question()
    method()
    result()
    implication()
    print("Wrote social assets to", OUT)
