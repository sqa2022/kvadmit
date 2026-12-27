"""Draw the threshold comparison from the published replay table (Pillow)."""

import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

dest = Path(__file__).resolve().parent / "results"
with (dest / "replay.csv").open(encoding="utf-8") as f:
    data = {
        (int(r["capacity"]), r["policy"]): r
        for r in csv.DictReader(f)
        if r["workload"] == "freeinference.lcp.zst"
    }

scale = 2
canvas = Image.new("RGB", (1180 * scale, 594 * scale), "white")
draw = ImageDraw.Draw(canvas)
black = "#111111"


def label(x, y, value, size=23, bold=False, anchor="lm"):
    choices = ("arialbd.ttf", "DejaVuSans-Bold.ttf") if bold else ("arial.ttf", "DejaVuSans.ttf")
    for name in choices:
        try:
            font = ImageFont.truetype(name, size * scale)
            break
        except OSError:
            continue
    else:
        raise RuntimeError("Install Arial or DejaVu Sans")
    draw.text((x * scale, y * scale), value, font=font, fill=black, anchor=anchor)


def rect(x, y, w, h, filled=True):
    x, end = sorted((round(x * scale), round((x + w) * scale)))
    draw.rectangle(
        (x, y * scale, end, (y + h) * scale),
        fill=black if filled else "white",
        outline=black,
        width=scale * 2,
    )


label(26, 40, "FreeInference", 32, True)
label(275, 41, "327,548 requests", 23)
rect(642, 30, 31, 19)
label(685, 41, "KVAdmit", 23, True)
rect(855, 30, 31, 19, False)
label(898, 41, "Store on second use", 22)
label(26, 109, "Slots", 23, True)
label(188, 109, "Fewer KV writes", 24, True)
label(708, 109, "Change in prefill tokens", 24, True)
rect(26, 139, 1120, 1)
for i, cap in enumerate((1024, 4096, 16384, 65536)):
    y = 191 + i * 98
    label(26, y, f"{cap:,}", 24, True)
    rect(709, y - 38, 1, 76)
    for j, policy in enumerate(("adaptive", "second")):
        row = data[cap, policy]
        saved, extra = float(row["writes_saved_pct"]), float(row["prefill_delta_pct"])
        mid = y + (j * 38 - 19)
        rect(188, mid - 10, 5.4 * saved, 20, not j)
        label(201 + 5.4 * saved, mid, f"{saved:.1f}%", 22, not j)
        rect(709, mid - 10, 8 * extra, 20, not j)
        label(723 + max(0, 8 * extra), mid, f"{extra:+.2f}%", 22, not j)
rect(26, 535, 1120, 1)
label(26, 562, "Relative to always storing new blocks with LRU eviction. Each slot holds 512 tokens.", 21)
canvas.save(dest / "freeinference.png", optimize=True)
