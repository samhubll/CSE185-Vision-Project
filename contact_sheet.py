#!/usr/bin/env python3
"""Draw a contact sheet: each image with detected cards and the predicted class.

  python contact_sheet.py IMAGE_DIR PREDICTIONS.csv OUT.jpg
"""
import csv, os, sys
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spotit.cards import load_rgb, find_cards  # noqa: E402

TILE = 360


def main(img_dir, pred_csv, out, cols=5):
    rows = list(csv.DictReader(open(pred_csv)))
    tiles = []
    for r in rows:
        rgb = load_rgb(os.path.join(img_dir, r["ID"]))
        circles, _, _ = find_cards(rgb)
        vis = rgb.copy()
        t = max(4, int(max(rgb.shape) / 250))
        for cx, cy, rr in circles:
            cv2.circle(vis, (int(cx), int(cy)), int(rr), (0, 220, 0), t)
        im = Image.fromarray(vis)
        im.thumbnail((TILE, TILE))
        tile = Image.new("RGB", (TILE, TILE + 44), "white")
        tile.paste(im, ((TILE - im.width) // 2, 0))
        d = ImageDraw.Draw(tile)
        try:
            font = ImageFont.truetype("DejaVuSans-Bold.ttf", 18)
            small = ImageFont.truetype("DejaVuSans.ttf", 12)
        except OSError:
            font = small = ImageFont.load_default()
        d.text((6, TILE + 2), r["Class"], fill=(200, 0, 0), font=font)
        d.text((6, TILE + 26), f'{r["ID"]}  ({len(circles)} card{"s" if len(circles) != 1 else ""} found)', fill=(60, 60, 60), font=small)
        tiles.append(tile)
    n = len(tiles)
    rws = (n + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (TILE + 8), rws * (TILE + 52)), "white")
    for k, tl in enumerate(tiles):
        sheet.paste(tl, ((k % cols) * (TILE + 8), (k // cols) * (TILE + 52)))
    sheet.save(out, quality=88)
    print("wrote", out)


if __name__ == "__main__":
    main(*sys.argv[1:4])
