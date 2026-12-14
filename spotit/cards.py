"""Finding the two cards and cutting out the icons on each one."""
import cv2
import numpy as np
from PIL import Image, ImageOps

WORK_SIZE = 1000  # long side used for card detection


def load_rgb(path):
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return np.asarray(im)


def fill_blobs(mask, min_area):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    m = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(m)
    for c in cnts:
        if cv2.contourArea(c) >= min_area:
            cv2.drawContours(out, [c], -1, 255, -1)
    return out


def whiteness(rgb):
    # card stock is bright and unsaturated
    hsv = cv2.cvtColor(cv2.GaussianBlur(rgb, (5, 5), 0), cv2.COLOR_RGB2HSV).astype(np.float32)
    return hsv[..., 2] - 1.2 * hsv[..., 1]


N_ANG = 180
_ANG = np.linspace(0, 2 * np.pi, N_ANG, endpoint=False)


def _ring(img, cx, cy, r):
    h, w = img.shape
    xs = np.clip((cx + r * np.cos(_ANG)).astype(int), 0, w - 1)
    ys = np.clip((cy + r * np.sin(_ANG)).astype(int), 0, h - 1)
    inb = (cx + r * np.cos(_ANG) >= 0) & (cx + r * np.cos(_ANG) < w) & (cy + r * np.sin(_ANG) >= 0) & (cy + r * np.sin(_ANG) < h)
    return img[ys, xs], inb


def circle_score(W, cx, cy, r, delta=18):
    # fraction of the circle where it is white just inside and darker just outside
    inner = np.maximum.reduce([_ring(W, cx, cy, r * f)[0] for f in (0.90, 0.94)])
    outer, inb = _ring(W, cx, cy, r * 1.06)
    good = (inner - outer > delta) & inb
    return good.mean()


def _refine(W, cx, cy, r, iters=3):
    best = (circle_score(W, cx, cy, r), cx, cy, r)
    step = 0.04 * r
    for _ in range(iters):
        sc, bx, by, br = best
        for dx in (-step, 0, step):
            for dy in (-step, 0, step):
                for dr in (-step, 0, step):
                    s = circle_score(W, bx + dx, by + dy, br + dr)
                    if s > best[0] + 1e-6:
                        best = (s, bx + dx, by + dy, br + dr)
        step /= 2
    return best


def _candidates(small, W):
    sh, sw = W.shape
    short = min(sh, sw)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    gray = cv2.medianBlur(gray, 5)
    cands = []
    for minr, maxr in ((0.07, 0.25), (0.2, 0.62)):
        c = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.5, minDist=short * minr,
                             param1=120, param2=30, minRadius=int(short * minr), maxRadius=int(short * maxr))
        if c is not None:
            cands += [tuple(map(float, x)) for x in c[0][:40]]
    # centres of white blobs (distance transform peaks), for when Hough misses a rim
    thr = max(np.percentile(W, 60), 120)
    mask = fill_blobs((W > thr).astype(np.uint8) * 255, min_area=0.002 * sh * sw)
    pad = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    d = cv2.distanceTransform(pad, cv2.DIST_L2, 5)[1:-1, 1:-1]
    yy, xx = np.mgrid[0:sh, 0:sw]
    for _ in range(6):
        r = float(d.max())
        if r < 0.05 * short:
            break
        cy, cx = np.unravel_index(np.argmax(d), d.shape)
        cands.append((float(cx), float(cy), r))
        d[(xx - cx) ** 2 + (yy - cy) ** 2 < r ** 2] = 0
    return cands, mask


def find_cards(rgb, n_cards=2, min_score=0.3):
    """Returns up to n_cards circles (cx, cy, r) in full-res pixels."""
    h, w = rgb.shape[:2]
    scale = WORK_SIZE / max(h, w)
    small = cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    W = whiteness(small)
    cands, mask = _candidates(small, W)
    scored = [(circle_score(W, *c), c) for c in cands]
    scored.sort(key=lambda t: -t[0])
    refined = []
    for s, c in scored[:25]:
        refined.append(_refine(W, *c))
    refined.sort(key=lambda t: -(t[0] + 0.05 * t[3] / max(small.shape[:2])))
    best = refined[0] if refined else None
    if best is not None:
        card_level = float(np.median(_ring(W, best[1], best[2], best[3] * 0.93)[0]))
        bg_ring, inb = _ring(W, best[1], best[2], best[3] * 1.12)
        bg_level = float(np.median(bg_ring[inb])) if inb.any() else card_level - 90
        white_thr = (card_level + min(bg_level, card_level - 20)) / 2
    yy, xx = np.mgrid[0:W.shape[0], 0:W.shape[1]]

    def white_fraction(cx, cy, r, others):
        m = (xx - cx) ** 2 + (yy - cy) ** 2 < (0.9 * r) ** 2
        for a, b, rr in others:
            m &= (xx - a) ** 2 + (yy - b) ** 2 > rr ** 2
        if m.sum() < 50:
            return 0.0
        return float((W[m] > white_thr).mean())

    chosen = []
    for s, cx, cy, r in refined:
        if s < min_score and chosen:
            continue
        dup = any(np.hypot(cx - a, cy - b) < 0.5 * max(r, rr) for a, b, rr in chosen)
        if dup:
            continue
        if chosen and not (0.7 < r / chosen[0][2] < 1.43):
            continue
        if chosen and white_fraction(cx, cy, r, chosen) < 0.4:
            continue  # hand, table, paper etc.
        chosen.append((cx, cy, r))
        if len(chosen) == n_cards:
            break
    return [(cx / scale, cy / scale, r / scale) for cx, cy, r in chosen], mask, scale


def card_patch(rgb, circle, size=640):
    """Square crop of one card with everything outside the disc painted white."""
    cx, cy, r = circle
    x0, y0 = int(cx - r), int(cy - r)
    x1, y1 = int(cx + r), int(cy + r)
    h, w = rgb.shape[:2]
    canvas = np.full((y1 - y0, x1 - x0, 3), 255, np.uint8)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    canvas[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = rgb[sy0:sy1, sx0:sx1]
    patch = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)
    yy, xx = np.mgrid[0:size, 0:size]
    inside = (xx - size / 2) ** 2 + (yy - size / 2) ** 2 < (0.93 * size / 2) ** 2
    patch[~inside] = 255
    return patch, inside.astype(np.uint8)


def ink_mask(patch, valid):
    hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
    s, v = hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    # compare against the local white level to handle shading
    bg = cv2.medianBlur(v.astype(np.uint8), 51).astype(int)
    ink = ((s > 60) | (v < bg - 45)) & (valid > 0)
    ink = cv2.morphologyEx(ink.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return ink


def icon_boxes(patch, valid, dilations=(9, 3), min_frac=0.0015, max_frac=0.3):
    # big dilation joins the pieces of one icon, small one splits touching icons;
    # keep boxes from both
    size = patch.shape[0]
    ink = ink_mask(patch, valid)
    edge_dist = cv2.distanceTransform(valid, cv2.DIST_L2, 5)
    area = size * size
    boxes = []
    for d in dilations:
        m = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d)))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
        for i in range(1, n):
            x, y, bw, bh, a = stats[i]
            if a < min_frac * area or a > max_frac * area:
                continue
            comp = lab == i
            if np.mean(edge_dist[comp] < 0.04 * size) > 0.4:
                continue  # sliver along the rim
            if max(bw, bh) / max(1, min(bw, bh)) > 4.5 and a < 0.02 * area:
                continue
            b = (int(x), int(y), int(x + bw), int(y + bh))
            if all(iou(b, o) < 0.7 for o in boxes):
                boxes.append(b)
    return boxes, ink


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(ua, 1)


def crop_box(patch, box, pad=0.12):
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    side = int(max(bw, bh) * (1 + 2 * pad))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    canvas = np.full((side, side, 3), 255, np.uint8)
    sx0, sy0 = int(cx - side / 2), int(cy - side / 2)
    H, W = patch.shape[:2]
    ax0, ay0, ax1, ay1 = max(sx0, 0), max(sy0, 0), min(sx0 + side, W), min(sy0 + side, H)
    canvas[ay0 - sy0:ay1 - sy0, ax0 - sx0:ax1 - sx0] = patch[ay0:ay1, ax0:ax1]
    return canvas
