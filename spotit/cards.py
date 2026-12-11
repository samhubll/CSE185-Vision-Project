"""Card (circle) detection and icon extraction.

Classical CV only: colour thresholding in HSV, morphology, distance transform
for separating touching/overlapping discs, connected components for icons.
"""
import cv2
import numpy as np
from PIL import Image, ImageOps

WORK_SIZE = 1000  # long side used for card detection
DEBUG = False


def load_rgb(path):
    """Load an image, honour EXIF orientation, return RGB uint8 array."""
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return np.asarray(im)


def white_mask(rgb, s_max=80, v_min=90):
    """Card stock is unsaturated; wood/tables are saturated (often brighter).

    Saturation threshold = min(s_max, Otsu on S) so it adapts to the background.
    """
    hsv = cv2.cvtColor(cv2.GaussianBlur(rgb, (5, 5), 0), cv2.COLOR_RGB2HSV)
    s, v = hsv[..., 1], hsv[..., 2]
    otsu, _ = cv2.threshold(s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    s_thr = min(s_max, max(35, otsu))
    return ((s < s_thr) & (v > v_min)).astype(np.uint8) * 255


def fill_blobs(mask, min_area):
    """Close gaps from icons, then fill every outer contour solid."""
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
    """Per-pixel 'card stock' score: bright and unsaturated -> high."""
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
    """Fraction of the circumference where it is white just inside and
    clearly darker/more saturated just outside (i.e. a visible card rim)."""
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
    # distance-transform peaks of a 'white' mask (works when Hough misses rims)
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
    """Return list of (cx, cy, r) in full-resolution pixel coords.

    1. candidate circles from Hough (gradient) + distance-transform peaks of a
       whiteness mask;
    2. each candidate is scored by the fraction of its circumference that
       looks like a card rim (white inside, not-white outside) and refined by
       a small local search over (cx, cy, r);
    3. greedy NMS keeps the best `n_cards` circles of compatible size.
    """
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
    # prefer high rim support; mild preference for bigger circles breaks ties
    refined.sort(key=lambda t: -(t[0] + 0.05 * t[3] / max(small.shape[:2])))
    # whiteness level of real card stock, from the best circle's inner rim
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
        if chosen and DEBUG: print("cand", int(cx), int(cy), int(r), round(s, 2), round(white_fraction(cx, cy, r, chosen), 2))
        if chosen and white_fraction(cx, cy, r, chosen) < 0.4:
            continue  # visible part is not card stock (hand, table, paper)
        chosen.append((cx, cy, r))
        if len(chosen) == n_cards:
            break
    return [(cx / scale, cy / scale, r / scale) for cx, cy, r in chosen], mask, scale


def top_card_index(rgb, circles):
    """For two overlapping cards, decide which one lies on top.

    The rim of the top card is visible inside the lens where the discs
    overlap (an intensity edge, often with a shadow); the bottom card's rim
    there is hidden. Compare mean gradient magnitude along each circle's arc
    that falls inside the other disc. Returns 0/1, or None if no overlap.
    """
    (x0, y0, r0), (x1, y1, r1) = circles
    if np.hypot(x1 - x0, y1 - y0) >= 0.98 * (r0 + r1):
        return None
    h, w = rgb.shape[:2]
    scale = WORK_SIZE / max(h, w)
    small = cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), (3, 3), 0).astype(np.float32)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    sc = [(x0 * scale, y0 * scale, r0 * scale), (x1 * scale, y1 * scale, r1 * scale)]
    ang = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    strength = []
    for k in (0, 1):
        cx, cy, r = sc[k]
        ox, oy, orr = sc[1 - k]
        best = np.zeros(len(ang))
        # a visible rim gives a gradient aligned with the circle normal at
        # (almost) every angle; icons crossing a hidden rim give random directions
        for dr in np.linspace(-0.03, 0.03, 7) * r:
            xs, ys = cx + (r + dr) * np.cos(ang), cy + (r + dr) * np.sin(ang)
            xi = np.clip(xs.astype(int), 0, g.shape[1] - 1)
            yi = np.clip(ys.astype(int), 0, g.shape[0] - 1)
            vx, vy = gx[yi, xi], gy[yi, xi]
            mag = np.hypot(vx, vy) + 1e-6
            radial = np.abs(vx * np.cos(ang) + vy * np.sin(ang)) / mag
            best = np.maximum(best, (radial > 0.85) & (mag > 8))
        xs, ys = cx + r * np.cos(ang), cy + r * np.sin(ang)
        inside = (np.hypot(xs - ox, ys - oy) < 0.9 * orr) & (xs >= 0) & (ys >= 0) & (xs < g.shape[1]) & (ys < g.shape[0])
        # shadow cue: the top card is brighter just inside its rim than the
        # bottom card just outside it (cast shadow / edge); median is robust to icons
        def samp(f):
            xx = np.clip((cx + f * r * np.cos(ang)).astype(int), 0, g.shape[1] - 1)
            yy = np.clip((cy + f * r * np.sin(ang)).astype(int), 0, g.shape[0] - 1)
            return g[yy, xx]
        step = (samp(0.975) - samp(1.025))
        if inside.sum() >= 5:
            strength.append(float(best[inside].mean()) + 0.05 * float(np.median(step[inside])))
            if DEBUG:
                print("   align", float(best[inside].mean()), "step", float(np.median(step[inside])))
        else:
            strength.append(0.0)
    if DEBUG:
        print("top strengths", strength)
    return int(np.argmax(strength))


def card_patch(rgb, circle, size=640, other=None):
    """Crop a card to a square patch, paint outside-the-disc white.

    If `other` (another card circle) overlaps this one, the overlapped part is
    also whitened so icons of the other card don't leak in.
    Returns (patch, valid_mask).
    """
    cx, cy, r = circle
    x0, y0 = int(cx - r), int(cy - r)
    x1, y1 = int(cx + r), int(cy + r)
    h, w = rgb.shape[:2]
    canvas = np.full((y1 - y0, x1 - x0, 3), 255, np.uint8)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    canvas[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = rgb[sy0:sy1, sx0:sx1]
    patch = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)
    s = size / (2 * r)
    yy, xx = np.mgrid[0:size, 0:size]
    inside = (xx - size / 2) ** 2 + (yy - size / 2) ** 2 < (0.93 * size / 2) ** 2
    if other is not None:
        ox, oy, orr = other
        oxp, oyp = (ox - x0) * s, (oy - y0) * s
        inside &= (xx - oxp) ** 2 + (yy - oyp) ** 2 > (orr * s * 1.07) ** 2
    patch[~inside] = 255
    return patch, inside.astype(np.uint8)


def ink_mask(patch, valid):
    hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
    s, v = hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    # local white level compensates for shading across the card
    bg = cv2.medianBlur(v.astype(np.uint8), 51).astype(int)
    ink = ((s > 60) | (v < bg - 45)) & (valid > 0)
    ink = cv2.morphologyEx(ink.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return ink


def icon_boxes(patch, valid, dilations=(9, 3), min_frac=0.0015, max_frac=0.3):
    """Connected components of non-white ink -> list of icon boxes.

    Components are extracted at several dilation levels (coarse merges the
    parts of one icon, fine splits touching icons) and the union is kept.
    Thin slivers hugging the card rim / the other card's edge are rejected.
    """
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
                continue  # rim / shadow sliver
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
