"""Image -> two cards -> icon crops and their positions in the image."""
import numpy as np

from .cards import load_rgb, find_cards, card_patch, icon_boxes, crop_box


def extract_crops(path, patch_size=640):
    """Returns (crops_per_card, boxes_per_card, circles).

    Overlapping cards are not masked against each other (it's hard to tell
    which one is on top). Instead we keep each crop's box in image coordinates
    so the matcher can refuse to pair an icon with itself.
    """
    rgb = load_rgb(path)
    circles, _, _ = find_cards(rgb, n_cards=2)
    cards, centers = [], []
    for c in circles:
        patch, valid = card_patch(rgb, c, size=patch_size)
        boxes, _ = icon_boxes(patch, valid)
        crops = [crop_box(patch, b) for b in boxes]
        cx, cy, r = c
        s = 2 * r / patch_size
        pos = [(b[0] * s + cx - r, b[1] * s + cy - r, b[2] * s + cx - r, b[3] * s + cy - r) for b in boxes]
        if not crops:
            crops, pos = [patch], [(cx - r, cy - r, cx + r, cy + r)]
        cards.append(crops)
        centers.append(np.array(pos, dtype=np.float64))
    if len(cards) == 1:
        # only one card found: fall back to its most confident icon
        cards.append(cards[0])
        centers.append(centers[0] + 1e9)
    if not cards:
        cards, centers, circles = [[rgb], [rgb]], [np.zeros((1, 4)), np.ones((1, 4)) * 1e9], []
    return cards, centers, circles


def same_spot_mask(boxes_a, boxes_b, circles, thr=0.3):
    """(nA, nB) bool, True where two crops are the same physical icon."""
    if len(circles) < 2:
        return np.zeros((len(boxes_a), len(boxes_b)), bool)
    A, B = boxes_a[:, None, :], boxes_b[None, :, :]
    iw = np.clip(np.minimum(A[..., 2], B[..., 2]) - np.maximum(A[..., 0], B[..., 0]), 0, None)
    ih = np.clip(np.minimum(A[..., 3], B[..., 3]) - np.maximum(A[..., 1], B[..., 1]), 0, None)
    area_a = (A[..., 2] - A[..., 0]) * (A[..., 3] - A[..., 1])
    area_b = (B[..., 2] - B[..., 0]) * (B[..., 3] - B[..., 1])
    return iw * ih > thr * np.minimum(area_a, area_b)
