"""End-to-end: image -> two cards -> icon crops (+ their image positions)."""
import numpy as np

from .cards import load_rgb, find_cards, card_patch, icon_boxes, crop_box


def extract_crops(path, patch_size=640):
    """Returns (crops_per_card, centers_per_card, circles).

    Overlapping cards are NOT masked against each other: deciding which card
    lies on top is unreliable (white-on-white rims). Instead each icon keeps
    its position in image coordinates, and the matcher refuses to pair a crop
    with a crop of the same physical spot. Since a Spot-It card never repeats
    a symbol, an icon in the overlap region can only ever pair with a genuine
    copy on the other card.
    """
    rgb = load_rgb(path)
    circles, _, _ = find_cards(rgb, n_cards=2)
    cards, centers = [], []
    for c in circles:
        patch, valid = card_patch(rgb, c, size=patch_size, other=None)
        boxes, _ = icon_boxes(patch, valid)
        crops = [crop_box(patch, b) for b in boxes]
        cx, cy, r = c
        s = 2 * r / patch_size
        # icon boxes in image coordinates (x0, y0, x1, y1)
        pos = [(b[0] * s + cx - r, b[1] * s + cy - r, b[2] * s + cx - r, b[3] * s + cy - r) for b in boxes]
        if not crops:  # fall back to the whole card
            crops, pos = [patch], [(cx - r, cy - r, cx + r, cy + r)]
        cards.append(crops)
        centers.append(np.array(pos, dtype=np.float64))
    if len(cards) == 1:  # only one card visible: best we can do is its most confident icon
        cards.append(cards[0])
        centers.append(centers[0] + 1e9)  # never 'same spot', so self pairs are allowed
    if not cards:
        cards, centers, circles = [[rgb], [rgb]], [np.zeros((1, 4)), np.ones((1, 4)) * 1e9], []
    return cards, centers, circles


def same_spot_mask(boxes_a, boxes_b, circles, thr=0.3):
    """Boolean (nA, nB): True where two crops cover the same physical icon,
    i.e. their image-space boxes overlap by more than `thr` of the smaller box."""
    if len(circles) < 2:
        return np.zeros((len(boxes_a), len(boxes_b)), bool)
    A, B = boxes_a[:, None, :], boxes_b[None, :, :]
    iw = np.clip(np.minimum(A[..., 2], B[..., 2]) - np.maximum(A[..., 0], B[..., 0]), 0, None)
    ih = np.clip(np.minimum(A[..., 3], B[..., 3]) - np.maximum(A[..., 1], B[..., 1]), 0, None)
    area_a = (A[..., 2] - A[..., 0]) * (A[..., 3] - A[..., 1])
    area_b = (B[..., 2] - B[..., 0]) * (B[..., 3] - B[..., 1])
    return iw * ih > thr * np.minimum(area_a, area_b)
