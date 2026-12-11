#!/usr/bin/env python3
"""Spot-It common-icon detector (CSE 185 Assignment 4).

Usage:
  python run.py IMAGE_DIR --names Lastname1 Lastname2                       # Tier 1/2
  python run.py IMAGE_DIR --classes classes/tier3.txt --refs REF_DIR ...   # Tier 3 (one-shot)
  python run.py IMAGE_DIR --classes classes/tier4.txt ...                  # Tier 4 (zero-shot)

Writes <Lastname1>_<Lastname2>.csv with columns ID,Class.
"""
import argparse
import csv
import glob
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from spotit.classes import load_classes, load_prompts  # noqa: E402
from spotit.matcher import ClipModel, class_logits, decide, load_reference_embeddings  # noqa: E402
from spotit.pipeline import extract_crops, same_spot_mask  # noqa: E402
from spotit.cards import card_patch, icon_boxes, crop_box, find_cards  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".heic")


def ref_crops(img):
    """A reference image may be a single icon or a whole card photo.

    If a card is detected, use its icon crops plus the whole image; otherwise
    use the image as-is.
    """
    try:
        circles, _, _ = find_cards(img, n_cards=1)
    except Exception:
        circles = []
    crops = [img]
    if circles and circles[0][2] > 0.25 * min(img.shape[:2]):
        patch, valid = card_patch(img, circles[0])
        crops += [crop_box(patch, b) for b in icon_boxes(patch, valid)[0]]
    return crops


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image_dir")
    ap.add_argument("--classes", default=os.path.join(HERE, "classes", "tier12.txt"),
                    help="class list (one per line, or the {a, b, ...} list pasted from the spec)")
    ap.add_argument("--prompts", default=None,
                    help="optional TSV of extra descriptions per class "
                         "(default: classes/tier12_prompts.tsv when using the Tier 1/2 list)")
    ap.add_argument("--refs", default=None, help="Tier 3: folder of reference images named <class>.jpg or <class>/*.jpg")
    ap.add_argument("--ref-weight", type=float, default=1.0)
    ap.add_argument("--pair-weight", type=float, default=0.5,
                    help="weight of the crop-to-crop image similarity term")
    ap.add_argument("--names", nargs="+", default=["LastName", "LastName"], help="team last names for the CSV filename")
    ap.add_argument("--out", default=None, help="explicit output CSV path (overrides --names)")
    ap.add_argument("--model", default="ViT-B-16")
    ap.add_argument("--pretrained", default="laion2b_s34b_b88k")
    args = ap.parse_args()

    classes = load_classes(args.classes)
    prompt_file = args.prompts
    if prompt_file is None and os.path.abspath(args.classes) == os.path.join(HERE, "classes", "tier12.txt"):
        prompt_file = os.path.join(HERE, "classes", "tier12_prompts.tsv")
    descriptions = load_prompts(classes, prompt_file)

    clip = ClipModel(args.model, args.pretrained)
    T = clip.encode_classes(classes, descriptions)
    R = has_ref = None
    if args.refs:
        R, has_ref = load_reference_embeddings(clip, classes, args.refs, crop_fn=ref_crops)
        print(f"references found for {int(has_ref.sum())}/{len(classes)} classes")

    files = sorted(f for f in glob.glob(os.path.join(args.image_dir, "*")) if f.lower().endswith(EXTS))
    out = args.out or "_".join(args.names) + ".csv"
    rows = []
    t0 = time.time()
    for k, f in enumerate(files):
        try:
            cards, centers, circles = extract_crops(f)
            EA, EB = clip.encode_images(cards[0]), clip.encode_images(cards[1])
            LA = class_logits(clip, EA, T, R, has_ref, args.ref_weight)
            LB = class_logits(clip, EB, T, R, has_ref, args.ref_weight)
            c, _, _ = decide(EA, EB, LA, LB, clip.logit_scale, args.pair_weight,
                             forbid=same_spot_mask(centers[0], centers[1], circles))
            pred = classes[c]
        except Exception as e:  # never drop a row
            print(f"  ! {os.path.basename(f)}: {e}")
            pred = classes[0]
        rows.append((os.path.basename(f), pred))
        print(f"[{k + 1}/{len(files)}] {os.path.basename(f)} -> {pred}  ({time.time() - t0:.0f}s)")
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["ID", "Class"])
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
