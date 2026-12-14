#!/usr/bin/env python3
"""Spot-It common-icon detector (CSE 185 Assignment 4).

  python run.py IMAGE_DIR --refs one_shot_examples --names Last1 Last2

By default every image is checked against all three decks (standard, National
Parks, 49ers); the deck is picked per image. Use --deck to force one deck, or
--classes for a custom class list. Writes Last1_Last2.csv with columns ID,Class.
"""
import argparse
import csv
import glob
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from spotit.cards import card_patch, crop_box, find_cards, icon_boxes  # noqa: E402
from spotit.classes import CLASS_DIR, DECKS, load_classes, load_decks, load_prompts  # noqa: E402
from spotit.matcher import (ClipModel, class_logits, deck_evidence, decide,  # noqa: E402
                            load_reference_embeddings)
from spotit.pipeline import extract_crops, same_spot_mask  # noqa: E402

EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")


def ref_crops(img):
    # a reference can be one icon or a photo of a whole card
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
    ap.add_argument("--deck", default="auto", choices=["auto"] + list(DECKS),
                    help="which deck the photos come from (default: decide per image)")
    ap.add_argument("--classes", default=None, help="custom class list; overrides --deck")
    ap.add_argument("--refs", default=None, help="folder of one-shot reference images named <class>.png")
    ap.add_argument("--prompts", default=os.path.join(CLASS_DIR, "tier12_prompts.tsv"),
                    help="extra text descriptions per class (TSV)")
    ap.add_argument("--ref-weight", type=float, default=1.0)
    ap.add_argument("--pair-weight", type=float, default=0.5)
    ap.add_argument("--names", nargs="+", default=["LastName", "LastName"], help="team last names for the CSV name")
    ap.add_argument("--out", default=None, help="output CSV path (overrides --names)")
    ap.add_argument("--model", default="ViT-B-16")
    ap.add_argument("--pretrained", default="laion2b_s34b_b88k")
    args = ap.parse_args()

    if args.classes:
        classes = load_classes(args.classes)
        members = {"custom": list(range(len(classes)))}
    else:
        classes, members = load_decks(None if args.deck == "auto" else [args.deck])

    clip = ClipModel(args.model, args.pretrained)
    T = clip.encode_classes(classes, load_prompts(classes, args.prompts))
    R = has_ref = None
    if args.refs:
        R, has_ref = load_reference_embeddings(clip, classes, args.refs, crop_fn=ref_crops)
        print(f"found references for {int(has_ref.sum())} classes")

    files = sorted(f for f in glob.glob(os.path.join(args.image_dir, "*")) if f.lower().endswith(EXTS))
    out = args.out or "_".join(args.names) + ".csv"
    rows = []
    t0 = time.time()
    for k, f in enumerate(files):
        name = os.path.basename(f)
        try:
            cards, boxes, circles = extract_crops(f)
            EA, EB = clip.encode_images(cards[0]), clip.encode_images(cards[1])
            # pick the deck from the text scores only; the one-shot references
            # would otherwise pull every image towards the Parks deck
            ev = deck_evidence(class_logits(clip, EA, T), class_logits(clip, EB, T), members)
            deck = max(ev, key=ev.get)
            idx = members[deck]
            LA = class_logits(clip, EA, T, R, has_ref, args.ref_weight)
            LB = class_logits(clip, EB, T, R, has_ref, args.ref_weight)
            c, _, _ = decide(EA, EB, LA[:, idx], LB[:, idx], clip.logit_scale, args.pair_weight,
                             forbid=same_spot_mask(boxes[0], boxes[1], circles))
            pred = classes[idx[c]]
        except Exception as e:  # never skip a row
            print(f"  ! {name}: {e}")
            deck, pred = "?", classes[0]
        rows.append((name, pred))
        print(f"[{k + 1}/{len(files)}] {name} -> {pred} ({deck}, {time.time() - t0:.0f}s)")

    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["ID", "Class"])
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
