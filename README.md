# Spot-It common-icon detector (CSE 185, Assignment 4)

Given a folder of photos, each showing two Spot-It cards, this program outputs the one
icon the two cards share, as a CSV with columns `ID` (image filename) and `Class`.

It runs fully automatically and only uses free, open-source components:
OpenCV for classical card/icon segmentation and [OpenCLIP](https://github.com/mlfoundations/open_clip)
(run locally, no API calls) for zero-shot and one-shot recognition. Nothing is trained,
so there are no custom model weights; the pretrained CLIP weights download automatically
from HuggingFace on first run.

## Quick start

```bash
pip install -r requirements.txt

# Tier 1 / Tier 2 / Mixed (57-class list from the spec is the default)
python run.py /path/to/eval_images --names Lastname1 Lastname2
# -> Lastname1_Lastname2.csv

# Tier 3: one-shot (one reference image per class)
python run.py /path/to/eval_images --classes classes/tier3_national_parks.txt \
    --refs /path/to/reference_images --names Lastname1 Lastname2

# Tier 4: zero-shot (class names only)
python run.py /path/to/eval_images --classes classes/tier4_49ers.txt --names Lastname1 Lastname2
```

Options: `--out file.csv` (explicit output path), `--model / --pretrained` (any OpenCLIP
model, default `ViT-B-16` / `laion2b_s34b_b88k`), `--pair-weight` (see below),
`--prompts file.tsv` (extra class descriptions), `--ref-weight`.

Class lists can be one name per line or the `{a, b, c}` list pasted straight from the spec.
Reference images for Tier 3 are matched by filename: `<refs>/<class>.jpg` or `<refs>/<class>/*.jpg`.
A reference may be a single icon or a photo of a whole card (icons are then extracted from it).

`contact_sheet.py IMAGE_DIR predictions.csv sheet.jpg` draws every image with the detected
cards and the predicted label, for spot-checking.

## How it works

1. **Card detection** (`spotit/cards.py`)
   * Image is downscaled to 1000 px (long side). A per-pixel "card stock" score
     `W = V - 1.2·S` (HSV) is high for bright, unsaturated paper.
   * Candidate circles come from two sources: the circular Hough transform on the
     grayscale image, and peaks of the distance transform of a thresholded `W` mask
     (the inscribed circle of each white blob; repeated peak suppression separates
     touching cards).
   * Each candidate is scored by **rim support**: the fraction of 180 angles where `W`
     just inside the circle (0.90–0.94 r) exceeds `W` just outside (1.06 r) by a margin.
     A local search over (cx, cy, r) refines each circle to maximise this score.
   * Greedy non-maximum suppression keeps the best two circles of similar radius. A second
     circle is only accepted if its visible (non-overlapped) area is mostly card stock,
     which rejects hands, tables and coloured paper.
2. **Icon extraction**
   * Each card is warped to a 640×640 patch with everything outside the disc whitened.
   * "Ink" = saturated pixels or pixels darker than a local median-filtered white level
     (handles shading). Connected components after dilation give icon boxes; two dilation
     sizes are used (coarse joins the parts of one icon, fine separates touching icons) and
     the union is kept. Slivers along the card rim are rejected.
3. **Recognition** (`spotit/matcher.py`)
   * Every crop is embedded with CLIP, averaging the embeddings of 4 rotations (icons appear
     at any orientation).
   * Text embeddings average several prompt templates ("a cartoon drawing of a {}", ...).
     Concatenated class names are split into words automatically (`fourleafclover` →
     "four leaf clover", `sanfrancisco49erslogo` → "san francisco 49ers logo") with the
     `wordsegment` unigram/bigram model, so any class list works. For the Tier 1/2 deck an
     optional file `classes/tier12_prompts.tsv` adds short visual descriptions written from
     our own deck photos (e.g. `stopsign` → "red no entry sign", `water` → "blue water drop").
   * Tier 3: reference embeddings are added to the text logits per class.
4. **Common-icon decision**. For classes *c*, crops *i* on card A and *j* on card B:

   `score(c) = max_{i,j} [ log P_A(c|i) + log P_B(c|j) + w · s · cos(e_i, e_j) ]`

   Both crops must agree on the class name, and the image-to-image term rewards pairs that
   are the same drawing. `w = 0.5` by default.
   **Overlapping cards**: rather than deciding which card is on top (unreliable for
   white-on-white rims), icons in the overlap region are given to both cards, and a pair of
   crops covering the same spot in the image is forbidden. Because a Spot-It card never
   repeats a symbol, an icon in the overlap can then only match a genuine copy on the other card.
   If only one card is visible, the most confident icon is returned.

## Development data and results

We developed only on photos we took ourselves plus other students' photos shared in the
class's public Box folder (cross-team sharing is encouraged by the spec). **No evaluation
images were used for design, training or tuning.**

| Set | Images | Accuracy |
|---|---|---|
| Our own deck photos (labelled via filename) | 12 | 12/12 |
| Shared class photos, two cards readable (hand-labelled by us) | 10 | 8/10 |

The shared set also contains 6 photos with only one card visible and 2 that are too blurry
to label by eye; those are not counted. Remaining failure mode: heavily stacked cards where
the shared icon on the lower card is mostly hidden or cut by the top card's rim.

Runtime: about 5–10 s per image on a 4-core CPU with ViT-B-16; a GPU is used if available.

## Credits

* OpenCLIP: Ilharco et al., 2021; Cherti et al., "Reproducible scaling laws for contrastive
  language-image learning", CVPR 2023. LAION-2B weights: Schuhmann et al., NeurIPS 2022.
* CLIP: Radford et al., "Learning Transferable Visual Models From Natural Language
  Supervision", ICML 2021.
* Hough circle transform (Duda & Hart, 1972), distance transform, connected components,
  Otsu thresholding: OpenCV.
* Word segmentation: `wordsegment` (Grant Jenks), based on Norvig, "Natural Language Corpus
  Data", *Beautiful Data*, 2009.
* Shared development photos: CSE 185 Fall 2026 students' public Box folder.

## Reproducing the development numbers

```bash
python run.py path/to/own_deck_photos --out dev.csv
python evaluate.py dev.csv dev_labels/own_deck_labels.csv
python run.py path/to/shared_box_photos --out shared.csv
python evaluate.py shared.csv dev_labels/shared_box_labels.csv
```
The photos themselves are not in this repository; put them in the submission zip
(the spec asks for any training/development data used).
