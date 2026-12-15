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

# Kaggle / mixed evaluation set: all three decks, deck picked per image
python run.py path/to/images --refs path/to/one_shot_examples --names Lastname1 Lastname2
# -> Lastname1_Lastname2.csv
```

The run considers all 171 class names (57 standard, 57 National Parks, 57 49ers;
`tortoise` and `waterbottle` are in two decks and share one output). Reference images are
matched by filename, `<refs>/<class>.png` (any image extension, or a `<refs>/<class>/` folder),
which is how Kaggle's `one_shot_examples/` is named.

Other options: `--deck standard|parks|49ers` forces one deck, `--classes file.txt` uses a
custom list, `--out file.csv` sets the output path, `--model / --pretrained` pick any OpenCLIP
model (default `ViT-B-16` / `laion2b_s34b_b88k`), plus `--pair-weight`, `--ref-weight`, `--prompts`.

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
     `wordsegment` unigram/bigram model, so any class list works. `classes/prompts.tsv` adds
     short visual descriptions: for the standard deck written from our own deck photos
     (e.g. `stopsign` → "red no entry sign"), for National Parks written from the provided
     one-shot examples (e.g. `orchid` → "pink lady slipper orchid flower"), and for the 49ers
     deck written from the class names alone, since we have no images of it
     (e.g. `foamfinger` → "foam finger hand number one").
   * **Deck choice.** Both cards in a photo come from the same deck. For every icon crop on
     both cards we take the softmax over all 171 text classes and sum the probability falling
     in each deck; the deck with the highest average log-probability wins, and only its 57
     classes are considered in step 4. This uses the text scores only: adding the one-shot
     image similarities here would favour the Parks deck on every photo (it is the only deck
     with reference images).
   * National Parks: the cosine similarity to each class's reference image is added to the
     text logit for that class.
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

| Set                                         | Images          | Accuracy  | Deck picked correctly |
|---                                          |---              |---        |---                    |
| Our own deck photos (labelled via filename) | 12              | 12/12     | 12/12                 |
| Shared class photos, two cards readable (hand-labelled by us) | 10        | 8/10                  | 20/20 (including unlabelled) |

These numbers are with the full mixed-deck run (all 171 classes). We have no photos of the
National Parks or 49ers decks, so those paths are untested on real photos. As a plumbing
check only, we pasted the one-shot example images onto 6 mock two-card images; all 6 were
assigned to the Parks deck and answered correctly. This is optimistic (the crops are the
reference pixels themselves) and was not used to tune anything. On the 57 one-shot images
alone, text-only zero-shot accuracy within the Parks deck is 75%, which is a rough guide to
what to expect for the 49ers deck where we have names only.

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
python run.py path/to/own_deck_photos --refs path/to/one_shot_examples --out dev.csv
python evaluate.py dev.csv dev_labels/own_deck_labels.csv
python run.py path/to/shared_box_photos --refs path/to/one_shot_examples --out shared.csv
python evaluate.py shared.csv dev_labels/shared_box_labels.csv
```
The photos themselves are not in this repository; put them in the submission zip
(the spec asks for any training/development data used).
