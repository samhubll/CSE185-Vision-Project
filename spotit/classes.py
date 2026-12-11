"""Class list / prompt handling. Works for any class list (Tier 1-4)."""
import os
import re

TEMPLATES = [
    "a cartoon drawing of a {}.",
    "a clipart icon of a {}.",
    "an illustration of a {} on a white background.",
    "a {} symbol from a card game.",
    "a photo of a {}.",
]

_ws_loaded = False


def _segment(token):
    global _ws_loaded
    try:
        import wordsegment
        if not _ws_loaded:
            wordsegment.load()
            _ws_loaded = True
        return wordsegment.segment(token)
    except ImportError:
        return [token]


def split_words(name):
    """'fourleafclover' -> 'four leaf clover', 'sanfrancisco49erslogo' ->
    'san francisco 49ers logo'. Uses the `wordsegment` (Norvig) unigram/bigram
    model if installed; otherwise names are used as-is."""
    out = []
    for part in re.split(r"[-_\s]+", name):
        runs = re.findall(r"\d+|[A-Za-z]+", part)
        for k, run in enumerate(runs):
            if run.isdigit():
                out.append(run)
                continue
            words = _segment(run.lower())
            # '49' + 'ers' -> '49ers'
            if k > 0 and runs[k - 1].isdigit() and words and words[0] in ("ers", "er", "s", "st", "nd", "rd", "th"):
                out[-1] += words.pop(0)
            for w in words:
                if w == "s" and out:  # 'not s' -> 'nots'
                    out[-1] += w
                else:
                    out.append(w)
    return " ".join(out)


def load_classes(path):
    with open(path) as f:
        txt = f.read()
    # accept one-per-line or a comma separated {a, b, c} list as pasted from the spec
    items = re.split(r"[\n,{}]+", txt)
    classes = []
    for c in items:
        c = c.strip()
        if c and not c.startswith("#") and c not in classes:
            classes.append(c)
    return classes


def load_prompts(classes, prompt_file=None):
    """Return {class: [descriptions]}. Defaults to auto word-split of the name."""
    desc = {c: [split_words(c)] for c in classes}
    if prompt_file and os.path.exists(prompt_file):
        with open(prompt_file) as f:
            for line in f:
                if not line.strip() or line.startswith("#"):
                    continue
                k, _, v = line.rstrip("\n").partition("\t")
                if k in desc and v.strip():
                    desc[k].append(v.strip())
    return desc
