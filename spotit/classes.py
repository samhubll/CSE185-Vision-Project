"""Class lists and text prompts."""
import os
import re

CLASS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "classes")

DECKS = {
    "standard": "tier12.txt",
    "parks": "tier3_national_parks.txt",
    "49ers": "tier4_49ers.txt",
}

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
    except ImportError:
        return [token]
    if not _ws_loaded:
        wordsegment.load()
        _ws_loaded = True
    return wordsegment.segment(token)


def split_words(name):
    # e.g. fourleafclover -> four leaf clover, sanfrancisco49erslogo -> san francisco 49ers logo
    out = []
    for part in re.split(r"[-_\s]+", name):
        runs = re.findall(r"\d+|[A-Za-z]+", part)
        for k, run in enumerate(runs):
            if run.isdigit():
                out.append(run)
                continue
            words = _segment(run.lower())
            if k > 0 and runs[k - 1].isdigit() and words and words[0] in ("ers", "er", "s", "st", "nd", "rd", "th"):
                out[-1] += words.pop(0)
            for w in words:
                if w == "s" and out:
                    out[-1] += w
                else:
                    out.append(w)
    return " ".join(out)


def load_classes(path):
    # one name per line, or the {a, b, c} list copied from the spec
    with open(path) as f:
        items = re.split(r"[\n,{}]+", f.read())
    classes = []
    for c in items:
        c = c.strip()
        if c and not c.startswith("#") and c not in classes:
            classes.append(c)
    return classes


def load_decks(names=None):
    """Union of the deck class lists. Returns (classes, {deck: [class indices]}).
    Names that appear in two decks (tortoise, waterbottle) share one column."""
    classes, members = [], {}
    for deck in names or DECKS:
        idx = []
        for c in load_classes(os.path.join(CLASS_DIR, DECKS[deck])):
            if c not in classes:
                classes.append(c)
            idx.append(classes.index(c))
        members[deck] = idx
    return classes, members


def load_prompts(classes, prompt_file=None):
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
