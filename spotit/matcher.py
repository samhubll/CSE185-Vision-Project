"""CLIP-based scoring of icon crops and the two-card common-icon decision."""
import glob
import os

import numpy as np
import torch
from PIL import Image

from .classes import TEMPLATES

torch.set_grad_enabled(False)


class ClipModel:
    def __init__(self, arch="ViT-L-14", pretrained="datacomp_xl_s13b_b90k", device=None):
        import open_clip
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(arch, pretrained=pretrained)
        self.model.eval().to(self.device)
        self.tokenizer = open_clip.get_tokenizer(arch)
        self.logit_scale = float(self.model.logit_scale.exp())

    def encode_images(self, arrays, rotations=(0, 90, 180, 270), batch=64):
        """Embed RGB uint8 arrays; average over rotations (icons appear at any angle)."""
        if not arrays:
            return np.zeros((0, self.model.visual.output_dim if hasattr(self.model.visual, "output_dim") else 768), np.float32)
        ims = []
        for a in arrays:
            pil = Image.fromarray(a)
            for r in rotations:
                ims.append(self.preprocess(pil.rotate(r, expand=True, fillcolor=(255, 255, 255))))
        feats = []
        for i in range(0, len(ims), batch):
            x = torch.stack(ims[i:i + batch]).to(self.device)
            f = self.model.encode_image(x).float()
            feats.append(torch.nn.functional.normalize(f, dim=-1).cpu())
        f = torch.cat(feats).view(len(arrays), len(rotations), -1).mean(1)
        return torch.nn.functional.normalize(f, dim=-1).numpy()

    def encode_classes(self, classes, descriptions):
        out = []
        for c in classes:
            texts = [t.format(d) for d in descriptions[c] for t in TEMPLATES]
            tok = self.tokenizer(texts).to(self.device)
            f = torch.nn.functional.normalize(self.model.encode_text(tok).float(), dim=-1).mean(0)
            out.append(torch.nn.functional.normalize(f, dim=0).cpu().numpy())
        return np.stack(out)


def load_reference_embeddings(clip, classes, ref_dir, crop_fn=None):
    """One-shot references: <ref_dir>/<class>.<ext> or <ref_dir>/<class>/*.<ext>.

    Returns (R, has_ref) where R[c] is the mean reference embedding.
    `crop_fn` can turn a reference photo into icon crops (if it is a full card).
    """
    R = np.zeros((len(classes), 0), np.float32)
    embs, has = [], []
    for c in classes:
        files = [f for f in glob.glob(os.path.join(ref_dir, c + ".*")) + glob.glob(os.path.join(ref_dir, c, "*"))
                 if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))]
        arrs = []
        for f in files:
            im = np.asarray(Image.open(f).convert("RGB"))
            arrs += crop_fn(im) if crop_fn else [im]
        if arrs:
            e = clip.encode_images(arrs).mean(0)
            embs.append(e / np.linalg.norm(e))
            has.append(True)
        else:
            embs.append(None)
            has.append(False)
    dim = next((e.shape[0] for e in embs if e is not None), 0)
    R = np.stack([e if e is not None else np.zeros(dim, np.float32) for e in embs]) if dim else None
    return R, np.array(has)


def log_softmax(x, axis=-1):
    x = x - x.max(axis, keepdims=True)
    return x - np.log(np.exp(x).sum(axis, keepdims=True))


def class_logits(clip, E, T, R=None, has_ref=None, ref_weight=1.0):
    """Per-crop class logits from text (zero-shot) and optional one-shot refs."""
    s = clip.logit_scale
    L = s * (E @ T.T)
    if R is not None and has_ref is not None and has_ref.any():
        Lr = s * (E @ R.T)
        # classes without a reference get a neutral value (the crop's mean
        # reference logit), so image-image and image-text scales never mix
        Lr[:, ~has_ref] = Lr[:, has_ref].mean(1, keepdims=True)
        L = L + ref_weight * Lr
    return L


def decide(EA, EB, LA, LB, scale, pair_weight=1.0, forbid=None):
    """Choose the common class.

    score(c) = max_{i in A, j in B} [ logP_A(c|i) + logP_B(c|j) + w * s * cos(e_i, e_j) ]

    The image-image term rewards pairs of crops that look alike (the shared
    icon is the *same drawing* at a different scale/rotation) and the text
    terms ask both crops to agree on the class name.
    Returns (best_class_index, scores, (i, j) best pair).
    """
    PA, PB = log_softmax(LA), log_softmax(LB)  # (nA, C), (nB, C)
    M = scale * (EA @ EB.T)                  # (nA, nB)
    tot = PA[:, None, :] + PB[None, :, :] + pair_weight * M[:, :, None]
    if forbid is not None and (~forbid).any():
        tot[forbid] = -np.inf  # same physical icon seen through both (overlapping) circles
    flat = tot.reshape(-1, tot.shape[-1])
    scores = flat.max(0)
    c = int(scores.argmax())
    k = int(flat[:, c].argmax())
    return c, scores, divmod(k, EB.shape[0])
