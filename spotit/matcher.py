"""CLIP scoring of icon crops and the common-icon decision."""
import glob
import os

import numpy as np
import torch
from PIL import Image

from .classes import TEMPLATES

torch.set_grad_enabled(False)

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


class ClipModel:
    def __init__(self, arch="ViT-B-16", pretrained="laion2b_s34b_b88k", device=None):
        import open_clip
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(arch, pretrained=pretrained)
        self.model.eval().to(self.device)
        self.tokenizer = open_clip.get_tokenizer(arch)
        self.logit_scale = float(self.model.logit_scale.exp())

    def encode_images(self, arrays, rotations=(0, 90, 180, 270), batch=64):
        # icons can be at any angle, so average the embedding over 4 rotations
        ims = []
        for a in arrays:
            pil = Image.fromarray(a)
            for r in rotations:
                ims.append(self.preprocess(pil.rotate(r, expand=True, fillcolor=(255, 255, 255))))
        feats = []
        for i in range(0, len(ims), batch):
            x = torch.stack(ims[i:i + batch]).to(self.device)
            feats.append(torch.nn.functional.normalize(self.model.encode_image(x).float(), dim=-1).cpu())
        f = torch.cat(feats).view(len(arrays), len(rotations), -1).mean(1)
        return torch.nn.functional.normalize(f, dim=-1).numpy()

    def encode_classes(self, classes, descriptions):
        out = []
        for c in classes:
            texts = [t.format(d) for d in descriptions[c] for t in TEMPLATES]
            f = self.model.encode_text(self.tokenizer(texts).to(self.device)).float()
            f = torch.nn.functional.normalize(f, dim=-1).mean(0)
            out.append(torch.nn.functional.normalize(f, dim=0).cpu().numpy())
        return np.stack(out)


def load_reference_embeddings(clip, classes, ref_dir, crop_fn=None):
    """One-shot references named <class>.png (or <class>/*.jpg etc). Optional crop_fn can be used to crop the references to a smaller size.
    Returns (R, has_ref); R[c] is the mean embedding of that class's references."""
    embs = []
    for c in classes:
        files = glob.glob(os.path.join(ref_dir, c + ".*")) + glob.glob(os.path.join(ref_dir, c, "*"))
        arrs = []
        for f in files:
            if f.lower().endswith(IMG_EXTS):
                im = np.asarray(Image.open(f).convert("RGB"))
                arrs += crop_fn(im) if crop_fn else [im]
        if arrs:
            e = clip.encode_images(arrs).mean(0)
            embs.append(e / np.linalg.norm(e))
        else:
            embs.append(None)
    has = np.array([e is not None for e in embs])
    if not has.any():
        return None, has
    dim = next(e for e in embs if e is not None).shape[0]
    R = np.stack([e if e is not None else np.zeros(dim, np.float32) for e in embs])
    return R, has


def log_softmax(x, axis=-1):
    x = x - x.max(axis, keepdims=True)
    return x - np.log(np.exp(x).sum(axis, keepdims=True))


def logsumexp(x, axis=-1):
    m = x.max(axis, keepdims=True)
    return (m + np.log(np.exp(x - m).sum(axis, keepdims=True))).squeeze(axis)


def class_logits(clip, E, T, R=None, has_ref=None, ref_weight=1.0):
    s = clip.logit_scale
    L = s * (E @ T.T)
    if R is not None and has_ref.any():
        Lr = s * (E @ R.T)
        # classes without a reference get the crop's average reference score
        Lr[:, ~has_ref] = Lr[:, has_ref].mean(1, keepdims=True)
        L = L + ref_weight * Lr
    return L


def decide(EA, EB, LA, LB, scale, pair_weight=0.5, forbid=None):
    """score(c) = max over crop pairs (i on A, j on B) of log P_A(c|i) + log P_B(c|j) + w * s * cos(e_i, e_j)"""
    PA, PB = log_softmax(LA), log_softmax(LB)
    M = scale * (EA @ EB.T)
    tot = PA[:, None, :] + PB[None, :, :] + pair_weight * M[:, :, None]
    if forbid is not None and (~forbid).any():
        tot[forbid] = -np.inf  # same physical icon seen through both circles
    flat = tot.reshape(-1, tot.shape[-1])
    scores = flat.max(0)
    c = int(scores.argmax())
    k = int(flat[:, c].argmax())
    return c, scores, divmod(k, EB.shape[0])


def deck_evidence(LA, LB, members):
    """Average log-probability (over all icon crops on both cards) that a crop belongs to each deck. Both cards in a photo come from the same deck."""
    P = log_softmax(np.concatenate([LA, LB]))
    return {d: float(logsumexp(P[:, idx], 1).mean()) for d, idx in members.items()}
