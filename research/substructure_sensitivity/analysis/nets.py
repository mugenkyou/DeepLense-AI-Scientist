"""Checkpoints of every architecture, and raw logits for raw count images.

``checkpoints.json`` holds the 35 SHA-256 values published in ``docs/model1_phase4_results``;
a file with any other digest is refused. GPU reduced precision (TF32) is off.
"""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from dlens.tools._saliency import load_checkpoint, randomized_model, seed_from_digest
from dlens.tools._torch_backends import _normalize_images, build_model

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

DIGESTS = json.loads((Path(__file__).parent / "checkpoints.json").read_text())
REFERENCE = "ref_cnn_ep25_mps"  # the five networks of Phases 3 and 4 of #865, and of Study B
CONFIRMATORY = ("resnet_small_s4_ep60", "c4_equiv_matched_ep60")  # the only Holm family
REPLICATION = ("cnn_medium_s4_ep60", REFERENCE)  # link to Phases 3 and 4, unadjusted
EXPLORATORY = ("hybrid_matched_256_ep60",)  # training unfinished (#731), unadjusted
DESCRIPTIVE = ("cnn_medium_s4_ep25_t4", "c4_equiv_small_ep60")
ARMS = CONFIRMATORY + REPLICATION + EXPLORATORY + DESCRIPTIVE
SEEDS = range(5)
CLASSES = ["no_sub", "cdm", "axion"]
RIDGE_SHA256 = "b50a111f1c44541b6dd576f030d9229e158b8b91ed53b0320e199f9c8af8a99b"


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def checkpoint_path(root, arm, seed):
    """``root`` holds the unpacked releases as ``v1/`` and ``v2/``."""
    root = Path(root)
    if arm == REFERENCE:
        return root / f"v1/shift360_model1_checkpoints/checkpoints/cnn_medium_s4_seed{seed}.pt"
    model = arm.rsplit("_ep", 1)[0]
    return root / f"v2/phase4_checkpoints_v2/checkpoints/{arm}/{model}_seed{seed}.pt"


class Net:
    def __init__(self, root, arm, seed, device="cpu", random=False):
        path = checkpoint_path(root, arm, seed)
        found = digest(path)
        if found != DIGESTS[arm][str(seed)]:
            raise ValueError(f"{arm} seed {seed}: unexpected SHA-256 {found}")
        self.model, arch, info = load_checkpoint(str(path), device=device)
        if info["class_names"] != CLASSES or tuple(arch.input_shape) != (150, 150):
            raise ValueError(f"{arm} seed {seed}: unexpected classes or input shape")
        if random:  # untrained weights of the same architecture, for dry runs
            self.model = randomized_model(lambda: build_model(arch, dropout=info["dropout"]),
                                          seed=seed_from_digest(found)).to(device).eval()
        self.arch, self.mean, self.std, self.device = arch, info["mean"], info["std"], device

    def logits(self, images, batch=64):
        out = []
        with torch.inference_mode():
            for i in range(0, len(images), batch):
                x = _normalize_images(np.asarray(images[i:i + batch], np.float32),
                                      self.mean, self.std)
                out.append(self.model(torch.as_tensor(x, device=self.device)[:, None])
                           .cpu().numpy())
        return np.concatenate(out).astype(np.float64)


class Ridge:
    """The radial-light baseline of #360: ring means in 3-pixel bins, then a linear map."""

    def __init__(self, root):
        path = Path(root) / "v1/shift360_model1_checkpoints/checkpoints/radial_baseline.npz"
        if digest(path) != RIDGE_SHA256:
            raise ValueError("unexpected radial_baseline.npz")
        with np.load(path) as z:
            self.p = {k: z[k] for k in z.files}

    def logits(self, images):
        p, h = self.p, 74.5
        yy, xx = np.indices((150, 150))
        ring = (np.hypot(yy - h, xx - h) // float(p["bin_width"])).astype(int).ravel()
        n = np.bincount(ring)
        x = np.array([np.bincount(ring, im.ravel().astype(float)) / n for im in images])
        k = len(p["std"])
        return (x[:, :k] - p["mean"]) / p["std"] @ p["weights"][:k] + p["weights"][k]


def log_odds(z):
    """Axion log-odds: the logit of the predicted axion probability."""
    return z[..., 2] - np.logaddexp(z[..., 0], z[..., 1])
