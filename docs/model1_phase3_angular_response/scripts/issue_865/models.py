"""Checkpoints and forward passes for the #865 experiments (PyTorch)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from common import SEEDS, SHAPE, file_sha256

from dlens.tools._saliency import (
    integrated_gradients,
    load_checkpoint,
    randomized_model,
    seed_from_digest,
)
from dlens.tools._torch_backends import _normalize_images, build_model

#: The five #360 checkpoints (docs/model1_reference_run/README.md) and the ridge baseline.
CHECKPOINT_SHA256 = {
    0: "9cb35eaf127f2665bd2f0ccff67be04c9d5af7d300f9ea6c08b068b9a94e9859",
    1: "3a593700dabb45f6675037ce45ff6fff787984bcc12231562c8286380afb04e8",
    2: "65f260f94a5afa2c0c538df0ecdae1126df193eb82fe33430c1bbad0578871d6",
    3: "1d261182b98d7c53df612e3934deacbfaf02f4c2cf1a3da0dfec406d911a7672",
    4: "d44311f10af530cad4bf0975f243d2c070622ca22cbc0a6907a446cdac92565e",
}
RIDGE_SHA256 = "b50a111f1c44541b6dd576f030d9229e158b8b91ed53b0320e199f9c8af8a99b"


class Net:
    """A trained (or freshly initialised) checkpoint that takes raw counts."""

    def __init__(self, checkpoints: Path, seed: int, device: str, random: bool = False):
        path = checkpoints / f"cnn_medium_s4_seed{seed}.pt"
        digest = file_sha256(path)
        if digest != CHECKPOINT_SHA256[seed]:
            raise ValueError(f"{path.name}: unexpected SHA-256 {digest}")
        self.model, arch, info = load_checkpoint(str(path), device=device)
        if random:  # as run_saliency.py: weights seeded from the checkpoint's digest
            self.model = randomized_model(
                lambda: build_model(arch, dropout=info["dropout"]),
                seed=seed_from_digest(digest)).to(device)
        self.mean, self.std, self.device = info["mean"], info["std"], device
        self.blank = self.normalise(np.zeros(SHAPE, np.float32))

    def normalise(self, x):
        return _normalize_images(np.asarray(x, np.float32), self.mean, self.std)

    def logits(self, images, batch: int = 128) -> np.ndarray:
        images = np.asarray(images)
        out = []
        with torch.no_grad():
            for i in range(0, len(images), batch):
                x = torch.as_tensor(self.normalise(images[i:i + batch]), device=self.device)
                out.append(self.model(x[:, None]).cpu().numpy())
        return np.concatenate(out).astype(np.float64)

    def ig(self, image, target: int, steps: int = 256):
        """The repository's IG with ``run_saliency.py``'s blank baseline."""
        return integrated_gradients(self.model, self.normalise(image), target,
                                    baseline=self.blank, steps=steps, batch_size=32)


def all_nets(checkpoints: Path, device: str, kinds=("trained", "random")):
    for kind in kinds:
        for seed in SEEDS:
            yield kind, seed, Net(checkpoints, seed, device, random=kind == "random")


def softmax(z) -> np.ndarray:
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)
