"""PatchCore (Roth et al., "Towards Total Recall in Industrial Anomaly Detection", CVPR 2022).

A small, readable implementation for Stage 1 (normal vs. abnormal carton).

FIT (once, normal images only, no training / back-prop):
    image -> frozen WideResNet-50-2 (ImageNet) -> one 1024-d vector per 8x8-px patch
          -> pool the vectors of all normal images -> keep 10% (greedy coreset) = memory bank
SCORE (every carton):
    image -> same patch vectors -> distance of each patch to its nearest memory-bank vector
          -> anomaly map (one value per patch) -> image score = max of the map -> compare with tau
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from PIL import Image  # noqa: F401  load Pillow before torchvision: on Windows the reverse order clashes on image DLLs
import torch
import torch.nn.functional as F
from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def greedy_coreset(feats: torch.Tensor, ratio: float, device: torch.device, proj_dim: int = 128, seed: int = 0) -> torch.Tensor:
    """Pick `ratio` of the rows of `feats` that cover the rest as well as possible (k-center greedy).

    Distances are computed on a random 128-d projection (Johnson-Lindenstrauss), as in PatchCore.
    Returns the selected row indices (on CPU).
    """
    n = feats.shape[0]
    k = max(1, int(n * ratio))
    g = torch.Generator().manual_seed(seed)
    proj = (torch.randn(feats.shape[1], proj_dim, generator=g) / math.sqrt(proj_dim)).to(device)
    z = torch.cat([feats[i:i + 65536].to(device) @ proj for i in range(0, n, 65536)])
    sq = (z * z).sum(1)  # |a - b|^2 = |a|^2 + |b|^2 - 2 a.b  (3x faster than subtracting)
    start = int(torch.randint(n, (1,), generator=g))
    selected = torch.empty(k, dtype=torch.long, device=device)
    selected[0] = start
    min_d = sq + sq[start] - 2 * (z @ z[start])  # distance of every vector to its closest selected vector
    for i in range(1, k):
        j = torch.argmax(min_d)  # the vector worst covered so far
        selected[i] = j
        torch.minimum(min_d, sq + sq[j] - 2 * (z @ z[j]), out=min_d)
    return selected.cpu()


class PatchCore:
    def __init__(self, input_size: tuple[int, int] = (1088, 744), embed_dim: int = 1024,
                 coreset_ratio: float = 0.1, device: str | None = None, seed: int = 0):
        self.input_size = tuple(input_size)  # (w, h) fed to the CNN
        self.embed_dim = embed_dim
        self.coreset_ratio = coreset_ratio
        self.seed = seed
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.backbone = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1).eval().to(self.device)
        for p in self.backbone.parameters():
            p.requires_grad_(False)  # frozen: nothing is trained
        self.mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1)
        self.memory_bank: torch.Tensor | None = None
        self.n_fit_vectors = 0

    # ---- features -------------------------------------------------------------------------
    def _to_tensor(self, img_bgr: np.ndarray) -> torch.Tensor:
        if (img_bgr.shape[1], img_bgr.shape[0]) != self.input_size:
            img_bgr = cv2.resize(img_bgr, self.input_size, interpolation=cv2.INTER_AREA)
        rgb = np.ascontiguousarray(img_bgr[:, :, ::-1])
        t = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1)[None].float() / 255.0
        return (t - self.mean) / self.std

    @torch.no_grad()
    def embed(self, img_bgr: np.ndarray) -> tuple[torch.Tensor, tuple[int, int]]:
        """Patch vectors of one image: (h*w, embed_dim) and the grid size (h, w)."""
        b = self.backbone
        x = b.maxpool(b.relu(b.bn1(b.conv1(self._to_tensor(img_bgr)))))
        f2 = b.layer2(b.layer1(x))  # 512 ch, stride 8  -> 93 x 136 for a 1088 x 744 input
        f3 = b.layer3(f2)           # 1024 ch, stride 16 -> 47 x 68
        f2 = F.avg_pool2d(f2, 3, 1, 1)  # 3x3 neighbourhood: each vector also "sees" its neighbours
        f3 = F.avg_pool2d(f3, 3, 1, 1)
        f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        f = torch.cat([f2, f3], 1)  # 1536 ch
        h, w = f.shape[-2:]
        f = f.permute(0, 2, 3, 1).reshape(h * w, -1)
        f = F.adaptive_avg_pool1d(f[:, None, :], self.embed_dim)[:, 0, :]  # 1536 -> 1024
        return f, (h, w)

    # ---- fit ------------------------------------------------------------------------------
    def fit(self, normal_images) -> None:
        feats = torch.cat([self.embed(img)[0].cpu() for img in normal_images])
        self.n_fit_vectors = feats.shape[0]
        idx = greedy_coreset(feats, self.coreset_ratio, self.device, seed=self.seed)
        self.memory_bank = feats[idx].to(self.device)

    # ---- score ----------------------------------------------------------------------------
    @torch.no_grad()
    def anomaly_map(self, img_bgr: np.ndarray, chunk: int = 2048) -> np.ndarray:
        """Distance of every patch to its nearest normal patch, shape (h, w)."""
        assert self.memory_bank is not None, "call fit() or load() first"
        f, (h, w) = self.embed(img_bgr)
        d = torch.empty(f.shape[0], device=self.device)
        for i in range(0, f.shape[0], chunk):
            d[i:i + chunk] = torch.cdist(f[i:i + chunk], self.memory_bank).min(1).values
        return d.view(h, w).cpu().numpy()

    def predict(self, img_bgr: np.ndarray) -> tuple[float, np.ndarray]:
        """(image score, anomaly map). The image is abnormal if score >= tau."""
        m = self.anomaly_map(img_bgr)
        return float(m.max()), m

    # ---- save / load ----------------------------------------------------------------------
    def save(self, path: str, **extra) -> None:
        torch.save(dict(memory_bank=self.memory_bank.cpu(), input_size=self.input_size,
                        embed_dim=self.embed_dim, coreset_ratio=self.coreset_ratio,
                        n_fit_vectors=self.n_fit_vectors, **extra), path)

    def load(self, path: str) -> dict:
        ckpt = torch.load(path, map_location="cpu")
        self.input_size, self.embed_dim = tuple(ckpt["input_size"]), ckpt["embed_dim"]
        self.coreset_ratio, self.n_fit_vectors = ckpt["coreset_ratio"], ckpt["n_fit_vectors"]
        self.memory_bank = ckpt["memory_bank"].to(self.device)
        return ckpt


HEAT_RGB = (236, 70, 71)  # one-hue red wash


def heat_overlay(img_bgr: np.ndarray, amap: np.ndarray, lo: float, hi: float, tau: float) -> np.ndarray:
    """Picture for explanation only: grey carton + red wash where patches are far from every normal
    patch (transparent below `lo`, full red at `hi`); dark outline = patches with score >= tau. Returns RGB."""
    h, w = img_bgr.shape[:2]
    grey = cv2.cvtColor(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2RGB).astype(np.float32) / 255
    up = cv2.resize(amap, (w, h), interpolation=cv2.INTER_LINEAR)
    a = np.clip((cv2.GaussianBlur(up, (0, 0), 3) - lo) / (hi - lo), 0, 1)[..., None] * 0.85
    out = (grey * (1 - a) + np.array(HEAT_RGB, np.float32) / 255 * a) * 255
    out = np.ascontiguousarray(out.astype(np.uint8))
    cnts, _ = cv2.findContours((up >= tau).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, (25, 25, 25), max(2, w // 400))
    return out
