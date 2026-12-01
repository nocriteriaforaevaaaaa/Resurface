"""Copy-detection descriptors: "is this the same footage?" (roadmap step 1).

OpenCLIP answers "what does this show?" -- two different muddy floods score ~0.88. A copy
descriptor is trained (or, for DINOv2, self-supervised) to keep the *same image* close under
crops, re-encoding, overlays and colour changes while pushing different photos of similar
scenes apart. Published copy-detection numbers (DISC21-style, strict false-match rate):
ISC21 winner 0.755, SSCD 0.712, DINOv2-B 0.650, OpenCLIP B/32 0.356.

Backends
--------
``dinov2_b`` (default, Apache-2.0)   facebook/dinov2-base, [CLS] + GeM(patch tokens), 1536-d.
``dinov2_s`` (Apache-2.0)            facebook/dinov2-small, same pooling, 768-d.
``sscd``     (RESEARCH ONLY)         Meta SSCD ResNet50 disc_mixup TorchScript, 512-d.
``isc21``    (RESEARCH ONLY)         ISC21 descriptor-track winner (lyakaap), 256-d.

SSCD and ISC21 weights were trained on DISC21 (CC BY-NC) and carry no licence for
commercial deployment. They are here as paper comparators; ``settings.copy_descriptor``
should stay on a DINOv2 backend for anything deployed.

Mirroring is handled query-side: callers embed the query frame and its horizontal flip
and keep the better score (equivalent to indexing flipped copies, at half the index size).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from src.config import settings
from src.features.openclip_embed import resolve_device
from src.features.phash import strip_solid_borders

MODELS_DIR = settings.data_dir / "models"

SSCD_URL = "https://dl.fbaipublicfiles.com/sscd-copy-detection/sscd_disc_mixup.torchscript.pt"

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class BackendInfo:
    name: str
    dim: int
    licence: str
    deployable: bool


BACKENDS = {
    "dinov2_b": BackendInfo("dinov2_b", 1536, "Apache-2.0", True),
    "dinov2_s": BackendInfo("dinov2_s", 768, "Apache-2.0", True),
    "sscd": BackendInfo("sscd", 512, "weights CC BY-NC (research only)", False),
    "isc21": BackendInfo("isc21", 256, "weights trained on CC BY-NC data (research only)", False),
    # Structure channel (roadmap step 7): SSCD on an edge map. AI restyling / cartoon filters change
    # colour and texture but keep the scene layout (ridgelines, buildings, river banks).
    "sscd_edges": BackendInfo("sscd_edges", 512, "weights CC BY-NC (research only)", False),
    # Roadmap step 8: SSCD + small residual adapter trained on synthetic restyles of archive frames
    # from NON-test incidents (scripts/train_adapter.py).
    "sscd_adapt": BackendInfo("sscd_adapt", 512, "weights CC BY-NC (research only)", False),
}

ADAPTER_PATH = settings.data_dir / "models" / "sscd_adapter.pt"


class Adapter(torch.nn.Module):
    """x -> normalize(x + W2 relu(W1 x)); initialised close to the identity."""

    def __init__(self, dim: int = 512, hidden: int = 1024):
        super().__init__()
        self.fc1 = torch.nn.Linear(dim, hidden)
        self.fc2 = torch.nn.Linear(hidden, dim)
        torch.nn.init.zeros_(self.fc2.weight)
        torch.nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.normalize(x + self.fc2(torch.relu(self.fc1(x))), dim=-1)


def apply_adapter(feats: np.ndarray) -> np.ndarray:
    ad = Adapter(feats.shape[1])
    ad.load_state_dict(torch.load(ADAPTER_PATH, map_location="cpu"))
    ad.eval()
    with torch.no_grad():
        return ad(torch.from_numpy(feats.astype(np.float32))).numpy()


def edge_view(img: Image.Image) -> Image.Image:
    """Layout-only rendering of a frame: CLAHE-normalised Canny edges, thickened, 3-channel."""
    import cv2

    g = cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2GRAY)
    h, w = g.shape
    s = 480 / max(h, w)
    if s < 1:
        g = cv2.resize(g, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(cv2.GaussianBlur(g, (5, 5), 0))
    v = float(np.median(g))
    e = cv2.Canny(g, int(max(0, 0.66 * v)), int(min(255, 1.33 * v)))
    e = cv2.dilate(e, np.ones((2, 2), np.uint8))
    return Image.fromarray(255 - e).convert("RGB")  # dark lines on white


def _to_tensor(imgs: list[Image.Image], size: int, center_crop: bool) -> torch.Tensor:
    """Resize (short side = size), optional centre crop to size x size, ImageNet-normalise."""
    out = []
    for im in imgs:
        w, h = im.size
        s = size / min(w, h)
        im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
        if center_crop:
            w, h = im.size
            l, t = (w - size) // 2, (h - size) // 2
            im = im.crop((l, t, l + size, t + size))
        a = np.asarray(im, dtype=np.float32) / 255.0
        a = (a - _IMAGENET_MEAN) / _IMAGENET_STD
        out.append(torch.from_numpy(a.transpose(2, 0, 1).astype(np.float32)))
    if not center_crop:
        # variable aspect: pad batch to the largest H, W (zeros == mean after normalisation)
        H = max(t.shape[1] for t in out)
        W = max(t.shape[2] for t in out)
        out = [torch.nn.functional.pad(t, (0, W - t.shape[2], 0, H - t.shape[1])) for t in out]
    return torch.stack(out)


def _gem(x: torch.Tensor, p: float = 3.0, dim: int = 1) -> torch.Tensor:
    return x.clamp(min=1e-6).pow(p).mean(dim=dim).pow(1.0 / p)


class _Dino:
    def __init__(self, model_id: str, device: str):
        from transformers import AutoModel

        self.model = AutoModel.from_pretrained(model_id).to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, imgs: list[Image.Image]) -> np.ndarray:
        x = _to_tensor(imgs, 224, center_crop=True).to(self.device)
        h = self.model(pixel_values=x).last_hidden_state
        cls = torch.nn.functional.normalize(h[:, 0], dim=-1)
        # GeM needs non-negative inputs; patch tokens are signed, so pool their magnitude-shifted values
        patches = h[:, 1:]
        patches = patches - patches.amin(dim=(1, 2), keepdim=True)
        gem = torch.nn.functional.normalize(_gem(patches, dim=1), dim=-1)
        return torch.cat([cls, gem], dim=-1).float().cpu().numpy()


class _Sscd:
    def __init__(self, device: str):
        path = MODELS_DIR / "sscd_disc_mixup.torchscript.pt"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.hub.download_url_to_file(SSCD_URL, str(path))
        self.model = torch.jit.load(str(path), map_location="cpu").to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, imgs: list[Image.Image]) -> np.ndarray:
        # SSCD recommends resizing the short side to 288 without cropping
        x = _to_tensor(imgs, 288, center_crop=True).to(self.device)
        return self.model(x).float().cpu().numpy()


class _Isc21:
    def __init__(self, device: str):
        from isc_feature_extractor import create_model  # pip install isc-feature-extractor

        self.model, self.preprocessor = create_model(weight_name="isc_ft_v107", device=device)
        self.device = device

    @torch.no_grad()
    def __call__(self, imgs: list[Image.Image]) -> np.ndarray:
        x = torch.stack([self.preprocessor(im) for im in imgs]).to(self.device)
        return self.model(x).float().cpu().numpy()


@lru_cache(maxsize=4)
def get_backend(name: str | None = None):
    name = name or settings.copy_descriptor
    if name not in BACKENDS:
        raise ValueError(f"unknown copy descriptor {name!r}; choose from {sorted(BACKENDS)}")
    device = resolve_device(settings.torch_device)
    if name == "dinov2_b":
        return _Dino("facebook/dinov2-base", device)
    if name == "dinov2_s":
        return _Dino("facebook/dinov2-small", device)
    if name == "sscd":
        return _Sscd(device)
    if name == "sscd_adapt":
        inner = _Sscd(device)

        def run(imgs):
            f = inner(imgs)
            f = f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-12)
            return apply_adapter(f)

        return run
    if name == "sscd_edges":
        inner = _Sscd(device)
        return lambda imgs: inner([edge_view(im) for im in imgs])
    return _Isc21("cpu" if device == "mps" else device)  # timm EfficientNet ops are flaky on MPS


def _prepare(img: Image.Image | np.ndarray | Path | str) -> Image.Image:
    if isinstance(img, (str, Path)):
        with Image.open(img) as im:
            img = im.convert("RGB")
    elif isinstance(img, np.ndarray):  # OpenCV BGR
        img = Image.fromarray(img[:, :, ::-1].copy() if img.ndim == 3 else img).convert("RGB")
    return strip_solid_borders(img)


def embed(images: list, backend: str | None = None, batch_size: int = 32, flip: bool = False) -> np.ndarray:
    """L2-normalised copy descriptors, shape (N, dim). ``flip`` embeds mirrored images."""
    model = get_backend(backend)
    feats = []
    for i in range(0, len(images), batch_size):
        batch = [_prepare(x) for x in images[i : i + batch_size]]
        if flip:
            batch = [ImageOps.mirror(b) for b in batch]
        feats.append(model(batch))
    if not feats:
        return np.zeros((0, BACKENDS[backend or settings.copy_descriptor].dim), dtype=np.float32)
    f = np.concatenate(feats).astype(np.float32)
    f /= np.linalg.norm(f, axis=1, keepdims=True) + 1e-12
    return f


def _detect_insets(bgr: np.ndarray, max_boxes: int = 2) -> list[tuple[int, int, int, int]]:
    """Axis-aligned rectangles with sharp borders (picture-in-picture insets, screen-in-screen)."""
    import cv2

    h, w = bgr.shape[:2]
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    e = cv2.dilate(cv2.Canny(g, 60, 160), np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(e, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in cnts:
        x, y, bw, bh = cv2.boundingRect(c)
        area = bw * bh / (w * h)
        if not (0.06 <= area <= 0.7) or not (1.1 <= bw / max(bh, 1) <= 2.4):
            continue
        # the contour must hug its bounding box (a rectangle), not be an arbitrary blob
        if cv2.contourArea(cv2.convexHull(c)) < 0.85 * bw * bh:
            continue
        boxes.append((area, x, y, bw, bh))
    boxes.sort(reverse=True)
    out: list[tuple[int, int, int, int]] = []
    for _, x, y, bw, bh in boxes:
        if all(abs(x - o[0]) > 0.05 * w or abs(y - o[1]) > 0.05 * h for o in out):
            out.append((x, y, bw, bh))
        if len(out) >= max_boxes:
            break
    return out


def region_crops(img) -> list[Image.Image]:
    """Sub-regions of a frame to search separately (roadmap step 5: picture-in-picture,
    split screens, screen recordings). A small inset contributes little to a whole-frame
    descriptor, so we also describe: the four 50% corners, the 60% centre, and up to two
    detected inset rectangles. The full frame is NOT included (callers already have it)."""
    pil = _prepare(img) if not isinstance(img, Image.Image) else img.convert("RGB")
    w, h = pil.size
    crops = [pil.crop((int(x * w), int(y * h), int((x + 0.5) * w), int((y + 0.5) * h)))
             for x, y in ((0, 0), (0.5, 0), (0, 0.5), (0.5, 0.5))]
    crops.append(pil.crop((int(0.2 * w), int(0.2 * h), int(0.8 * w), int(0.8 * h))))
    bgr = np.asarray(pil)[:, :, ::-1].copy()
    for x, y, bw, bh in _detect_insets(bgr):
        crops.append(pil.crop((x, y, x + bw, y + bh)))
    return crops


def copy_index_path(backend: str | None = None) -> Path:
    return settings.faiss_index_dir / f"copy_index_{backend or settings.copy_descriptor}.faiss"
