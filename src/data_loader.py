"""Data loading and mask extraction utilities."""

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class PartInfo:
    name: str
    pixel_value: int
    mask: np.ndarray  # uint8 binary mask (0 or 255)
    area: int


@dataclass
class SampleData:
    name: str
    real_bgr: np.ndarray
    cad_bgr: np.ndarray
    mask_raw: np.ndarray  # 2D uint8/int32 label image
    parts: List[PartInfo]


def discover_samples(data_dir: str) -> List[Dict[str, str]]:
    """Discover sample file sets in `data_dir`.

    Supports both:
    1. Standard naming: <name>_Real.jpeg, <name>_CAD.png, <name>_Mask.png, <name>_PartNamesToPixelMap.json
    2. Workspace naming: BG_00.png, FG_00.png, Mask_00_00.bmp, 0000.json
    """
    d = Path(data_dir)
    samples = []

    # Check standard naming first
    for real_path in sorted(d.glob("*_Real.*")):
        prefix = real_path.name.split("_Real.")[0]
        cad_candidates = list(d.glob(f"{prefix}_CAD.*"))
        mask_candidates = list(d.glob(f"{prefix}_Mask.*"))
        json_candidates = list(d.glob(f"{prefix}_PartNamesToPixelMap.json"))
        if cad_candidates and mask_candidates and json_candidates:
            samples.append({
                "name": prefix,
                "real": str(real_path),
                "cad": str(cad_candidates[0]),
                "mask": str(mask_candidates[0]),
                "json": str(json_candidates[0]),
            })

    # Fallback: check workspace naming (BG_00.png, FG_00.png, Mask_00_00.bmp, 0000.json)
    if not samples:
        bg = d / "BG_00.png"
        fg = d / "FG_00.png"
        msk = d / "Mask_00_00.bmp"
        js = d / "0000.json"
        if bg.exists() and fg.exists() and msk.exists() and js.exists():
            samples.append({
                "name": "0000",
                "real": str(bg),
                "cad": str(fg),
                "mask": str(msk),
                "json": str(js),
            })

    return samples


def _extract_label_channel(mask_img: np.ndarray) -> np.ndarray:
    """Extract the 2D label map from a mask image (handles single-channel or RGB/BGR)."""
    if mask_img.ndim == 2:
        return mask_img
    # Find the channel with the most unique values (in BGR, stencil is in channel 2)
    best_c = 0
    best_n = 0
    for c in range(mask_img.shape[2]):
        n = len(np.unique(mask_img[:, :, c]))
        if n > best_n:
            best_n = n
            best_c = c
    return mask_img[:, :, best_c]


def load_sample(sample_paths: Dict[str, str], min_morph_area: int = 100) -> SampleData:
    """Load images, mask, and part mapping for a single sample."""
    real_bgr = cv2.imread(sample_paths["real"], cv2.IMREAD_COLOR)
    cad_bgr = cv2.imread(sample_paths["cad"], cv2.IMREAD_COLOR)
    mask_raw_img = cv2.imread(sample_paths["mask"], cv2.IMREAD_UNCHANGED)
    if real_bgr is None or cad_bgr is None or mask_raw_img is None:
        raise FileNotFoundError(f"Failed to load images for sample {sample_paths['name']}")

    mask_2d = _extract_label_channel(mask_raw_img)

    with open(sample_paths["json"], "r") as f:
        meta = json.load(f)

    # Support either {"0000_00.bmp": [{"Name": ..., "StencilValue": ...}]} or {"part": val}
    parts_list: List[Tuple[str, int]] = []
    if isinstance(meta, dict):
        first_val = next(iter(meta.values()))
        if isinstance(first_val, list):
            for entry in first_val:
                parts_list.append((entry["Name"], int(entry["StencilValue"])))
        else:
            for k, v in meta.items():
                parts_list.append((str(k), int(v)))

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    parts: List[PartInfo] = []
    for name, sv in parts_list:
        if sv == 0:
            continue
        binary = ((mask_2d == sv).astype(np.uint8)) * 255
        area = int((binary > 0).sum())
        if area >= min_morph_area:
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
            area = int((binary > 0).sum())
        parts.append(PartInfo(name=name, pixel_value=sv, mask=binary, area=area))

    return SampleData(
        name=sample_paths["name"],
        real_bgr=real_bgr,
        cad_bgr=cad_bgr,
        mask_raw=mask_2d,
        parts=parts,
    )
