"""Reading an image folder in the usual one-sub-folder-per-class layout:

    trusted/                 candidate/
        cat/  a.jpg ...          cat/  x.png ...
        dog/  b.jpg ...          dog/  y.png ...

The sub-folder name is the label. Each image is decoded to RGB (EXIF orientation applied), centre-cropped to a square
(as the benchmark's images are) and, if larger than ``max_side`` pixels, resized to it (bicubic) to bound time and
memory; ADEM's encoders see every image at 224 x 224 in the end.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".gif"}
MAX_SIDE = 448


def load_image(path, max_side=MAX_SIDE):
    """One image file as a square uint8 RGB array (W, W, 3), W <= max_side."""
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        w, h = im.size
        s = min(w, h)
        im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
        if s > max_side:
            im = im.resize((max_side, max_side), Image.BICUBIC)
        return np.asarray(im, np.uint8)


def list_folder(path):
    """(file, label) of every image under ``path``/<label>/, sorted; files directly in ``path``, and hidden files and
    folders (names starting with "."), are ignored."""
    root = Path(path)
    if not root.is_dir():
        raise FileNotFoundError(f"{path}: not a folder")
    items = []
    for d in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
        for f in sorted(d.rglob("*")):
            hidden = any(part.startswith(".") for part in f.relative_to(d).parts)
            if f.is_file() and f.suffix.lower() in EXTENSIONS and not hidden:
                items.append((f, d.name))
    if not items:
        raise ValueError(f"{path}: no images found in its class sub-folders (expected {path}/<class>/<image>)")
    return items


def load_folder(path, max_side=MAX_SIDE):
    """images (list of square uint8 arrays), labels (array of str), files (list of Path). Holds every image in
    memory; ``evaluate`` and the command line read the files in chunks instead."""
    items = list_folder(path)
    return [load_image(f, max_side) for f, _ in items], np.array([c for _, c in items]), [f for f, _ in items]
