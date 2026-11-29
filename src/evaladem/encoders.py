"""ADEM's image representation (Eq. 2): CLIP ViT-B/32 (512-d projected image embedding) and DINOv2 ViT-S/14 (384-d
CLS token), each on the image as it is and through a Gaussian low-pass filter (standard deviation W/32, kernel size
2 ceil(3W/32) + 1, for an image of width W), every embedding scaled to unit length, the four concatenated and scaled
by 1/2. Images are resized to 224 x 224 (bicubic) for the encoders, after the filter, and embedded in full FP32 with
TF32 off, so that the scores agree across GPUs.
"""
from __future__ import annotations

import numpy as np

from .core import CLIP_DIM, DINO_DIM, unit

ENCODERS = {  # name -> (Hugging Face id, input mean, input std)
    "clip": ("openai/clip-vit-base-patch32", (0.4815, 0.4578, 0.4082), (0.2686, 0.2613, 0.2758)),
    "dino": ("facebook/dinov2-small", (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
}
_MODELS = {}


def default_device():
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def embed(images, encoder="clip", lowpass=False, batch=64, device=None):
    """Unit-length embeddings of square uint8 images (n, W, W, 3), all of the same size, by one frozen encoder."""
    import torch
    import torch.nn.functional as F
    from torchvision.transforms.functional import gaussian_blur

    device = device or default_device()
    name, mean, std = ENCODERS[encoder]
    if (encoder, device) not in _MODELS:
        import transformers
        from transformers import AutoModel, CLIPVisionModelWithProjection

        # the CLIP checkpoint also holds the text tower, which the image tower does not load: quiet that report
        transformers.logging.set_verbosity_error()
        transformers.utils.logging.disable_progress_bar()
        cls = CLIPVisionModelWithProjection if encoder == "clip" else AutoModel
        _MODELS[encoder, device] = cls.from_pretrained(name).float().to(device).eval()
    model = _MODELS[encoder, device]
    mean = torch.tensor(mean, device=device).view(1, 3, 1, 1)
    std = torch.tensor(std, device=device).view(1, 3, 1, 1)
    out = []
    tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False  # restored below
    try:
        with torch.no_grad():
            for i in range(0, len(images), batch):
                x = torch.as_tensor(np.ascontiguousarray(images[i:i + batch]), device=device)
                x = x.permute(0, 3, 1, 2).contiguous().float() / 255
                if lowpass:
                    sigma = x.shape[-1] / 32
                    x = gaussian_blur(x, 2 * int(np.ceil(3 * sigma)) + 1, sigma)
                x = F.interpolate(x, size=224, mode="bicubic", align_corners=False).clamp(0, 1)
                o = model(pixel_values=(x - mean) / std)
                out.append((o.image_embeds if encoder == "clip" else o.pooler_output).float().cpu().numpy())
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
    dim = CLIP_DIM if encoder == "clip" else DINO_DIM
    return unit(np.concatenate(out)) if out else np.zeros((0, dim), np.float32)


def represent(images, batch=64, device=None):
    """ADEM representations (n, 1792) of square uint8 images (a list of (W, W, 3) arrays, or one (n, W, W, 3)
    array); images of different sizes are embedded in groups of equal size, and the rows come back in the order
    given."""
    groups = {}
    for i, im in enumerate(images):
        groups.setdefault(im.shape, []).append(i)
    Z = np.zeros((len(images), 2 * (CLIP_DIM + DINO_DIM)), np.float32)
    for idx in groups.values():
        x = np.stack([images[i] for i in idx])
        Z[idx] = np.concatenate([embed(x, e, lowpass=lp, batch=batch, device=device)
                                 for lp in (False, True) for e in ("clip", "dino")], 1)
    return unit(Z)


def represent_files(files, batch=64, device=None, chunk=512, progress=None):
    """ADEM representations of image files (``evaladem.data.load_image``), read ``chunk`` at a time."""
    from .data import load_image

    Z = np.zeros((len(files), 2 * (CLIP_DIM + DINO_DIM)), np.float32)
    for s in range(0, len(files), chunk):
        Z[s:s + chunk] = represent([load_image(f) for f in files[s:s + chunk]], batch=batch, device=device)
        if progress:
            progress(min(s + chunk, len(files)), len(files))
    return Z
