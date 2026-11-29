"""evaluate(): score a candidate image folder against a trusted image folder, and optionally write the per-image
scores and the cleaned pool (the candidate images with phi(d) > 0, the paper's pool-cleaning rule)."""
from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import numpy as np

from . import __version__
from .core import ADEM, check_trusted
from .data import list_folder
from .encoders import default_device, represent_files


def evaluate(trusted, candidate, output=None, device=None, batch=64, pool=True, overwrite=False, log=print):
    """ADEM(candidate, trusted). Returns a dict: ``adem`` (the set score), ``add`` (adem > 0), the set-score parts,
    ``kept`` (the number of candidate images with phi(d) > 0) and ``images`` (one dict per candidate image: file,
    label, r, q, u, phi, kept). With ``output``, also writes ``scores.csv``, ``summary.json`` and, unless
    ``pool=False``, ``cleaned_pool/<label>/...`` (copies of the kept images); a non-empty ``output`` is refused unless
    ``overwrite=True``, which replaces an earlier run's results there."""
    log = log or (lambda *a, **k: None)
    tr, cd = list_folder(trusted), list_folder(candidate)
    yT, yD = np.array([c for _, c in tr]), np.array([c for _, c in cd])
    check_trusted(yT)  # before the encoders run
    out = Path(output) if output is not None else None
    if out is not None and out.exists() and any(out.iterdir()) and not overwrite:
        raise FileExistsError(f"{out} exists and is not empty (choose another output folder, or --overwrite)")
    unknown = sorted(set(yD) - set(yT))
    log(f"trusted:   {len(tr)} images, {len(set(yT))} classes ({trusted})")
    log(f"candidate: {len(cd)} images, {len(set(yD))} classes ({candidate})")
    if unknown:
        log(f"  note: candidate classes not in the trusted set count as wrong labels: {', '.join(unknown)}")
    device = device or default_device()
    log(f"working... (embedding {len(tr) + len(cd)} images on {device})")

    def step(name):
        return lambda i, n: log(f"  {name}: {i}/{n}")

    ZT = represent_files([f for f, _ in tr], batch=batch, device=device, progress=step("trusted"))
    ZD = represent_files([f for f, _ in cd], batch=batch, device=device, progress=step("candidate"))
    m = ADEM().fit(ZT, yT)
    s = m.image_scores(ZD, yD)
    res = m.set_score(ZD, yD, scores=s)
    res["add"] = res["adem"] > 0
    kept = s["phi"] > 0
    root = Path(candidate)
    res["images"] = [{"file": str(f), "label": c, "r": float(r), "q": float(q), "u": float(u), "phi": float(p),
                      "kept": bool(k)}
                     for (f, c), r, q, u, p, k in zip(cd, s["r"], s["q"], s["u"], s["phi"], kept)]
    res["kept"] = int(kept.sum())
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        shutil.rmtree(out / "cleaned_pool", ignore_errors=True)  # an earlier run's pool (overwrite=True)
        with open(out / "scores.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["file", "label", "r_task_relevance", "q_label_correctness", "u_uniqueness", "phi_utility",
                        "kept"])
            for d in res["images"]:
                w.writerow([d["file"], d["label"], f"{d['r']:.6f}", f"{d['q']:.6f}", f"{d['u']:.6f}",
                            f"{d['phi']:.6f}", int(d["kept"])])
        summary = {k: v for k, v in res.items() if k != "images"}
        summary.update({"evaladem": __version__, "trusted": str(trusted), "candidate": str(candidate),
                        "trusted_images": len(tr), "candidate_images": len(cd),
                        "settings": {"k": m.k, "alpha": m.alpha, "theta": m.theta, "mu": m.mu,
                                     "h_fraction": m.h_fraction, "prior_correction": m.prior_correction},
                        "fitted_on_T": {"probe_C": m.C_probe, "temperature": m.tau, "h": m.h,
                                        "lambda_T": m.lambda_T}})
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        if pool:
            dst = out / "cleaned_pool"
            for (f, _), k in zip(cd, kept):
                if k:
                    t = dst / f.relative_to(root)
                    t.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, t)
    return res
