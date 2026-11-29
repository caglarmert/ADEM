"""evaladem --trusted DIR --candidate DIR [--output DIR]: will adding the candidate images help a model trained on the
trusted images? Prints ADEM(candidate, trusted) and its decision, and writes the per-image scores and the cleaned pool
(the candidate images with phi(d) > 0)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="evaladem",
        description="Training-free prediction of whether adding a candidate image set to a trusted training set "
                    "will improve a model trained on it (ADEM). Both folders hold one sub-folder per class.")
    ap.add_argument("--trusted", required=True, help="trusted (correctly labeled) images: TRUSTED/<class>/<image>")
    ap.add_argument("--candidate", required=True, help="candidate images: CANDIDATE/<class>/<image>")
    ap.add_argument("--output", default="evaladem_output",
                    help="folder for scores.csv, summary.json and cleaned_pool/ (default: %(default)s)")
    ap.add_argument("--no-pool", action="store_true", help="do not copy the kept images to OUTPUT/cleaned_pool")
    ap.add_argument("--overwrite", action="store_true",
                    help="write into a non-empty output folder, replacing an earlier run's results")
    ap.add_argument("--device", help="torch device, e.g. cuda, cuda:1 or cpu (default: cuda if available)")
    ap.add_argument("--batch", type=int, default=64, help="images per encoder batch (default: %(default)s)")
    ap.add_argument("--version", action="version", version=f"evaladem {__version__}")
    a = ap.parse_args(argv)
    if a.batch < 1:
        ap.error("--batch must be at least 1")
    from .api import evaluate

    try:
        r = evaluate(a.trusted, a.candidate, output=a.output, device=a.device, batch=a.batch,
                     pool=not a.no_pool, overwrite=a.overwrite)
    except (OSError, ValueError) as e:  # a missing or unreadable folder or image, a non-empty output, too small a T
        print(f"evaladem: {e}", file=sys.stderr)
        return 2
    n, out = len(r["images"]), Path(a.output)
    print(f"\nADEM = {r['adem']:+.4f}  ->  {'add the candidate set' if r['add'] else 'do not add the candidate set'}")
    print(f"  worth {max(r['new_correct_images'], 0.0):.1f} new, correctly labeled images; "
          f"{r['expected_wrong_labels']:.1f} expected wrong labels (share of correct labels {r['lambda']:.0%}); "
          f"{100 * r['task_irrelevant_share']:.0f}% task-irrelevant")
    if a.no_pool:
        print(f"  {r['kept']} of {n} candidate images have phi(d) > 0")
    else:
        print(f"cleaned pool: the {r['kept']} of {n} candidate images with phi(d) > 0 -> {out / 'cleaned_pool'}")
    print(f"per-image scores -> {out / 'scores.csv'}; set score and settings -> {out / 'summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
