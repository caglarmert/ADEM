"""evaladem: ADEM, the Anticipated Downstream Effect Metric. Training-free prediction of whether adding a candidate
image set to a trusted training set will improve a downstream model.

    from evaladem import evaluate
    r = evaluate("trusted/", "candidate/", output="evaladem_output")
    r["adem"], r["add"]            # the set score; True: add the candidate set

    from evaladem import ADEM, represent
    m = ADEM().fit(represent(trusted_images), trusted_labels)
    m.set_score(represent(candidate_images), candidate_labels)["adem"]
    m.image_scores(represent(candidate_images), candidate_labels)["phi"]   # per image
"""
__version__ = "0.1.0"

from .core import ADEM  # noqa: E402
from .encoders import represent, represent_files  # noqa: E402
from .data import load_folder, load_image  # noqa: E402
from .api import evaluate  # noqa: E402

__all__ = ["ADEM", "represent", "represent_files", "load_folder", "load_image", "evaluate", "__version__"]
