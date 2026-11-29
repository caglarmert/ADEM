"""Behaviour of ADEM's scoring on synthetic representations (no encoder download): run with pytest or python."""
import numpy as np

from evaladem.core import ADEM, unit


def _data(seed=0, C=4, per=20, dim=1792):
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(C, dim))

    def draw(n_per):
        y = np.repeat(np.arange(C), n_per)
        return unit(centres[y] + 0.8 * rng.normal(size=(len(y), dim))), y

    return draw, rng


def test_signs():
    draw, rng = _data()
    ZT, yT = draw(20)
    m = ADEM().fit(ZT, yT)
    clean = m.set_score(*draw(50))["adem"]
    copy = m.set_score(ZT, yT)["adem"]
    Zm, ym = draw(50)
    wrong = m.set_score(Zm, (ym + 1) % 4)["adem"]  # every label wrong
    off = m.set_score(unit(rng.normal(size=(200, 1792))), np.repeat(np.arange(4), 50))["adem"]
    assert clean > 0, clean
    assert abs(copy) < 0.01, copy
    assert wrong < 0 and off < 0, (wrong, off)


def test_image_scores_ranges():
    draw, _ = _data(1)
    ZT, yT = draw(20)
    m = ADEM().fit(ZT, yT)
    s = m.image_scores(*draw(10))
    for k in ("r", "q", "u"):
        assert np.all((s[k] >= -1e-6) & (s[k] <= 1 + 1e-6)), k
    assert np.allclose(s["phi"], s["phi1"] - s["phi2"] - s["phi3"])
    copies = m.image_scores(ZT, yT)
    assert np.all(copies["u"] < 1e-3)  # a copy of a trusted image adds nothing new


def test_unknown_labels_and_alone():
    draw, _ = _data(2)
    ZT, yT = draw(20)
    m = ADEM().fit(ZT, yT)
    Z, y = draw(5)
    s = m.image_scores(Z, np.where(y == 0, 9, y))  # class 9 is not in T
    stray = y == 0
    assert not s["known_label"][stray].any() and np.all(s["q"][stray] == 0) and np.all(s["u"][stray] == 0)
    assert m.set_score(Z, np.where(y == 0, 9, y))["adem"] < m.set_score(Z, y)["adem"]
    alone, together = m.image_scores(Z, y, alone=True), m.image_scores(Z, y)
    assert alone["lambda"] == m.lambda_T
    assert np.all(alone["u"] >= together["u"] - 1e-9)  # alone, m(d) = 1


def test_trusted_set_check():
    draw, _ = _data(3)
    ZT, _ = draw(1)
    try:
        ADEM().fit(ZT[:3], [0, 0, 1])  # class 1 has a single image
    except ValueError:
        return
    raise AssertionError("a trusted class with one image was accepted")


if __name__ == "__main__":
    test_signs()
    test_image_scores_ranges()
    test_unknown_labels_and_alone()
    test_trusted_set_check()
    print("ok")
