"""ADEM, the Anticipated Downstream Effect Metric: will adding a candidate image set D to a trusted set T improve a
model trained on T? Training-free; every quantity is computed against T alone. Notation as in the paper.

Each candidate image d (label y(d)) gets three image-level properties:

  r(d)  task relevance      min(1, p(d) / alpha), p(d) the conformal p-value of its mean similarity to its k nearest
                            trusted images, ranked among the trusted images' own leave-one-out values (Eqs. 4-6)
  q(d)  label correctness   the probability that its label is right (Eq. 8): a linear probe on T's low-pass views
                            gives l(d) (with T's class prior removed, Eq. 7), and the share of correct labels lambda
                            of D is estimated by EM (Eq. 9); a single image uses lambda_T, T's own estimate
  u(d)  uniqueness          (1 - kappa_max(d)) / m(d): the part of d not covered by T, shared among its near-copies
                            in D (Eqs. 10-12)

and an image utility in units of one new, correctly labeled image (Eq. 13):

  phi(d) = r q u  -  theta r (1 - q)  -  mu (1 - r),        theta = 3, mu = 1/2

The set score sums each part per class c (Eq. 14):

  ADEM(D, T) = (1 / C) sum_c [ log(1 + Phi_c1 / N_c^T)  -  (Phi_c2 + Phi_c3) / (N_c^T + N_c^D) ]

with Phi_c1 = sum of r q u, Phi_c2 = theta * sum of r (1 - q), Phi_c3 = mu * sum of (1 - r) over D's images of
class c. ADEM > 0: add D; ADEM <= 0: do not add. A candidate whose label T does not have gets l(d) = 0 (so q = 0
and u = 0) and counts in the set score as a wrong label, spread over the classes.
"""
from __future__ import annotations

import numpy as np

CLIP_DIM, DINO_DIM = 512, 384
# Z = [clip raw, dino raw, clip low-pass, dino low-pass] (Eq. 2); the label probe reads the last VIEWS columns, the
# low-pass views
VIEWS = CLIP_DIM + DINO_DIM


def unit(Z):
    """Rows scaled to unit length."""
    Z = np.asarray(Z, np.float32)
    return Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)


def check_trusted(y):
    """Raise ValueError unless the trusted labels y have at least two classes and at least two images per class."""
    _, n = np.unique(np.asarray(y), return_counts=True)
    if len(n) < 2 or n.min() < 2:
        raise ValueError("the trusted set needs at least two classes and at least two images per class")


def _topk_mean(S, k):
    """Row-wise mean of the k largest entries, ignoring -inf (a leave-one-out hole)."""
    k = int(min(max(k, 1), S.shape[1]))
    top = -np.partition(-S, k - 1, axis=1)[:, :k]
    fin = np.isfinite(top)
    return np.where(fin, top, 0).sum(1) / np.maximum(fin.sum(1), 1)


def _log_softmax(X):
    X = X - X.max(1, keepdims=True)
    return X - np.log(np.exp(X).sum(1, keepdims=True))


def _logits(model, X):
    """Class logits of a fitted scikit-learn linear model (a two-class model returns one column)."""
    s = model.decision_function(X)
    return np.c_[-s / 2, s / 2] if s.ndim == 1 else s


class ADEM:
    """``fit`` on the trusted set T, then ``image_scores`` / ``set_score`` for any candidate set D.

    Z are ADEM representations (``evaladem.represent``, or any rows whose last ``probe_dims`` columns are what the
    label probe should read); y are labels of any hashable type.

    k                 trusted neighbours of task relevance (Eq. 4)
    alpha             task-relevance tolerance (Eq. 6)
    theta, mu         costs of a wrong label and of a task-irrelevant image, in new correctly labeled images (Eq. 13)
    h_fraction        the kernel scale h as a fraction of T's median same-class nearest-neighbour distance (Eq. 10)
    prior_correction  remove T's class prior from the probe (Eq. 7); no effect on a class-balanced T
    probe_dims        the label probe reads the last ``probe_dims`` columns of Z (the low-pass views); None: all
    """

    def __init__(self, k=10, alpha=0.05, theta=3.0, mu=0.5, h_fraction=0.25, prior_correction=True,
                 probe_dims=VIEWS):
        self.k, self.alpha, self.theta, self.mu, self.h_fraction = k, alpha, theta, mu, h_fraction
        self.prior_correction, self.probe_dims = prior_correction, probe_dims

    def _probe_view(self, Z):
        return unit(Z[:, -self.probe_dims:]) if self.probe_dims else Z

    # --------------------------------------------------------------------------------------------------- fit
    def fit(self, Z, y):
        """Everything that depends only on T: the probe, its temperature, the reference values of task relevance,
        the kernel scale h and lambda_T."""
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold

        check_trusted(y)
        self.Z, self.y = unit(Z), np.asarray(y)
        self.X = self._probe_view(self.Z)
        self.classes = np.unique(self.y)
        self.N = np.array([(self.y == c).sum() for c in self.classes], float)
        S = self.Z @ self.Z.T
        np.fill_diagonal(S, -np.inf)  # leave-one-out: each trusted image against the rest of T
        col = np.searchsorted(self.classes, self.y)
        taus = np.geomspace(1e-3, 30.0, 90)
        # regularisation strength and temperature: out-of-fold likelihood of T's labels, stratified folds
        # (five, or as many as the smallest class has images)
        folds = StratifiedKFold(int(min(5, self.N.min())), shuffle=True, random_state=0)
        best = (-np.inf, None, None)
        for C in (0.3, 1.0, 3.0, 10.0, 30.0):
            oof = np.zeros((len(self.y), len(self.classes)))
            for tr, te in folds.split(self.X, self.y):
                oof[te] = _logits(LogisticRegression(C=C, max_iter=3000).fit(self.X[tr], self.y[tr]), self.X[te])
            ll = max((_log_softmax(oof / t)[np.arange(len(col)), col].mean(), t) for t in taus)
            if ll[0] > best[0]:
                best = (ll[0], C, oof)
        _, self.C_probe, logits = best
        self.probe = LogisticRegression(C=self.C_probe, max_iter=3000).fit(self.X, self.y)
        ll = [_log_softmax(logits / t)[np.arange(len(col)), col].mean() for t in taus]
        self.tau = float(taus[int(np.argmax(ll))])
        # task relevance: one reference value per trusted image, S(t, T \ t) (Eq. 4, leave-one-out)
        self.reference = np.sort(_topk_mean(S, self.k))
        # uniqueness: h, a quarter of the median distance of a trusted image to its nearest same-class trusted image
        same = self.y[:, None] == self.y[None, :]
        nn = np.where(same, S, -np.inf).max(1)
        self.h = self.h_fraction * float(np.median(1 - nn[np.isfinite(nn)]))
        # lambda_T: the share of correct labels of T itself, by the same EM on its out-of-fold probabilities
        p = np.exp(_log_softmax(logits / self.tau))[np.arange(len(col)), col]
        self.lambda_T = self._em(p, np.ones(len(p)))
        return self

    def label_probs(self, Z):
        """P(class | image) of the probe, T's class prior removed (Eq. 7)."""
        prior = np.log(self.N / self.N.sum()) if self.prior_correction else 0.0
        return np.exp(_log_softmax(_logits(self.probe, self._probe_view(unit(Z))) / self.tau - prior))

    def _em(self, l, r, start=0.5, pseudo=2.0):
        """The share of correct labels lambda (Eq. 9): EM from 1/2, each image weighted by r, one imaginary correct
        and one imaginary wrong label."""
        wrong = (1 - l) / max(len(self.classes) - 1, 1)
        lam = start
        for _ in range(500):
            q = lam * l / np.maximum(lam * l + (1 - lam) * wrong, 1e-12)
            new = ((r * q).sum() + pseudo * start) / (r.sum() + pseudo)
            if abs(new - lam) < 1e-7:
                break
            lam = new
        return float(lam)

    # ---------------------------------------------------------------------------------------- image scores
    def image_scores(self, Z, y, alone=False):
        """r, q, u and phi of every candidate image, with D = all rows of Z. ``alone=True`` scores each image as the
        only candidate: lambda = lambda_T and m(d) = 1."""
        Z, y = unit(Z), np.asarray(y)
        n, C = len(Z), len(self.classes)
        A = Z @ self.Z.T
        # task relevance (Eqs. 4-6)
        p = (1 + np.searchsorted(self.reference, _topk_mean(A, self.k), "right")) / (len(self.reference) + 1)
        r = np.minimum(1.0, p / self.alpha)
        # label correctness (Eqs. 7-9)
        col = np.searchsorted(self.classes, y).clip(0, C - 1)
        known = self.classes[col] == y
        l = np.where(known, self.label_probs(Z)[np.arange(n), col], 0.0)
        lam = self.lambda_T if (alone or n == 0) else self._em(l, r)
        wrong = (1 - l) / max(C - 1, 1)
        q = lam * l / np.maximum(lam * l + (1 - lam) * wrong, 1e-12)
        # uniqueness (Eqs. 10-12), within each class
        u = np.zeros(n)
        for c in np.unique(y[known]):
            i = np.flatnonzero(known & (y == c))
            kappa_max = np.exp(-(1 - A[i][:, self.y == c].max(1)) / self.h)
            m = np.ones(len(i))
            for s in range(0, 0 if alone else len(i), 2048):  # soft count of near-copies in D, itself included
                m[s:s + 2048] = np.exp(-(1 - Z[i[s:s + 2048]] @ Z[i].T) / self.h).sum(1)
            u[i] = (1 - kappa_max) / m
        phi1, phi2, phi3 = r * q * u, self.theta * r * (1 - q), self.mu * (1 - r)
        return {"r": r, "q": q, "u": u, "phi": phi1 - phi2 - phi3, "phi1": phi1, "phi2": phi2, "phi3": phi3,
                "l": l, "p": p, "known_label": known, "lambda": float(lam)}

    # -------------------------------------------------------------------------------------------- set score
    def set_score(self, Z, y, scores=None):
        """ADEM(D, T) (Eq. 14) and its parts. > 0: adding D should help."""
        s = scores or self.image_scores(Z, y)
        y = np.asarray(y)
        r, q, u = s["r"], s["q"], s["u"]
        cls = [y == c for c in self.classes]
        n_D = np.array([m.sum() for m in cls], float)
        new = np.array([(r * q * u)[m].sum() for m in cls])  # Phi_c1
        wrong = np.array([(r * (1 - q))[m].sum() for m in cls])  # Phi_c2 / theta
        off = np.array([(1 - r)[m].sum() for m in cls])  # Phi_c3 / mu
        stray = (~s["known_label"]).sum() / len(self.classes)  # labels T does not have, spread over the classes
        gain = np.log1p(new / self.N)
        harm = (self.theta * (wrong + stray) + self.mu * off) / (self.N + n_D + stray)
        return {"adem": float(np.mean(gain - harm)), "gain": float(gain.mean()), "harm": float(harm.mean()),
                "new_correct_images": float(new.sum()),
                "expected_wrong_labels": float(wrong.sum() + stray * len(n_D)),
                "task_irrelevant_share": float(np.mean(1 - r)) if len(r) else 0.0,
                "lambda": s["lambda"], "uniqueness_mean": float(u.mean()) if len(u) else 0.0,
                "per_class": {str(c): float(g - h) for c, g, h in zip(self.classes, gain, harm)}}
