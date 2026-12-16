"""Pairwise outfit-compatibility scoring on fine-tuned UniFashion embeddings.

Design inspired by Chang et al. (2025), "Using Large Multimodal Models to
Predict Outfit Compatibility" (Decision Support Systems,
doi:10.1016/j.dss.2025.114457): a garment is represented by both visual and
textual evidence, and the compatibility decision uses both modalities.

Adaptation used in this thesis (not a reproduction of the paper):
* No large multimodal model is called. Each garment gets a deterministic,
  role-specific English description built from DeepFashion-MultiModal
  attribute labels (category, sleeve/length, fabric, pattern, neckline).
* Both the crop image and the description are encoded by the UniFashion
  Q-Former fine-tuned on FashionIQ for 90,000 updates (step90000).
* A pair (top, bottom) is summarised by four similarities: image-image,
  text-text and the two cross-modal directions. A small L2-regularised
  logistic model is fitted only on the calibration pairs.

This module is NumPy-only so the scoring/evaluation can be re-run on CPU
from the saved embeddings without the checkpoint or a GPU.
"""
from __future__ import annotations

import contextlib
import datetime as _dt
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# DeepFashion-MultiModal label maps (official README; same maps as the
# week-42 attribute-retrieval notebook).
# ---------------------------------------------------------------------------
SLEEVE = {0: "sleeveless", 1: "short-sleeve", 2: "medium-sleeve",
          3: "long-sleeve", 4: "not-long-sleeve", 5: None}
LOWER_LENGTH = {0: "three-point", 1: "medium-short", 2: "three-quarter",
                3: "long", 4: None}
NECKLINE = {0: "v-shape", 1: "square", 2: "round", 3: "standing", 4: "lapel",
            5: "suspenders", 6: None}
FABRIC = {0: "denim", 1: "cotton", 2: "leather", 3: "furry", 4: "knitted",
          5: "chiffon", 6: "other", 7: None}
PATTERN = {0: "floral", 1: "graphic", 2: "striped", 3: "pure-color",
           4: "lattice", 5: "other", 6: "color-block", 7: None}
# shape_anno_all.txt column indices
SHAPE_SLEEVE, SHAPE_LOWER_LENGTH, SHAPE_NECKLINE = 0, 1, 9
# fabric_ann.txt / pattern_ann.txt columns: upper, lower, outer
UPPER, LOWER = 0, 1

CATEGORY_NOUN = {
    "tees_tanks": "tee or tank top", "graphic_tees": "graphic tee",
    "blouses_shirts": "blouse or shirt", "shirts_polos": "shirt or polo",
    "sweaters": "sweater", "sweatshirts_hoodies": "sweatshirt or hoodie",
    "cardigans": "cardigan", "jackets_coats": "jacket or coat",
    "jackets_vests": "jacket or vest", "shorts": "shorts", "pants": "pants",
    "skirts": "skirt", "denim": "denim bottom", "leggings": "leggings",
}

PAIR_FEATURES = ("s_image", "s_text", "s_image_text", "s_text_image")


def sha256_file(path, normalize_newlines=False):
    """SHA-256 of a file; optionally hash CRLF-normalised (LF) bytes.

    Git on Windows checks text files out with CRLF, while manifests written
    on Colab hash LF bytes. Normalising makes both checkouts verifiable.
    """
    data = Path(path).read_bytes()
    if normalize_newlines:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for s in self.streams:
            s.write(text)
            s.flush()
        return len(text)

    def flush(self):
        for s in self.streams:
            s.flush()


@contextlib.contextmanager
def terminal_log(folder, experiment):
    """Mirror stdout/stderr into `<folder>/<YYYYMMDD-HHMMSS>-<experiment>.txt`.

    Follows the advisor's rule of keeping a live run log named date-time-exK.txt.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{_dt.datetime.now().strftime('%Y%m%d-%H%M%S')}-{experiment}.txt"
    with path.open("w", encoding="utf-8") as handle:
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = _Tee(old_out, handle), _Tee(old_err, handle)
        try:
            print(f"[log] {path.name} | started {_dt.datetime.now().isoformat(timespec='seconds')}")
            print(f"[log] command: {' '.join(sys.argv)}")
            yield path
            print(f"[log] finished {_dt.datetime.now().isoformat(timespec='seconds')}")
        finally:
            sys.stdout, sys.stderr = old_out, old_err


# ---------------------------------------------------------------------------
# Item descriptions
# ---------------------------------------------------------------------------
def parse_label_file(path):
    """Read a DeepFashion-MultiModal label file: `<image> v0 v1 ...` per line."""
    labels = {}
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) < 2:
            raise ValueError(f"{path}:{line_no}: expected an image name and labels")
        if parts[0] in labels:
            raise ValueError(f"{path}:{line_no}: duplicate image {parts[0]}")
        labels[parts[0]] = [int(x) for x in parts[1:]]
    return labels


def _lookup(table, labels, image, column):
    row = labels.get(image) if labels is not None else None
    if row is None or column >= len(row):
        return None
    return table.get(row[column])


def describe_item(role, category, gender, image, shape=None, fabric=None, pattern=None):
    """Return (description, n_attributes) for one garment crop.

    Only the attributes of the garment's own role are used (upper garment for
    tops, lower garment for bottoms). Missing/NA labels are omitted, so the
    shortest description is "<gender> <category>".
    """
    if role not in ("top", "bottom"):
        raise ValueError(f"Unknown role: {role}")
    noun = CATEGORY_NOUN.get(str(category).lower(), str(category).replace("_", " ").lower())
    who = {"MEN": "men's", "WOMEN": "women's"}.get(str(gender).upper(), "")
    column = UPPER if role == "top" else LOWER
    shape_value = (_lookup(SLEEVE, shape, image, SHAPE_SLEEVE) if role == "top"
                   else _lookup(LOWER_LENGTH, shape, image, SHAPE_LOWER_LENGTH))
    fabric_value = _lookup(FABRIC, fabric, image, column)
    pattern_value = _lookup(PATTERN, pattern, image, column)
    neckline = _lookup(NECKLINE, shape, image, SHAPE_NECKLINE) if role == "top" else None

    head = " ".join(x for x in (who, shape_value, noun) if x)
    details = []
    if pattern_value:
        details.append(f"{pattern_value} pattern")
    if fabric_value:
        details.append(f"{fabric_value} fabric")
    text = head + (" with " + " and ".join(details) if details else "")
    if neckline:
        text += f", {neckline} neckline"
    n_attributes = sum(v is not None for v in (shape_value, fabric_value, pattern_value, neckline))
    return text, n_attributes


# ---------------------------------------------------------------------------
# Locked evaluation pairs (built by the teammate in notebooks/50_6_Fashion_
# Compatibility_Evaluation.ipynb; never re-sampled or edited here)
# ---------------------------------------------------------------------------
PAIR_FILES = {"calibration": "calibration_pairs.csv", "held-out": "held_out_pairs.csv"}
MANIFEST_KEYS = {"calibration": "calibration_sha256", "held-out": "held_out_sha256"}


def load_locked_pairs(pairs_dir):
    """Read calibration/held-out pairs and verify them against the locked manifest."""
    import pandas as pd

    pairs_dir = Path(pairs_dir)
    manifest = json.loads((pairs_dir / "evaluation_manifest.json").read_text(encoding="utf-8"))
    out = {}
    for split, name in PAIR_FILES.items():
        path = pairs_dir / name
        observed = sha256_file(path, normalize_newlines=True)
        if observed != manifest[MANIFEST_KEYS[split]]:
            raise ValueError(f"{name} differs from the locked manifest ({observed})")
        frame = pd.read_csv(path, dtype={"id_a": str, "id_b": str, "pair_id": str})
        if not frame.pair_id.is_unique or set(frame.split) != {split} or set(frame.label) != {0, 1}:
            raise ValueError(f"{name}: invalid pair ids, split or labels")
        out[split] = frame.reset_index(drop=True)
    cal, test = out["calibration"], out["held-out"]
    cal_items = set(cal.hash_a) | set(cal.hash_b)
    test_items = set(test.hash_a) | set(test.hash_b)
    cal_products = set(cal.id_a) | set(cal.id_b)
    test_products = set(test.id_a) | set(test.id_b)
    if cal_items & test_items or cal_products & test_products:
        raise ValueError("Calibration and held-out share crops or products")
    return out


def build_item_table(pairs, crop_review, shape=None, fabric=None, pattern=None):
    """One row per crop used by any locked pair, with its role-specific description."""
    import pandas as pd

    accepted = crop_review[crop_review.decision == "accept"].set_index("crop_hash")
    rows = []
    for split, frame in pairs.items():
        for side, role in (("a", "top"), ("b", "bottom")):
            for key, crop_path in zip(frame[f"hash_{side}"], frame[f"path_{side}"]):
                if key not in accepted.index:
                    raise ValueError(f"Crop {key} is not an accepted crop in crop_review.csv")
                info = accepted.loc[key]
                if info.role != role:
                    raise ValueError(f"Crop {key} is used as {role} but reviewed as {info.role}")
                rows.append({"key": key, "split": split, "role": role, "image": info.image,
                             "product_id": str(info.product_id), "gender": info.gender,
                             "category": info.category,
                             "crop_file": Path(str(crop_path).replace("\\", "/")).name})
    items = pd.DataFrame(rows).drop_duplicates("key").sort_values("key").reset_index(drop=True)
    described = [describe_item(r.role, r.category, r.gender, r.image, shape, fabric, pattern)
                 for r in items.itertuples()]
    items["description"] = [d[0] for d in described]
    items["n_attributes"] = [d[1] for d in described]
    return items


# ---------------------------------------------------------------------------
# Embedding bank
# ---------------------------------------------------------------------------
def l2_normalize(x, axis=-1, eps=1e-12):
    x = np.asarray(x, dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=axis, keepdims=True), eps)


class ItemBank:
    """Fine-tuned UniFashion embeddings for every crop, keyed by crop SHA-256.

    image_tokens: (n, 32, d) L2-normalised projected Q-former query tokens.
    text:         (n, d) L2-normalised projected [CLS] caption feature.
    image:        (n, d) L2-normalised mean of the image tokens.
    """

    def __init__(self, keys, image_tokens, text):
        keys = [str(k) for k in keys]
        if len(keys) != len(set(keys)):
            raise ValueError("Duplicate item keys")
        tokens = np.asarray(image_tokens, dtype=np.float64)
        text = np.asarray(text, dtype=np.float64)
        if tokens.ndim != 3 or text.ndim != 2 or len(tokens) != len(keys) or len(text) != len(keys):
            raise ValueError("Expected tokens (n, q, d) and text (n, d) aligned with keys")
        if tokens.shape[2] != text.shape[1]:
            raise ValueError("Image and text embeddings must share one projection space")
        if not (np.isfinite(tokens).all() and np.isfinite(text).all()):
            raise ValueError("Non-finite embeddings")
        self.keys = keys
        self.index = {k: i for i, k in enumerate(keys)}
        self.image_tokens = l2_normalize(tokens)
        self.text = l2_normalize(text)
        self.image = l2_normalize(self.image_tokens.mean(axis=1))

    @classmethod
    def from_npz(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(data["keys"].tolist(), data["image_tokens"], data["text"])

    def rows(self, keys):
        missing = [k for k in keys if str(k) not in self.index]
        if missing:
            raise KeyError(f"{len(missing)} items have no embedding, e.g. {missing[:3]}")
        return np.array([self.index[str(k)] for k in keys], dtype=int)


def pair_similarities(bank, keys_a, keys_b):
    """Four multimodal similarities for each (a, b) pair.

    s_image      cosine of mean-pooled image embeddings
    s_text       cosine of the two description embeddings
    s_image_text max over b's image tokens of <text_a, token> (UniFashion's
                 text-to-image scoring rule: max query-token similarity)
    s_text_image same in the opposite direction (text_b vs a's image tokens)
    """
    ia, ib = bank.rows(keys_a), bank.rows(keys_b)
    s_image = np.einsum("nd,nd->n", bank.image[ia], bank.image[ib])
    s_text = np.einsum("nd,nd->n", bank.text[ia], bank.text[ib])
    s_image_text = np.einsum("nd,nqd->nq", bank.text[ia], bank.image_tokens[ib]).max(axis=1)
    s_text_image = np.einsum("nd,nqd->nq", bank.text[ib], bank.image_tokens[ia]).max(axis=1)
    return np.stack([s_image, s_text, s_image_text, s_text_image], axis=1)


def image_pair_features(bank, keys_a, keys_b):
    """[|a-b|, a*b] of pooled image embeddings (same form as the FashionCLIP baseline)."""
    a, b = bank.image[bank.rows(keys_a)], bank.image[bank.rows(keys_b)]
    return np.concatenate([np.abs(a - b), a * b], axis=1)


# ---------------------------------------------------------------------------
# Scorers
# ---------------------------------------------------------------------------
def _sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))


class LogisticModel:
    """Binary logistic regression with an L2 penalty on weights only.

    Objective (same as scikit-learn's lbfgs solver, intercept unpenalised):
        0.5 * ||w||^2 + C * sum_i logloss(y_i, sigmoid(x_i.w + b))
    Solved with damped Newton iterations; deterministic, no random state.
    """

    def __init__(self, C=1.0, standardize=False, max_iter=100, tol=1e-10):
        if C <= 0:
            raise ValueError("C must be positive")
        self.C, self.standardize, self.max_iter, self.tol = float(C), bool(standardize), max_iter, tol
        self.mean_ = self.scale_ = self.coef_ = None
        self.intercept_ = 0.0
        self.n_iter_ = 0

    def _transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        return (X - self.mean_) / self.scale_ if self.standardize else X

    def _loss(self, Xa, y, theta):
        z = Xa @ theta
        log_loss = np.logaddexp(0.0, z) - y * z
        return 0.5 * float(theta[:-1] @ theta[:-1]) + self.C * float(log_loss.sum())

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if X.ndim != 2 or len(X) != len(y) or set(np.unique(y)) - {0.0, 1.0}:
            raise ValueError("Expected 2-D features and binary 0/1 labels")
        if len(np.unique(y)) != 2:
            raise ValueError("Both classes are required")
        if self.standardize:
            self.mean_ = X.mean(axis=0)
            self.scale_ = X.std(axis=0)
            self.scale_[self.scale_ < 1e-12] = 1.0
        Xa = np.hstack([self._transform(X), np.ones((len(X), 1))])
        theta = np.zeros(Xa.shape[1])
        penalty = np.ones(Xa.shape[1])
        penalty[-1] = 0.0
        loss = self._loss(Xa, y, theta)
        for iteration in range(1, self.max_iter + 1):
            p = _sigmoid(Xa @ theta)
            grad = self.C * Xa.T @ (p - y) + penalty * theta
            hess = self.C * (Xa.T * (p * (1 - p))) @ Xa + np.diag(penalty)
            step = np.linalg.solve(hess + 1e-12 * np.eye(len(theta)), grad)
            t = 1.0
            while True:  # backtracking line search keeps every update a descent step
                candidate = theta - t * step
                new_loss = self._loss(Xa, y, candidate)
                if new_loss <= loss - 1e-4 * t * float(grad @ step) or t < 1e-8:
                    break
                t *= 0.5
            theta, improvement, loss = candidate, loss - new_loss, new_loss
            self.n_iter_ = iteration
            if np.max(np.abs(t * step)) < self.tol or improvement < self.tol * max(1.0, abs(loss)):
                break
        self.coef_, self.intercept_ = theta[:-1], float(theta[-1])
        return self

    def decision_function(self, X):
        return self._transform(X) @ self.coef_ + self.intercept_

    def predict_proba(self, X):
        return _sigmoid(self.decision_function(X))

    def to_dict(self):
        return {"kind": "logistic", "C": self.C, "standardize": self.standardize,
                "mean": None if self.mean_ is None else self.mean_.tolist(),
                "scale": None if self.scale_ is None else self.scale_.tolist(),
                "coef": self.coef_.tolist(), "intercept": self.intercept_, "n_iter": self.n_iter_}

    @classmethod
    def from_dict(cls, d):
        m = cls(C=d["C"], standardize=d["standardize"])
        m.mean_ = None if d["mean"] is None else np.asarray(d["mean"])
        m.scale_ = None if d["scale"] is None else np.asarray(d["scale"])
        m.coef_, m.intercept_, m.n_iter_ = np.asarray(d["coef"]), float(d["intercept"]), d["n_iter"]
        return m


class ThresholdModel:
    """Zero-shot similarity with a single threshold chosen on calibration pairs.

    The threshold maximises calibration accuracy over midpoints of sorted
    calibration scores; ties go to the threshold closest to the median score.
    """

    def __init__(self):
        self.threshold_ = None

    def fit(self, score, y):
        score, y = np.asarray(score, dtype=np.float64).ravel(), np.asarray(y).astype(int)
        values = np.unique(score)
        candidates = np.concatenate([[values[0] - 1e-9], (values[:-1] + values[1:]) / 2, [values[-1] + 1e-9]])
        accuracy = np.array([((score >= c).astype(int) == y).mean() for c in candidates])
        best = np.flatnonzero(np.isclose(accuracy, accuracy.max()))
        median = float(np.median(score))
        self.threshold_ = float(candidates[best[np.argmin(np.abs(candidates[best] - median))]])
        return self

    def to_dict(self):
        return {"kind": "threshold", "threshold": self.threshold_}

    @classmethod
    def from_dict(cls, d):
        m = cls()
        m.threshold_ = float(d["threshold"])
        return m


# name -> (description, feature set, primary?)
METHODS = {
    "multimodal_logistic": "Chang-inspired: logistic on [s_image, s_text, s_image_text, s_text_image], standardised, C=1, threshold 0.5",
    "image_cosine": "zero-shot cosine of fine-tuned image embeddings; threshold from calibration",
    "text_cosine": "zero-shot cosine of fine-tuned description embeddings; threshold from calibration",
    "image_pair_logistic": "logistic on [|a-b|, a*b] of fine-tuned image embeddings, C=1, threshold 0.5 (FashionCLIP-baseline form)",
}
PRIMARY_METHOD = "multimodal_logistic"


class CompatibilityModel:
    """Score how well a top and a bottom go together (higher = more compatible)."""

    def __init__(self, method=PRIMARY_METHOD, C=1.0):
        if method not in METHODS:
            raise ValueError(f"Unknown method {method}; choose from {sorted(METHODS)}")
        self.method, self.C = method, C
        self.model = None

    def features(self, bank, keys_a, keys_b):
        if self.method == "image_pair_logistic":
            return image_pair_features(bank, keys_a, keys_b)
        sims = pair_similarities(bank, keys_a, keys_b)
        if self.method == "image_cosine":
            return sims[:, [0]]
        if self.method == "text_cosine":
            return sims[:, [1]]
        return sims

    def fit(self, bank, keys_a, keys_b, labels):
        X = self.features(bank, keys_a, keys_b)
        if self.method in ("image_cosine", "text_cosine"):
            self.model = ThresholdModel().fit(X[:, 0], labels)
        else:
            self.model = LogisticModel(C=self.C, standardize=self.method == "multimodal_logistic").fit(X, labels)
        return self

    def score(self, bank, keys_a, keys_b):
        """Continuous compatibility score (probability for logistic methods, cosine otherwise)."""
        X = self.features(bank, keys_a, keys_b)
        if isinstance(self.model, ThresholdModel):
            return X[:, 0]
        return self.model.predict_proba(X)

    @property
    def threshold(self):
        return self.model.threshold_ if isinstance(self.model, ThresholdModel) else 0.5

    def predict(self, bank, keys_a, keys_b):
        return (self.score(bank, keys_a, keys_b) >= self.threshold).astype(int)

    def recommend(self, bank, query_key, candidate_keys, k=5, query_role="top"):
        """Rank candidate garments for one query garment (system extension use)."""
        candidate_keys = [c for c in candidate_keys if c != query_key]
        q = [query_key] * len(candidate_keys)
        a, b = (q, candidate_keys) if query_role == "top" else (candidate_keys, q)
        scores = self.score(bank, a, b)
        order = np.argsort(-scores, kind="stable")[:k]
        return [(candidate_keys[i], float(scores[i])) for i in order]

    def to_dict(self):
        return {"method": self.method, "description": METHODS[self.method], "threshold": self.threshold,
                "feature_names": (list(PAIR_FEATURES) if self.method == "multimodal_logistic" else None),
                "model": self.model.to_dict()}

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        m = cls(d["method"], C=d["model"].get("C", 1.0))
        m.model = (ThresholdModel if d["model"]["kind"] == "threshold" else LogisticModel).from_dict(d["model"])
        return m


# ---------------------------------------------------------------------------
# Metrics and statistics
# ---------------------------------------------------------------------------
def roc_auc(y, score):
    """ROC-AUC via the Mann-Whitney statistic (ties count one half)."""
    y, score = np.asarray(y).astype(int), np.asarray(score, dtype=np.float64)
    pos, neg = score[y == 1], score[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / (len(pos) * len(neg)))


def wilson_interval(successes, n, z=1.959963984540054):
    if n == 0:
        return float("nan"), float("nan")
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def binomial_two_sided_p(successes, n, p=0.5):
    """Exact two-sided binomial test (sum of outcomes no more likely than observed)."""
    probs = [math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n + 1)]
    observed = probs[successes]
    return float(min(1.0, sum(q for q in probs if q <= observed * (1 + 1e-7))))


def mcnemar_exact(correct_a, correct_b):
    """Exact McNemar test on paired correctness; returns (b, c, p)."""
    a, b = np.asarray(correct_a, dtype=bool), np.asarray(correct_b, dtype=bool)
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    n = only_a + only_b
    p = 1.0 if n == 0 else binomial_two_sided_p(min(only_a, only_b), n)
    return only_a, only_b, p


def bootstrap_auc_interval(y, score, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    y, score = np.asarray(y).astype(int), np.asarray(score, dtype=np.float64)
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) == 2:
            values.append(roc_auc(y[idx], score[idx]))
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def classification_metrics(y, score, pred):
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    tp, tn = int(((pred == 1) & (y == 1)).sum()), int(((pred == 0) & (y == 0)).sum())
    fp, fn = int(((pred == 1) & (y == 0)).sum()), int(((pred == 0) & (y == 1)).sum())
    n, correct = len(y), tp + tn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    low, high = wilson_interval(correct, n)
    return {"n": n, "correct": correct, "accuracy": 100 * correct / n,
            "accuracy_ci95_low": 100 * low, "accuracy_ci95_high": 100 * high,
            "p_value_vs_chance": binomial_two_sided_p(correct, n),
            "precision": 100 * precision, "recall": 100 * recall, "f1": 100 * f1,
            "balanced_accuracy": 50 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1)),
            "roc_auc": roc_auc(y, score), "tp": tp, "tn": tn, "fp": fp, "fn": fn}
