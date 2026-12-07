"""MLP distinguisher: weak LCG vs CSPRNG, from extracted features or from raw bits."""

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from src.analysis.separability import MONOBIT_FEATURE, REFERENCE, distinguishing_auc, load_features, roc_auc, weak_generators

INPUTS = ("features", "bits")
CONTROL = "control"
HIDDEN_LAYER_GRID = [(64, 32), (128, 64)]
ALPHA_GRID = [1e-4, 1e-2]
SPLIT_FRACTIONS = (0.6, 0.2, 0.2)  # train / validation / test
RANDOM_STATE = 42
MAX_ITER = 200


def _split_indices(keys: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assign every sample to train/val/test so that samples sharing a key never land in different parts."""
    unique = rng.permutation(np.unique(keys))
    n_train = int(SPLIT_FRACTIONS[0] * len(unique))
    n_val = int(SPLIT_FRACTIONS[1] * len(unique))
    parts = (unique[:n_train], unique[n_train:n_train + n_val], unique[n_train + n_val:])
    return tuple(np.flatnonzero(np.isin(keys, part)) for part in parts)


def _split_class(n: int, seeds: np.ndarray | None, rng: np.random.Generator):
    # Weak samples are grouped by seed: two samples with the same seed are the same sequence, so a
    # random split would leak test samples into training. CSPRNG samples have no seed and are independent.
    keys = seeds if seeds is not None else np.arange(n)
    return _split_indices(keys, rng)


def _load_seeds(features_root: Path, generator: str, n_bits: int) -> np.ndarray | None:
    with np.load(features_root / generator / f"n{n_bits}.npz") as data:
        seeds = data["seeds"]
    return None if seeds.dtype == object or (seeds < 0).any() else seeds


def _unpack_bits(raw_root: Path, generator: str, n_bits: int) -> np.ndarray:
    with np.load(raw_root / generator / f"n{n_bits}.npz") as data:
        return np.unpackbits(data["samples"], axis=1)[:, :n_bits].astype(np.float32)


def _load_inputs(kind: str, root: Path, raw_root: Path, generator: str, n_bits: int):
    if kind == "features":
        X, names, _ = load_features(root, generator, n_bits)
        return X.astype(np.float32), names
    return _unpack_bits(raw_root, generator, n_bits), None


def build_splits(kind: str, features_root: str, raw_root: str, generator: str, n_bits: int):
    """Train/val/test arrays. `generator` is a weak dataset name, or CONTROL for the csprng-vs-csprng control."""
    features_root, raw_root = Path(features_root), Path(raw_root)
    rng = np.random.default_rng(RANDOM_STATE)
    secure_X, names = _load_inputs(kind, features_root, raw_root, REFERENCE, n_bits)

    if generator == CONTROL:
        # Two disjoint random halves of the same CSPRNG data get opposite labels: nothing to learn, AUC ~ 0.5.
        order = rng.permutation(len(secure_X))
        half = len(order) // 2
        pos_X, neg_X = secure_X[order[:half]], secure_X[order[half:2 * half]]
        pos_seeds = None
    else:
        pos_X, _ = _load_inputs(kind, features_root, raw_root, generator, n_bits)
        neg_X = secure_X
        pos_seeds = _load_seeds(features_root, generator, n_bits)

    pos_parts = _split_class(len(pos_X), pos_seeds, rng)
    neg_parts = _split_class(len(neg_X), None, rng)
    splits = []
    for pos_idx, neg_idx in zip(pos_parts, neg_parts):
        X = np.vstack([pos_X[pos_idx], neg_X[neg_idx]])
        y = np.concatenate([np.ones(len(pos_idx), dtype=int), np.zeros(len(neg_idx), dtype=int)])
        splits.append((X, y))
    return splits, names


def _fit(X_train, y_train, hidden_layers, alpha) -> tuple[MLPClassifier, StandardScaler]:
    # Fit the scaler on the training set only (no leakage). early_stopping carves its own internal
    # validation set out of the training data, so the outer validation set is only used for model selection.
    scaler = StandardScaler().fit(X_train)
    model = MLPClassifier(hidden_layer_sizes=hidden_layers, alpha=alpha, early_stopping=True,
                          random_state=RANDOM_STATE, max_iter=MAX_ITER)
    model.fit(scaler.transform(X_train).astype(np.float32), y_train)
    return model, scaler


def _scores(model, scaler, X) -> np.ndarray:
    return model.predict_proba(scaler.transform(X).astype(np.float32))[:, 1]


def train_and_evaluate(splits, tune: bool = True) -> dict:
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = splits
    grid = list(itertools.product(HIDDEN_LAYER_GRID, ALPHA_GRID)) if tune else [(HIDDEN_LAYER_GRID[0], ALPHA_GRID[0])]

    best = None
    for hidden_layers, alpha in grid:
        model, scaler = _fit(X_train, y_train, hidden_layers, alpha)
        val_auc = roc_auc_score(y_val, _scores(model, scaler, X_val))
        if best is None or val_auc > best["val_auc"]:
            best = {"model": model, "scaler": scaler, "val_auc": val_auc, "hidden": hidden_layers, "alpha": alpha}

    proba = _scores(best["model"], best["scaler"], X_test)
    predicted = proba > 0.5
    tn, fp, fn, tp = confusion_matrix(y_test, predicted).ravel()
    return {
        "scores": proba,
        "y_test": y_test,
        "auc": roc_auc_score(y_test, proba),
        "accuracy": accuracy_score(y_test, predicted),
        "f1": f1_score(y_test, predicted),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "val_auc": best["val_auc"],
        "hidden": str(best["hidden"]),
        "alpha": best["alpha"],
        "epochs": best["model"].n_iter_,
        "n_train": len(y_train), "n_val": len(y_val), "n_test": len(y_test),
    }


def monobit_baseline(X_test: np.ndarray, y_test: np.ndarray, names: list[str]) -> dict:
    """NIST frequency test as a one-feature distinguisher on the same test split as the MLP.

    Scores are oriented so that a higher value means "weak": S_obs is too small for a perfectly balanced
    weak generator and too large for a biased one, so the better of the two directions is used."""
    s_obs = X_test[:, names.index(MONOBIT_FEATURE)].astype(np.float64)
    flip = roc_auc(s_obs[y_test == 1], s_obs[y_test == 0]) < 0.5
    scores = -s_obs if flip else s_obs
    return {"scores": scores, "y_test": y_test,
            "auc": distinguishing_auc(s_obs[y_test == 1], s_obs[y_test == 0])}


def _save_scores(directory: Path, name: str, result: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(directory / f"{name}.npz", scores=result["scores"].astype(np.float32),
                        y_test=result["y_test"].astype(np.int8))


def run_mlp(features_root: str, raw_root: str, output: str, generators: list[str] | None = None,
            lengths: list[int] | None = None, inputs: list[str] | None = None, control: bool = True,
            tune: bool = True) -> pd.DataFrame:
    targets = list(generators or weak_generators(features_root))
    if control:
        targets.append(CONTROL)
    rows = []
    path = Path(output) / "mlp_results.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    for kind in inputs or INPUTS:
        for generator in targets:
            reference_dir = Path(features_root) / (REFERENCE if generator == CONTROL else generator)
            available = sorted(int(p.stem[1:]) for p in reference_dir.glob("n*.npz"))
            for n_bits in lengths or available:
                splits, names = build_splits(kind, features_root, raw_root, generator, n_bits)
                result = train_and_evaluate(splits, tune)
                _save_scores(Path(output) / "predictions", f"{kind}_{generator}_n{n_bits}", result)
                result = {k: v for k, v in result.items() if k not in ("scores", "y_test")}
                rows.append({"input": kind, "generator": generator, "n_bits": n_bits, **result})
                print(f"{kind:>8} | {generator} | n={n_bits:>5} | test AUC {result['auc']:.4f} "
                      f"acc {result['accuracy']:.4f} F1 {result['f1']:.4f} | val AUC {result['val_auc']:.4f} "
                      f"{result['hidden']} alpha={result['alpha']} | {result['epochs']} epochs", flush=True)
                if kind == "features":
                    baseline = monobit_baseline(splits[2][0], splits[2][1], names)
                    _save_scores(Path(output) / "predictions", f"monobit_{generator}_n{n_bits}", baseline)
                    rows.append({"input": "monobit", "generator": generator, "n_bits": n_bits, "auc": baseline["auc"]})
                    print(f"{'monobit':>8} | {generator} | n={n_bits:>5} | test AUC {baseline['auc']:.4f}", flush=True)
                pd.DataFrame(rows).to_csv(path, index=False)
    print(f"-> {path}")
    return pd.DataFrame(rows)
