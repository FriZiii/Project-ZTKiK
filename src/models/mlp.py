"""MLP distinguisher: weak LCG vs CSPRNG from extracted features."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from src.analysis.separability import REFERENCE, load_features, weak_generators

HIDDEN_LAYERS = (64, 32)
TEST_SIZE = 0.2
RANDOM_STATE = 42


def load_pair(features_root: Path | str, generator: str, n_bits: int):
    """Stack weak (label 1) and CSPRNG (label 0) samples of one length."""
    weak, names, _ = load_features(features_root, generator, n_bits)
    secure, secure_names, _ = load_features(features_root, REFERENCE, n_bits)
    if names != secure_names:
        raise ValueError(f"feature mismatch for n={n_bits}: re-run `main.py features` for all generators")
    X = np.vstack([weak, secure])
    y = np.concatenate([np.ones(len(weak), dtype=int), np.zeros(len(secure), dtype=int)])
    return X, y, names


def train_and_evaluate(X: np.ndarray, y: np.ndarray, names: list[str], hidden_layers=HIDDEN_LAYERS) -> dict:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)

    # MLPs are sensitive to feature scale; fit the scaler on the training set only (no test leakage).
    scaler = StandardScaler().fit(X_train)
    model = MLPClassifier(hidden_layer_sizes=hidden_layers, early_stopping=True,
                          random_state=RANDOM_STATE, max_iter=200)
    model.fit(scaler.transform(X_train), y_train)

    proba = model.predict_proba(scaler.transform(X_test))[:, 1]
    predicted = proba > 0.5
    tn, fp, fn, tp = confusion_matrix(y_test, predicted).ravel()
    return {
        "auc": roc_auc_score(y_test, proba),
        "accuracy": accuracy_score(y_test, predicted),
        "csprng_correct": tn / (tn + fp),  # share of CSPRNG samples recognised as CSPRNG
        "lcg_correct": tp / (tp + fn),     # share of weak-LCG samples recognised as LCG
        "epochs": model.n_iter_,
    }


def run_mlp(features_root: str, output: str, generators: list[str] | None = None,
            lengths: list[int] | None = None) -> pd.DataFrame:
    rows = []
    for generator in generators or weak_generators(features_root):
        available = sorted(int(path.stem[1:]) for path in (Path(features_root) / generator).glob("n*.npz"))
        for n_bits in lengths or available:
            X, y, names = load_pair(features_root, generator, n_bits)
            result = train_and_evaluate(X, y, names)
            rows.append({"generator": generator, "n_bits": n_bits, **result})
            print(f"{generator} | n={n_bits:>5} | AUC {result['auc']:.4f} acc {result['accuracy']:.4f} "
                  f"| CSPRNG ok {result['csprng_correct']:.4f} LCG ok {result['lcg_correct']:.4f} "
                  f"| {result['epochs']} epochs")
    table = pd.DataFrame(rows)
    path = Path(output) / "mlp_results.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    print(f"-> {path}")
    return table
