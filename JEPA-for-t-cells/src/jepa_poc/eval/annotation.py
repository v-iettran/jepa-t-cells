from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier

from jepa_poc.eval.metrics import annotation_metrics


@torch.no_grad()
def embed_loader(model, loader: DataLoader, device: str | torch.device = "cpu") -> tuple[np.ndarray, np.ndarray]:
    model.to(device)
    model.eval()
    embeddings: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    for batch in loader:
        values = batch["values"].to(device)
        batch_id = batch["batch_id"].to(device)
        z = model.encode(values, batch_id, use_target=True)
        embeddings.append(z.cpu().numpy())
        labels.append(batch["label"].numpy())
    return np.concatenate(embeddings), np.concatenate(labels)


def run_linear_probe(
    train_z: np.ndarray,
    train_y: np.ndarray,
    test_z: np.ndarray,
    test_y: np.ndarray,
    c_grid: list[float] | tuple[float, ...] = (0.1, 1.0, 10.0),
    cv_folds: int = 5,
    seed: int = 13,
) -> dict[str, object]:
    """Ridge-C selected by cross-validated macro-F1 on the *training* split only.

    The test set is touched exactly once, after C is fixed, to avoid selecting
    the "best" C by peeking at test labels (a held-out test set should never
    participate in model selection).
    """

    min_class_count = int(np.bincount(train_y).min()) if len(train_y) else 0
    n_splits = max(2, min(cv_folds, min_class_count))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    best_c, best_cv_f1 = c_grid[0], -np.inf
    cv_scores: dict[float, float] = {}
    for c in c_grid:
        clf = LogisticRegression(C=c, max_iter=2000, class_weight="balanced", multi_class="auto")
        scores = cross_val_score(clf, train_z, train_y, cv=cv, scoring="f1_macro")
        cv_f1 = float(scores.mean())
        cv_scores[c] = cv_f1
        if cv_f1 > best_cv_f1:
            best_c, best_cv_f1 = c, cv_f1

    clf = LogisticRegression(C=best_c, max_iter=2000, class_weight="balanced", multi_class="auto")
    clf.fit(train_z, train_y)
    pred = clf.predict(test_z)
    metrics = annotation_metrics(test_y, pred)
    metrics["C"] = best_c
    metrics["cv_macro_f1"] = best_cv_f1
    metrics["cv_scores_by_C"] = cv_scores
    return metrics


def run_knn_probe(train_z: np.ndarray, train_y: np.ndarray, test_z: np.ndarray, test_y: np.ndarray, k: int = 15) -> dict[str, object]:
    clf = KNeighborsClassifier(n_neighbors=k, metric="cosine")
    clf.fit(train_z, train_y)
    pred = clf.predict(test_z)
    metrics = annotation_metrics(test_y, pred)
    metrics["k"] = k
    return metrics
