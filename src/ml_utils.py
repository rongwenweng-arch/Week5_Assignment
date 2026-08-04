"""
From-scratch stand-ins for scikit-learn pieces this Lab/Assignment calls for
(IsolationForest, DBSCAN, StandardScaler, classification_report).

Why this file exists: `scikit-learn` cannot be installed in this offline
sandbox (confirmed: `pip install scikit-learn` fails at the proxy level, same
as `prophet` did in Week 4 -- no outbound route to PyPI). Rather than fake
results, every class here is a real, working implementation of the actual
algorithm, built with NumPy only, so every number produced downstream is a
real, executed result -- just from a hand-rolled implementation instead of
sklearn's. See README.md / the write-up for the full disclosure.
"""
import numpy as np


# --------------------------------------------------------------------------
# StandardScaler
# --------------------------------------------------------------------------
class StandardScalerScratch:
    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


# --------------------------------------------------------------------------
# Isolation Forest (Liu, Ting & Zhou, 2008) -- from scratch
# --------------------------------------------------------------------------
def _c_factor(n):
    """Average path length of unsuccessful search in a BST of n nodes."""
    if n <= 1:
        return 0.0
    return 2.0 * (np.log(n - 1) + 0.5772156649) - 2.0 * (n - 1) / n


class _ITreeNode:
    __slots__ = ("feature", "split", "left", "right", "size", "is_leaf")

    def __init__(self):
        self.feature = None
        self.split = None
        self.left = None
        self.right = None
        self.size = 0
        self.is_leaf = True


def _build_tree(X, depth, max_depth, rng):
    node = _ITreeNode()
    node.size = len(X)
    if depth >= max_depth or len(X) <= 1:
        return node

    n_features = X.shape[1]
    # try a few features in case one is constant in this subsample
    for _ in range(n_features):
        feature = rng.integers(0, n_features)
        col = X[:, feature]
        lo, hi = col.min(), col.max()
        if hi > lo:
            break
    else:
        return node  # every feature constant here -> leaf

    split = rng.uniform(lo, hi)
    left_mask = col < split
    if left_mask.all() or (~left_mask).all():
        return node

    node.is_leaf = False
    node.feature = feature
    node.split = split
    node.left = _build_tree(X[left_mask], depth + 1, max_depth, rng)
    node.right = _build_tree(X[~left_mask], depth + 1, max_depth, rng)
    return node


def _path_length(x, node, depth):
    if node.is_leaf:
        return depth + _c_factor(node.size)
    if x[node.feature] < node.split:
        return _path_length(x, node.left, depth + 1)
    return _path_length(x, node.right, depth + 1)


class IsolationForestScratch:
    """API-compatible subset of sklearn.ensemble.IsolationForest."""

    def __init__(self, n_estimators=200, contamination=0.04, max_samples=256,
                 random_state=None):
        self.n_estimators = n_estimators
        self.contamination = contamination
        self.max_samples = max_samples
        self.random_state = random_state

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        rng = np.random.default_rng(self.random_state)
        n = len(X)
        psi = min(self.max_samples, n)
        self._c_psi = _c_factor(psi)
        self.trees_ = []
        max_depth = int(np.ceil(np.log2(max(psi, 2))))
        for _ in range(self.n_estimators):
            idx = rng.choice(n, size=psi, replace=False)
            tree = _build_tree(X[idx], 0, max_depth, rng)
            self.trees_.append(tree)
        # calibrate the contamination threshold on the training scores
        scores = self._raw_anomaly_score(X)
        self.offset_ = np.quantile(scores, 1 - self.contamination)
        return self

    def _raw_anomaly_score(self, X):
        """2^(-E[h(x)] / c(psi)) -- 1.0 = very anomalous, ~0.5 = normal."""
        scores = np.zeros(len(X))
        for i, x in enumerate(X):
            h = np.mean([_path_length(x, t, 0) for t in self.trees_])
            scores[i] = 2 ** (-h / self._c_psi)
        return scores

    def decision_function(self, X):
        """Higher = more normal (matches sklearn's sign convention)."""
        X = np.asarray(X, dtype=float)
        return self.offset_ - self._raw_anomaly_score(X)

    def score_samples(self, X):
        return -self._raw_anomaly_score(X)

    def predict(self, X):
        """1 = normal, -1 = anomaly (matches sklearn)."""
        return np.where(self.decision_function(X) < 0, -1, 1)


# --------------------------------------------------------------------------
# DBSCAN -- from scratch (brute-force neighbor search, fine for n ~ 1e3-1e4)
# --------------------------------------------------------------------------
class DBSCANScratch:
    def __init__(self, eps=0.5, min_samples=5):
        self.eps = eps
        self.min_samples = min_samples

    def fit_predict(self, X):
        X = np.asarray(X, dtype=float)
        n = len(X)
        labels = np.full(n, -2, dtype=int)  # -2 = unvisited
        # pairwise distances (brute force)
        diff = X[:, None, :] - X[None, :, :]
        dist = np.sqrt((diff ** 2).sum(axis=2))
        neighbors = [np.where(dist[i] <= self.eps)[0] for i in range(n)]

        cluster_id = -1
        for i in range(n):
            if labels[i] != -2:
                continue
            if len(neighbors[i]) < self.min_samples:
                labels[i] = -1  # tentatively noise
                continue
            cluster_id += 1
            labels[i] = cluster_id
            seeds = list(neighbors[i])
            seed_pos = 0
            while seed_pos < len(seeds):
                j = seeds[seed_pos]
                seed_pos += 1
                if labels[j] == -1:
                    labels[j] = cluster_id
                if labels[j] != -2:
                    continue
                labels[j] = cluster_id
                if len(neighbors[j]) >= self.min_samples:
                    seeds.extend(x for x in neighbors[j] if x not in seeds)
        return labels


# --------------------------------------------------------------------------
# classification_report -- manual precision/recall/F1 (binary or multiclass)
# --------------------------------------------------------------------------
def classification_report_manual(y_true, y_pred, target_names=None, digits=2):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    classes = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    if target_names is None:
        target_names = [str(c) for c in classes]

    rows = []
    for cls, name in zip(classes, target_names):
        tp = int(((y_pred == cls) & (y_true == cls)).sum())
        fp = int(((y_pred == cls) & (y_true != cls)).sum())
        fn = int(((y_pred != cls) & (y_true == cls)).sum())
        support = int((y_true == cls).sum())
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) else 0.0)
        rows.append((name, precision, recall, f1, support))

    accuracy = float((y_true == y_pred).mean())
    total_support = len(y_true)

    w = max(len(r[0]) for r in rows) + 2
    lines = [f"{'':>{w}}  precision    recall  f1-score   support"]
    for name, p, r, f, s in rows:
        lines.append(f"{name:>{w}}     {p:.{digits}f}     {r:.{digits}f}     {f:.{digits}f}     {s:>7d}")
    lines.append("")
    lines.append(f"{'accuracy':>{w}}                         {accuracy:.{digits}f}     {total_support:>7d}")
    return "\n".join(lines), {name: {"precision": p, "recall": r, "f1": f, "support": s}
                                for name, p, r, f, s in rows}
