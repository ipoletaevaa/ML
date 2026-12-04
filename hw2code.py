import numpy as np
from collections import Counter

from sklearn.base import BaseEstimator, ClassifierMixin


def find_best_split(feature_vector, target_vector, min_samples_leaf=None):
    feature_vector = np.asarray(feature_vector, dtype=float)
    target_vector = np.asarray(target_vector, dtype=float)
    n = feature_vector.shape[0]
    empty = np.array([], dtype=float)
    if n < 2:
        return empty, empty, None, None

    order = np.argsort(feature_vector, kind="mergesort")
    feature = feature_vector[order]
    target = target_vector[order]

    change = np.flatnonzero(feature[1:] != feature[:-1])
    if change.size == 0:
        return empty, empty, None, None

    thresholds = (feature[change] + feature[change + 1]) / 2.0
    left_size = change.astype(float) + 1.0
    right_size = n - left_size

    ones = np.cumsum(target)
    left_ones = ones[change]
    right_ones = ones[-1] - left_ones
    left_zeros = left_size - left_ones
    right_zeros = right_size - right_ones

    h_left = 1.0 - (left_ones ** 2 + left_zeros ** 2) / left_size ** 2
    h_right = 1.0 - (right_ones ** 2 + right_zeros ** 2) / right_size ** 2
    ginis = -(left_size / n) * h_left - (right_size / n) * h_right

    leaf = 1 if min_samples_leaf is None else min_samples_leaf
    valid = (left_size >= leaf) & (right_size >= leaf)
    if not np.any(valid):
        return thresholds, ginis, None, None

    best = np.flatnonzero(valid)[np.argmax(ginis[valid])]
    return thresholds, ginis, float(thresholds[best]), float(ginis[best])


def _as_py(value):
    if isinstance(value, np.generic):
        return value.item()
    return value


class DecisionTree(ClassifierMixin, BaseEstimator):
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        if np.any(list(map(lambda x: x != "real" and x != "categorical", feature_types))):
            raise ValueError("There is unknown feature type")

        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self._tree = {}

    def _make_leaf(self, node, sub_y):
        node["type"] = "terminal"
        node["class"] = Counter(sub_y).most_common(1)[0][0]

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        if sub_y.size == 0:
            node["type"] = "terminal"
            node["class"] = 0
            return

        if np.all(sub_y == sub_y[0]):
            self._make_leaf(node, sub_y)
            return

        if self.max_depth is not None and depth >= self.max_depth:
            self._make_leaf(node, sub_y)
            return

        min_split = 2 if self.min_samples_split is None else self.min_samples_split
        if sub_y.shape[0] < min_split:
            self._make_leaf(node, sub_y)
            return

        feature_best, threshold_best, gini_best, split = None, None, None, None
        for feature in range(sub_X.shape[1]):
            feature_type = self.feature_types[feature]
            categories_map = {}

            if feature_type == "real":
                feature_vector = sub_X[:, feature]
            elif feature_type == "categorical":
                categories = sub_X[:, feature]
                classes, inverse = np.unique(categories, return_inverse=True)
                positive = (sub_y == 1).astype(float)
                counts = np.bincount(inverse)
                positive_counts = np.bincount(inverse, weights=positive)
                rates = positive_counts / counts
                order = np.argsort(rates, kind="mergesort")
                rank_of_class = np.empty(classes.shape[0], dtype=float)
                rank_of_class[order] = np.arange(classes.shape[0])
                feature_vector = rank_of_class[inverse]
                categories_map = {
                    _as_py(classes[i]): rank_of_class[i] for i in range(classes.shape[0])
                }
            else:
                raise ValueError

            _, _, threshold, gini = find_best_split(
                feature_vector, sub_y, self.min_samples_leaf
            )
            if threshold is None:
                continue

            if gini_best is None or gini > gini_best:
                candidate = feature_vector < threshold
                if candidate.sum() == 0 or (~candidate).sum() == 0:
                    continue
                feature_best = feature
                gini_best = gini
                split = candidate

                if feature_type == "real":
                    threshold_best = threshold
                elif feature_type == "categorical":
                    threshold_best = {
                        category
                        for category, rank in categories_map.items()
                        if rank < threshold
                    }
                else:
                    raise ValueError

        if feature_best is None:
            self._make_leaf(node, sub_y)
            return

        node["type"] = "nonterminal"
        node["feature_split"] = feature_best
        if self.feature_types[feature_best] == "real":
            node["threshold"] = threshold_best
        elif self.feature_types[feature_best] == "categorical":
            node["categories_split"] = threshold_best
        else:
            raise ValueError

        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(sub_X[split], sub_y[split], node["left_child"], depth + 1)
        right = ~split
        self._fit_node(sub_X[right], sub_y[right], node["right_child"], depth + 1)

    def _predict_node(self, x, node):
        while node["type"] != "terminal":
            feature = node["feature_split"]
            if self.feature_types[feature] == "real":
                node = node["left_child"] if x[feature] < node["threshold"] else node["right_child"]
            else:
                value = _as_py(x[feature])
                node = (
                    node["left_child"]
                    if value in node["categories_split"]
                    else node["right_child"]
                )
        return node["class"]

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y).reshape(-1)
        if X.shape[1] != len(self.feature_types):
            raise ValueError("feature_types length does not match the number of columns")
        self.classes_ = np.unique(y)
        self._tree = {}
        self._fit_node(X, y, self._tree, depth=0)
        return self

    def predict(self, X):
        X = np.asarray(X)
        predicted = [self._predict_node(x, self._tree) for x in X]
        return np.array(predicted)
