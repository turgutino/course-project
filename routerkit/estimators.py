"""Cross-fitted probability estimator (logistic regression), used for out-of-fold scores on the training data."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold


class CrossFitWrongness:
    """Fits P(label = 1 | X). `oof_scores` returns out-of-fold scores so a threshold can be chosen without optimism."""

    def __init__(self, C=1.0, n_splits=4, seed=0):
        self.C, self.n_splits, self.seed = C, n_splits, seed
        self.model_ = None

    def _fit(self, X, y):
        return LogisticRegression(C=self.C, max_iter=3000).fit(X, y)

    def fit(self, X, y):
        self.model_ = self._fit(np.asarray(X, float), np.asarray(y, int))
        return self

    def predict(self, X):
        if self.model_ is None:
            raise RuntimeError("call fit first")
        return self.model_.predict_proba(np.asarray(X, float))[:, 1]

    def oof_scores(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, int)
        out = np.zeros(len(y))
        for tr, te in KFold(self.n_splits, shuffle=True, random_state=self.seed).split(X):
            out[te] = self._fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        return out
