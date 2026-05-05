"""
Purpose: Unified PCA + Gaussian Naive Bayes AND LDA model wrappers
         in the Optech Raman AI style.

Implements:
1. Standard scaling
2. PCA dimensionality reduction (optional)
3. Gaussian Naive Bayes classifier
4. Linear Discriminant Analysis (LDA) classifier
"""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# =========================================================================
# 🔹 Unified PCA + Gaussian Naive Bayes Classifier
# =========================================================================
class NBClassifier:
    """
    Raman AI Classifier: StandardScaler + (optional) PCA + Gaussian Naive Bayes.

    Parameters
    ----------
    n_components : int or None
        Number of PCA components (None disables PCA).
    var_smoothing : float
        Portion of the largest variance added to variances for stability.
    random_state : int
        Seed for PCA reproducibility.
    priors : array-like of shape (n_classes,) or None
        Class prior probabilities. If None, priors are learned from the training set.
    priors_mode : str or None
        Optional helper: {"empirical", "uniform"}.
        - "empirical": compute priors from y_train
        - "uniform": equal priors for all classes
        If set, overrides `priors`.
    """

    def __init__(
        self,
        n_components=100,
        var_smoothing=1e-7,
        random_state=42,
        priors=None,
        priors_mode=None,
    ):
        self.n_components = n_components
        self.var_smoothing = var_smoothing
        self.random_state = random_state
        self.priors = priors
        self.priors_mode = priors_mode

        steps = [("scaler", StandardScaler())]

        if n_components is not None:
            steps.append(("pca", PCA(n_components=n_components, random_state=random_state)))

        steps.append(("gnb", GaussianNB(var_smoothing=var_smoothing, priors=priors)))
        self.model = Pipeline(steps)

    def train(self, X_train, y_train):
        if self.priors_mode is not None:
            classes, counts = np.unique(y_train, return_counts=True)
            n = len(classes)

            if self.priors_mode == "empirical":
                priors = counts / counts.sum()
            elif self.priors_mode == "uniform":
                priors = np.ones(n) / n
            else:
                raise ValueError("priors_mode must be None, 'empirical', or 'uniform'")

            self.model.named_steps["gnb"].priors = priors

        self.model.fit(X_train, y_train)
        return self

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)
