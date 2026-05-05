import numpy as np
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# =========================================================================
# 🔹 Unified PCA + LDA Classifier
# =========================================================================
class LDAClassifier:
    """
    Raman AI Classifier: StandardScaler + (optional) PCA + LDA.

    Parameters
    ----------
    n_components : int or None
        Number of PCA components (None disables PCA).
    solver : str
        LDA solver: {"svd", "lsqr", "eigen"}.
        - "svd": default, no shrinkage (recommended for many features)
        - "lsqr"/"eigen": allow shrinkage
    shrinkage : str or float or None
        Shrinkage parameter for covariance estimation (only for solver "lsqr" or "eigen").
        - None: no shrinkage
        - "auto": automatic Ledoit-Wolf shrinkage
        - float in [0,1]: manual shrinkage
    priors : array-like of shape (n_classes,) or None
        Class prior probabilities. If None, priors are learned from the training set.
    priors_mode : str or None
        Optional helper: {"empirical", "uniform"}.
        If set, overrides `priors`.
    random_state : int
        Seed for PCA reproducibility.
    """

    def __init__(
        self,
        n_components=100,
        solver="svd",
        shrinkage=None,
        priors=None,
        priors_mode=None,
        random_state=42,
    ):
        self.n_components = n_components
        self.solver = solver
        self.shrinkage = shrinkage
        self.priors = priors
        self.priors_mode = priors_mode
        self.random_state = random_state

        steps = [("scaler", StandardScaler())]

        if n_components is not None:
            steps.append(("pca", PCA(n_components=n_components, random_state=random_state)))

        # Note: shrinkage only valid for solver "lsqr" or "eigen"
        lda_kwargs = {"solver": solver, "priors": priors}
        if solver in {"lsqr", "eigen"}:
            lda_kwargs["shrinkage"] = shrinkage

        steps.append(("lda", LinearDiscriminantAnalysis(**lda_kwargs)))
        self.model = Pipeline(steps)

    def train(self, X_train, y_train):
        # Optional priors override
        if self.priors_mode is not None:
            classes, counts = np.unique(y_train, return_counts=True)
            n = len(classes)

            if self.priors_mode == "empirical":
                priors = counts / counts.sum()
            elif self.priors_mode == "uniform":
                priors = np.ones(n) / n
            else:
                raise ValueError("priors_mode must be None, 'empirical', or 'uniform'")

            self.model.named_steps["lda"].priors = priors

        self.model.fit(X_train, y_train)
        return self

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        # LDA exposes predict_proba in sklearn
        return self.model.predict_proba(X)
