"""
Purpose: Unified SVM wrapper with optional PCA.

Implements:
1. Optional PCA reduction
2. Standard scaling
3. SVM classifier (RBF kernel)
"""

from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


# =========================================================================
# 🔹 Unified SVM Classifier with optional PCA
# =========================================================================
class PcaSvmClassifier:
    """
    Raman AI Classifier: optional PCA dimensionality reduction + SVM (RBF kernel).

    Parameters
    ----------
    use_pca : bool
        Whether to apply PCA before SVM.
    n_components : int
        Number of PCA components if PCA is enabled.
    C : float
        SVM regularization strength.
    gamma : str or float
        RBF kernel parameter ('scale', 'auto', or numeric).
    """

    def __init__(self, use_pca=True, n_components=100, C=10, gamma="scale"):
        self.use_pca = use_pca
        self.n_components = n_components
        self.C = C
        self.gamma = gamma

        steps = [("scaler", StandardScaler())]

        if self.use_pca:
            steps.append(("pca", PCA(n_components=n_components)))

        steps.append(
            (
                "svm",
                SVC(
                    kernel="rbf",
                    C=C,
                    gamma=gamma,
                    probability=True,
                    random_state=42,
                ),
            )
        )

        # Internal scikit-learn pipeline
        self.model = Pipeline(steps)

    # ------------------------------------------------------------------
    # ✅ Fit
    # ------------------------------------------------------------------
    def train(self, X_train, y_train):
        """
        Train the model on training data.

        Returns
        -------
        self
        """
        self.model.fit(X_train, y_train)
        return self

    # ------------------------------------------------------------------
    # ✅ Predict class labels
    # ------------------------------------------------------------------
    def predict(self, X):
        """
        Predict class labels.

        Returns
        -------
        y_pred : np.ndarray
        """
        return self.model.predict(X)

    # ------------------------------------------------------------------
    # ✅ Predict class probabilities
    # ------------------------------------------------------------------
    def predict_proba(self, X):
        """
        Predict class probabilities.

        Returns
        -------
        proba : np.ndarray
        """
        return self.model.predict_proba(X)

    # ------------------------------------------------------------------
    # ✅ Optional: access internal steps
    # ------------------------------------------------------------------
    def get_pca_components(self):
        """
        Return PCA components matrix if PCA is enabled, otherwise None.
        """
        if not self.use_pca:
            return None
        return self.model.named_steps["pca"].components_

    def get_pca_explained_variance(self):
        """
        Return PCA explained variance ratio if PCA is enabled, otherwise None.
        """
        if not self.use_pca:
            return None
        return self.model.named_steps["pca"].explained_variance_ratio_
