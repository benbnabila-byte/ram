"""
Purpose: Unified PCA + Random Forest model wrapper in the Optech
         Raman AI style.

Implements:
1. PCA dimensionality reduction (optional)
2. Standard scaling
3. Random Forest classifier
"""

from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# =========================================================================
# 🔹 Unified PCA + Random Forest Classifier
# =========================================================================
class PcaRandomForestClassifier:
    """
    Raman AI Classifier: PCA reduction + RandomForest.

    Parameters
    ----------
    n_components : int or None
        Number of PCA components (None disables PCA).
    n_estimators : int
        Number of trees in the forest.
    max_depth : int or None
        Maximum depth of each decision tree.
    random_state : int
        Seed for reproducibility.
    """

    def __init__(self, n_components=100, n_estimators=300, max_depth=None, random_state=42):

        self.n_components = n_components
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state

        # -------------------------------
        # Construct scikit-learn pipeline
        # -------------------------------
        steps = [("scaler", StandardScaler())]

        # Optional PCA stage
        if n_components is not None:
            steps.append(("pca", PCA(n_components=n_components)))

        # Random Forest classifier
        steps.append(
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    n_jobs=-1,
                    random_state=random_state,
                ),
            )
        )

        self.model = Pipeline(steps)

    # ------------------------------------------------------------------
    # ✅ Training
    # ------------------------------------------------------------------
    def train(self, X_train, y_train):
        """
        Fit model on training data.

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
        np.ndarray
        """
        return self.model.predict(X)

    # ------------------------------------------------------------------
    # ✅ Predict probabilities
    # ------------------------------------------------------------------
    def predict_proba(self, X):
        """
        Predict class probabilities.

        Returns
        -------
        np.ndarray (N × C)
        """
        return self.model.predict_proba(X)

    # ------------------------------------------------------------------
    # ✅ Optional accessors for PCA
    # ------------------------------------------------------------------
    def get_pca_components(self):
        """Return PCA components matrix (if PCA is enabled)."""
        if self.n_components is None:
            raise ValueError("PCA is disabled in this model.")
        return self.model.named_steps["pca"].components_

    def get_pca_explained_variance(self):
        """Return PCA explained variance ratio (if PCA is enabled)."""
        if self.n_components is None:
            raise ValueError("PCA is disabled in this model.")
        return self.model.named_steps["pca"].explained_variance_ratio_
