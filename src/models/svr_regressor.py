"""SVR regression model with optional PCA preprocessing for Raman quantification."""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


class PcaSvrRegressor:
    """Support Vector Regression with optional PCA preprocessing.

    Good baseline for non-linear relationships in spectroscopy.

    Parameters
    ----------
    use_pca : bool
        Whether to apply PCA before SVR.
    n_components : int
        Number of PCA components if PCA is enabled.
    C : float
        Regularization parameter. Higher = less regularization.
    gamma : str or float
        Kernel coefficient. ``'scale'`` uses ``1 / (n_features * X.var())``.
    epsilon : float
        Epsilon-tube within which no penalty is associated in the
        training loss function.
    kernel : str
        Kernel type (``'rbf'``, ``'linear'``, ``'poly'``, ``'sigmoid'``).
    """

    def __init__(
        self,
        use_pca: bool = True,
        n_components: int = 30,
        C: float = 10.0,
        gamma: str | float = "scale",
        epsilon: float = 0.1,
        kernel: str = "rbf",
    ) -> None:
        self.use_pca = use_pca
        self.n_components = n_components
        self.C = C
        self.gamma = gamma
        self.epsilon = epsilon
        self.kernel = kernel

        steps: list[tuple[str, object]] = [
            ("scaler", StandardScaler()),
        ]

        if self.use_pca:
            steps.append(("pca", PCA(n_components=n_components)))

        steps.append(
            (
                "svr",
                SVR(
                    C=C,
                    gamma=gamma,
                    epsilon=epsilon,
                    kernel=kernel,
                ),
            )
        )

        self.model: Pipeline = Pipeline(steps)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> PcaSvrRegressor:
        """Train the model.

        Parameters
        ----------
        X_train : np.ndarray
            Training features.
        y_train : np.ndarray
            Training targets.

        Returns
        -------
        PcaSvrRegressor
            Self for method chaining.
        """
        self.model.fit(X_train, y_train)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict concentrations.

        Parameters
        ----------
        X : np.ndarray
            Features to predict.

        Returns
        -------
        np.ndarray
            Predicted concentrations.
        """
        result: np.ndarray = self.model.predict(X)
        return result

    def get_support_vectors(self) -> np.ndarray:
        """Return support vectors from the SVR step.

        If PCA is enabled, the support vectors are in PCA space.
        If PCA is disabled, they are in standardized feature space.

        Returns
        -------
        np.ndarray
            Support vectors.
        """
        svr_step: SVR = self.model.named_steps["svr"]
        return svr_step.support_vectors_  # type: ignore[no-any-return]

    def get_pca_components(self) -> np.ndarray | None:
        """Return PCA components matrix if PCA is enabled, otherwise None."""
        if not self.use_pca:
            return None
        pca_step: PCA = self.model.named_steps["pca"]  # type: ignore[assignment]
        return pca_step.components_

    def get_pca_explained_variance(self) -> np.ndarray | None:
        """Return PCA explained variance ratio if PCA is enabled, otherwise None."""
        if not self.use_pca:
            return None
        pca_step: PCA = self.model.named_steps["pca"]  # type: ignore[assignment]
        return pca_step.explained_variance_ratio_
