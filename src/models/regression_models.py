"""Alternative regression models for quantification.

Provides multiple options beyond SVR to improve performance.
"""

from typing import Any

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ============================================================
# Random Forest
# ============================================================
class PcaRandomForestRegressor:
    """Random Forest with PCA preprocessing.

    Often better for complex non-linear relationships.

    Parameters
    ----------
    use_pca : bool
        Whether to apply PCA before regression
    n_components : int
        Number of PCA components
    n_estimators : int
        Number of trees in forest
    max_depth : int or None
        Maximum depth of trees
    min_samples_split : int
        Minimum samples required to split node
    min_samples_leaf : int
        Minimum samples required at leaf node
    random_state : int
        Random seed for reproducibility
    """

    def __init__(
        self,
        use_pca: bool = True,
        n_components: int = 50,
        n_estimators: int = 100,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        random_state: int = 42,
    ) -> None:

        steps = [("scaler", StandardScaler())]

        if use_pca:
            steps.append(("pca", PCA(n_components=n_components)))

        steps.append(
            (
                "rf",
                RandomForestRegressor(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    min_samples_split=min_samples_split,
                    min_samples_leaf=min_samples_leaf,
                    random_state=random_state,
                    n_jobs=-1,
                ),
            )
        )

        self.model = Pipeline(steps)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        self.model.fit(X_train, y_train)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def get_feature_importance(self) -> np.ndarray:
        return self.model.named_steps["rf"].feature_importances_


# ============================================================
# Gradient Boosting
# ============================================================
class PcaGradientBoostingRegressor:
    """Gradient Boosting with PCA preprocessing.

    Excellent for capturing complex patterns with regularization.

    Parameters
    ----------
    use_pca : bool
        Whether to apply PCA before regression
    n_components : int
        Number of PCA components
    n_estimators : int
        Number of boosting stages
    learning_rate : float
        Learning rate shrinks contribution of each tree
    max_depth : int
        Maximum depth of individual trees
    subsample : float
        Fraction of samples for fitting individual base learners
    random_state : int
        Random seed for reproducibility
    """

    def __init__(
        self,
        use_pca: bool = True,
        n_components: int = 50,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth: int = 3,
        subsample: float = 1.0,
        random_state: int = 42,
    ) -> None:

        steps = [("scaler", StandardScaler())]

        if use_pca:
            steps.append(("pca", PCA(n_components=n_components)))

        steps.append(
            (
                "gb",
                GradientBoostingRegressor(
                    n_estimators=n_estimators,
                    learning_rate=learning_rate,
                    max_depth=max_depth,
                    subsample=subsample,
                    random_state=random_state,
                ),
            )
        )

        self.model = Pipeline(steps)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        self.model.fit(X_train, y_train)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def get_feature_importance(self) -> np.ndarray:
        return self.model.named_steps["gb"].feature_importances_


# ============================================================
# Ridge
# ============================================================
class PcaRidgeRegressor:
    """Ridge Regression (linear regression with L2 regularization).

    Simple, fast, and often very effective for spectroscopy.

    Parameters
    ----------
    use_pca : bool
        Whether to apply PCA before regression
    n_components : int
        Number of PCA components
    alpha : float
        Regularization strength
    """

    def __init__(
        self,
        use_pca: bool = True,
        n_components: int = 50,
        alpha: float = 1.0,
    ) -> None:

        steps = [("scaler", StandardScaler())]

        if use_pca:
            steps.append(("pca", PCA(n_components=n_components)))

        steps.append(("ridge", Ridge(alpha=alpha)))

        self.model = Pipeline(steps)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        self.model.fit(X_train, y_train)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def get_coefficients(self) -> np.ndarray:
        return self.model.named_steps["ridge"].coef_


# ============================================================
# ElasticNet
# ============================================================
class PcaElasticNetRegressor:
    """ElasticNet (L1 + L2 combination).

    Good for automatic feature selection.

    Parameters
    ----------
    use_pca : bool
        Whether to apply PCA before regression
    n_components : int
        Number of PCA components
    alpha : float
        Constant that multiplies penalty terms
    l1_ratio : float
        ElasticNet mixing parameter (0 = Ridge, 1 = Lasso)
    """

    def __init__(
        self,
        use_pca: bool = True,
        n_components: int = 50,
        alpha: float = 1.0,
        l1_ratio: float = 0.5,
    ) -> None:

        steps = [("scaler", StandardScaler())]

        if use_pca:
            steps.append(("pca", PCA(n_components=n_components)))

        steps.append(("elasticnet", ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=10000)))

        self.model = Pipeline(steps)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        self.model.fit(X_train, y_train)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def get_coefficients(self) -> np.ndarray:
        return self.model.named_steps["elasticnet"].coef_


# ============================================================
# Available models
# ============================================================
AVAILABLE_MODELS: dict[str, dict[str, Any]] = {
    "svr": {
        "class": "PcaSvrRegressor",
        "default_params": {
            "use_pca": True,
            "n_components": 30,
            "C": 10.0,
            "gamma": "scale",
            "epsilon": 0.1,
        },
        "description": "Support Vector Regression - good for non-linear relationships",
    },
    "random_forest": {
        "class": PcaRandomForestRegressor,
        "default_params": {
            "use_pca": True,
            "n_components": 30,
            "n_estimators": 100,
            "max_depth": 10,
            "min_samples_leaf": 2,
        },
        "description": "Random Forest - robust, handles noise well",
    },
    "gradient_boosting": {
        "class": PcaGradientBoostingRegressor,
        "default_params": {
            "use_pca": True,
            "n_components": 30,
            "n_estimators": 100,
            "learning_rate": 0.1,
            "max_depth": 3,
        },
        "description": "Gradient Boosting - excellent for complex patterns",
    },
    "ridge": {
        "class": PcaRidgeRegressor,
        "default_params": {
            "use_pca": True,
            "n_components": 30,
            "alpha": 10.0,
        },
        "description": "Ridge Regression - simple, fast, often very good",
    },
    "elasticnet": {
        "class": PcaElasticNetRegressor,
        "default_params": {
            "use_pca": True,
            "n_components": 30,
            "alpha": 1.0,
            "l1_ratio": 0.5,
        },
        "description": "ElasticNet - automatic feature selection",
    },
}


def create_model(model_type: str = "svr", params: dict[str, Any] | None = None) -> Any:
    """Create a regression model.
    Parameters
    ----------
    model_type : str
        Model type ("svr", "random_forest", "gradient_boosting", "ridge", "elasticnet")
    params : dict or None
        Model parameters (uses defaults if None)
    Returns
    -------
    Any
        Configured model instance
    Raises
    ------
    ValueError
        If model_type is not available
    Examples
    --------
    >>> model = create_model("random_forest", {"n_estimators": 200, "max_depth": 15})
    >>> model = create_model("ridge", {"alpha": 5.0})
    """
    if model_type not in AVAILABLE_MODELS:
        available = list(AVAILABLE_MODELS.keys())
        raise ValueError(f"Model type '{model_type}' not available. Choose from: {available}")
    model_info = AVAILABLE_MODELS[model_type]
    model_class = model_info["class"]
    default_params = model_info["default_params"].copy()
    # Update with custom parameters
    if params is not None:
        default_params.update(params)
    # Create instance
    if model_type == "svr":
        # Dynamic import to avoid circular dependency
        from models.svr_regressor import PcaSvrRegressor  # noqa: PLC0415

        return PcaSvrRegressor(**default_params)
    else:
        return model_class(**default_params)


def print_available_models() -> None:
    """Print available models with their descriptions."""
    print("=" * 70)
    print("AVAILABLE REGRESSION MODELS")
    print("=" * 70)
    for model_type, info in AVAILABLE_MODELS.items():
        print(f"\n{model_type.upper()}")
        print(f"  Description: {info['description']}")
        print("  Default parameters:")
        for param, value in info["default_params"].items():
            print(f"    - {param}: {value}")
