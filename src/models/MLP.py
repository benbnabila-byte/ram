"""
Purpose: Unified MLP (deep fully-connected) wrapper.

Implements:
1. Standard scaling
2. Deep MLP classifier (scikit-learn)
3. Predict labels + probabilities

Same interface as other models:
- train(X_train, y_train)
- predict(X)
- predict_proba(X)
"""

from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler


# =========================================================================
# 🔹 Unified Deep MLP Classifier
# =========================================================================
class DeepMlpClassifier:
    """
    Raman AI Classifier: Standard scaling + Deep MLP (fully-connected).

    Parameters
    ----------
    hidden_layer_sizes : tuple[int, ...]
        Sizes of hidden layers (e.g., (512, 256, 128)).
    activation : str
        'relu', 'tanh', 'logistic', 'identity'.
    alpha : float
        L2 regularization (weight decay).
    learning_rate_init : float
        Initial learning rate.
    max_iter : int
        Max training epochs for sklearn MLP.
    batch_size : int
        Batch size (can be int or 'auto').
    early_stopping : bool
        Whether to use early stopping with a validation split.
    validation_fraction : float
        Fraction of training data used as validation if early_stopping=True.
    random_state : int
        Random seed.
    """

    def __init__(
        self,
        hidden_layer_sizes=(512, 256, 128),
        activation="relu",
        alpha=1e-4,
        learning_rate_init=1e-3,
        max_iter=200,
        batch_size=64,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=42,
    ):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.activation = activation
        self.alpha = alpha
        self.learning_rate_init = learning_rate_init
        self.max_iter = max_iter
        self.batch_size = batch_size
        self.early_stopping = early_stopping
        self.validation_fraction = validation_fraction
        self.random_state = random_state

        # Encode labels to integers internally, then map back
        self.label_encoder = LabelEncoder()

        # Internal scikit-learn pipeline: scaler -> MLP
        self.model = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "mlp",
                    MLPClassifier(
                        hidden_layer_sizes=self.hidden_layer_sizes,
                        activation=self.activation,
                        solver="adam",
                        alpha=self.alpha,
                        learning_rate_init=self.learning_rate_init,
                        batch_size=self.batch_size,
                        max_iter=self.max_iter,
                        early_stopping=self.early_stopping,
                        validation_fraction=self.validation_fraction,
                        n_iter_no_change=10,
                        random_state=self.random_state,
                        verbose=False,
                    ),
                ),
            ]
        )

    # ------------------------------------------------------------------
    # ✅ Fit
    # ------------------------------------------------------------------
    def train(self, X_train, y_train):
        """
        Train the Deep MLP model.

        Returns
        -------
        self
        """
        y_enc = self.label_encoder.fit_transform(y_train)
        self.model.fit(X_train, y_enc)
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
        y_idx = self.model.predict(X)
        return self.label_encoder.inverse_transform(y_idx)

    # ------------------------------------------------------------------
    # ✅ Predict class probabilities
    # ------------------------------------------------------------------
    def predict_proba(self, X):
        """
        Predict class probabilities.

        Returns
        -------
        proba : np.ndarray  (N × C)
        """
        # sklearn returns probs aligned with classes_ of the MLP (which are ints 0..C-1 here)
        return self.model.predict_proba(X)

    # ------------------------------------------------------------------
    # ✅ Optional: training diagnostics
    # ------------------------------------------------------------------
    def get_loss_curve(self):
        """Return the loss curve from sklearn MLP (after training)."""
        mlp = self.model.named_steps["mlp"]
        return getattr(mlp, "loss_curve_", None)

    def get_n_iter(self):
        """Return number of iterations actually run."""
        mlp = self.model.named_steps["mlp"]
        return getattr(mlp, "n_iter_", None)
