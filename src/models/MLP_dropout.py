"""
Purpose: Unified Deep MLP + Dropout wrapper.

Implements:
1. Standard scaling
2. Deep fully-connected network with Dropout
3. Softmax classification

Same interface as other models:
- train(X_train, y_train)
- predict(X)
- predict_proba(X)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset


# =========================================================================
# 🔹 MLP with Dropout (PyTorch)
# =========================================================================
class _MlpDropout(nn.Module):
    def __init__(self, input_dim, hidden_dims, n_classes, dropout):
        super().__init__()

        layers = []
        prev_dim = input_dim

        for h in hidden_dims:
            layers.append(nn.Linear(prev_dim, h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = h

        self.feature_extractor = nn.Sequential(*layers)
        self.classifier = nn.Linear(prev_dim, n_classes)

    def forward(self, x):
        x = self.feature_extractor(x)
        return self.classifier(x)


# =========================================================================
# 🔹 Unified MLP + Dropout Classifier
# =========================================================================
class MlpDropoutClassifier:
    """
    Raman AI Classifier: Deep MLP with Dropout regularization.

    Parameters
    ----------
    hidden_dims : tuple[int, ...]
        Sizes of hidden layers.
    dropout : float
        Dropout probability (0.2–0.5 typical).
    epochs : int
        Number of training epochs.
    batch_size : int
        Batch size.
    lr : float
        Learning rate.
    device : str
        'cpu' or 'cuda'
    """

    def __init__(
        self,
        hidden_dims=(512, 256, 128),
        dropout=0.3,
        epochs=120,
        batch_size=128,
        lr=1e-3,
        device=None,
    ):
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()

        self.model = None
        self.n_classes = None

    # ------------------------------------------------------------------
    # ✅ Train
    # ------------------------------------------------------------------
    def train(self, X_train, y_train):
        """
        Train the MLP + Dropout model.

        Returns
        -------
        self
        """
        # Encode labels
        y_enc = self.label_encoder.fit_transform(y_train)
        self.n_classes = len(np.unique(y_enc))

        # Scale input
        X_scaled = self.scaler.fit_transform(X_train)

        # Torch tensors
        X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
        y_tensor = torch.tensor(y_enc, dtype=torch.long)

        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        # Init model
        self.model = _MlpDropout(
            input_dim=X_train.shape[1],
            hidden_dims=self.hidden_dims,
            n_classes=self.n_classes,
            dropout=self.dropout,
        ).to(self.device)

        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=1e-4,  # L2 regularization
        )
        criterion = nn.CrossEntropyLoss()

        # Training loop
        self.model.train()
        for _ in range(self.epochs):
            for xb, yb in loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)

                optimizer.zero_grad()
                logits = self.model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()

        return self

    # ------------------------------------------------------------------
    # ✅ Predict labels
    # ------------------------------------------------------------------
    def predict(self, X):
        proba = self.predict_proba(X)
        y_idx = np.argmax(proba, axis=1)
        return self.label_encoder.inverse_transform(y_idx)

    # ------------------------------------------------------------------
    # ✅ Predict probabilities
    # ------------------------------------------------------------------
    def predict_proba(self, X):
        self.model.eval()

        X_scaled = self.scaler.transform(X)
        X_tensor = torch.tensor(X_scaled, dtype=torch.float32).to(self.device)

        with torch.no_grad():
            logits = self.model(X_tensor)
            proba = F.softmax(logits, dim=1)

        return proba.cpu().numpy()
