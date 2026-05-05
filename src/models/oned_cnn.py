"""
Purpose: Unified 1D-CNN classifier for Raman spectra.

Implements:
1. Standard scaling
2. 1D Convolutional Neural Network
3. Softmax classification

Compatible with PcaSvmClassifier interface.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset


# =========================================================================
# 🔹 1D CNN model
# =========================================================================
class _Cnn1D(nn.Module):
    def __init__(self, n_classes, n_features):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )

        self.classifier = nn.Linear(128, n_classes)

    def forward(self, x):
        x = self.net(x)
        x = x.squeeze(-1)
        return self.classifier(x)


# =========================================================================
# 🔹 Unified CNN 1D Classifier
# =========================================================================
class Cnn1DClassifier:
    """
    Raman AI Classifier: 1D CNN on full spectrum.

    Parameters
    ----------
    epochs : int
        Number of training epochs.
    batch_size : int
        Batch size.
    lr : float
        Learning rate.
    device : str
        'cpu' or 'cuda'
    """

    def __init__(self, epochs=30, batch_size=64, lr=1e-3, device=None):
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
        Train the CNN model.

        Returns
        -------
        self
        """
        # Encode labels
        y_enc = self.label_encoder.fit_transform(y_train)
        self.n_classes = len(np.unique(y_enc))

        # Scale spectra
        X_scaled = self.scaler.fit_transform(X_train)

        # To torch tensors
        X_tensor = torch.tensor(X_scaled, dtype=torch.float32).unsqueeze(1)
        y_tensor = torch.tensor(y_enc, dtype=torch.long)

        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        # Init model
        self.model = _Cnn1D(
            n_classes=self.n_classes,
            n_features=X_train.shape[1],
        ).to(self.device)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        criterion = nn.CrossEntropyLoss()

        # Training loop
        self.model.train()
        for epoch in range(self.epochs):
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
    # ✅ Predict class labels
    # ------------------------------------------------------------------
    def predict(self, X):
        """
        Predict class labels.

        Returns
        -------
        y_pred : np.ndarray
        """
        proba = self.predict_proba(X)
        y_idx = np.argmax(proba, axis=1)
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
        self.model.eval()

        X_scaled = self.scaler.transform(X)
        X_tensor = torch.tensor(X_scaled, dtype=torch.float32).unsqueeze(1).to(self.device)

        with torch.no_grad():
            logits = self.model(X_tensor)
            proba = F.softmax(logits, dim=1)

        return proba.cpu().numpy()
