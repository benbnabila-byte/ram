"""
Purpose: Unified Autoencoder (AE) + Classifier wrapper.

Implements:
1. Standard scaling
2. Autoencoder pretraining (reconstruction)
3. Classifier head on latent embedding (fine-tuning)

API:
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
# 🔹 Autoencoder backbone
# =========================================================================
class _Autoencoder(nn.Module):
    def __init__(self, input_dim, latent_dim, hidden_dims, dropout):
        super().__init__()

        # -------- Encoder --------
        enc_layers = []
        prev = input_dim
        for h in hidden_dims:
            enc_layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        enc_layers += [nn.Linear(prev, latent_dim)]
        self.encoder = nn.Sequential(*enc_layers)

        # -------- Decoder --------
        dec_layers = []
        prev = latent_dim
        for h in reversed(hidden_dims):
            dec_layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        dec_layers += [nn.Linear(prev, input_dim)]
        self.decoder = nn.Sequential(*dec_layers)

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        z = self.encode(x)
        x_hat = self.decode(z)
        return x_hat, z


# =========================================================================
# 🔹 Unified AE + Classifier
# =========================================================================
class AutoencoderClassifier:
    """
    Raman AI Classifier: Autoencoder pretraining + classifier on latent space.

    Parameters
    ----------
    latent_dim : int
        Size of latent embedding (e.g., 32–256).
    hidden_dims : tuple[int, ...]
        Hidden layer sizes for encoder/decoder (e.g., (512, 256)).
    dropout : float
        Dropout probability.
    pretrain_epochs : int
        Epochs for reconstruction pretraining.
    finetune_epochs : int
        Epochs for classifier fine-tuning.
    batch_size : int
        Batch size.
    lr_ae : float
        Learning rate for AE pretraining.
    lr_clf : float
        Learning rate for fine-tuning classifier.
    freeze_encoder : bool
        If True, encoder is frozen during classifier fine-tune (often stable on small datasets).
    device : str
        'cpu' or 'cuda'
    """

    def __init__(
        self,
        latent_dim=64,
        hidden_dims=(512, 256),
        dropout=0.2,
        pretrain_epochs=80,
        finetune_epochs=80,
        batch_size=128,
        lr_ae=1e-3,
        lr_clf=5e-4,
        freeze_encoder=False,
        device=None,
    ):
        self.latent_dim = latent_dim
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        self.pretrain_epochs = pretrain_epochs
        self.finetune_epochs = finetune_epochs
        self.batch_size = batch_size
        self.lr_ae = lr_ae
        self.lr_clf = lr_clf
        self.freeze_encoder = freeze_encoder
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()

        self.ae = None
        self.classifier = None
        self.n_classes = None

    # ------------------------------------------------------------------
    # ✅ Train: AE pretrain then classifier fine-tune
    # ------------------------------------------------------------------
    def train(self, X_train, y_train):
        # Encode labels
        y_enc = self.label_encoder.fit_transform(y_train)
        self.n_classes = len(np.unique(y_enc))

        # Scale inputs
        X_scaled = self.scaler.fit_transform(X_train)

        # DataLoader
        X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
        y_tensor = torch.tensor(y_enc, dtype=torch.long)

        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        # Init models
        input_dim = X_train.shape[1]
        self.ae = _Autoencoder(
            input_dim=input_dim,
            latent_dim=self.latent_dim,
            hidden_dims=self.hidden_dims,
            dropout=self.dropout,
        ).to(self.device)

        self.classifier = nn.Linear(self.latent_dim, self.n_classes).to(self.device)

        # ---------------------------
        # 1) Pretrain AE (reconstruction)
        # ---------------------------
        ae_opt = torch.optim.Adam(self.ae.parameters(), lr=self.lr_ae, weight_decay=1e-4)
        recon_loss_fn = nn.MSELoss()

        self.ae.train()
        for _ in range(self.pretrain_epochs):
            for xb, _ in loader:
                xb = xb.to(self.device)

                ae_opt.zero_grad()
                xb_hat, _ = self.ae(xb)
                loss = recon_loss_fn(xb_hat, xb)
                loss.backward()
                ae_opt.step()

        # ---------------------------
        # 2) Fine-tune classifier on latent
        # ---------------------------
        if self.freeze_encoder:
            for p in self.ae.encoder.parameters():
                p.requires_grad = False

        params = list(self.classifier.parameters()) + (
            [] if self.freeze_encoder else list(self.ae.encoder.parameters())
        )
        clf_opt = torch.optim.Adam(params, lr=self.lr_clf, weight_decay=1e-4)
        clf_loss_fn = nn.CrossEntropyLoss()

        self.ae.train()
        self.classifier.train()
        for _ in range(self.finetune_epochs):
            for xb, yb in loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)

                clf_opt.zero_grad()
                z = self.ae.encode(xb)
                logits = self.classifier(z)
                loss = clf_loss_fn(logits, yb)
                loss.backward()
                clf_opt.step()

        return self

    # ------------------------------------------------------------------
    # ✅ Predict probabilities
    # ------------------------------------------------------------------
    def predict_proba(self, X):
        self.ae.eval()
        self.classifier.eval()

        X_scaled = self.scaler.transform(X)
        X_tensor = torch.tensor(X_scaled, dtype=torch.float32).to(self.device)

        with torch.no_grad():
            z = self.ae.encode(X_tensor)
            logits = self.classifier(z)
            proba = F.softmax(logits, dim=1)

        return proba.cpu().numpy()

    # ------------------------------------------------------------------
    # ✅ Predict labels
    # ------------------------------------------------------------------
    def predict(self, X):
        proba = self.predict_proba(X)
        y_idx = np.argmax(proba, axis=1)
        return self.label_encoder.inverse_transform(y_idx)

    # ------------------------------------------------------------------
    # ✅ Optional: get latent embeddings
    # ------------------------------------------------------------------
    def transform(self, X):
        """Return latent embedding z for each sample."""
        self.ae.eval()

        X_scaled = self.scaler.transform(X)
        X_tensor = torch.tensor(X_scaled, dtype=torch.float32).to(self.device)

        with torch.no_grad():
            z = self.ae.encode(X_tensor)

        return z.cpu().numpy()
