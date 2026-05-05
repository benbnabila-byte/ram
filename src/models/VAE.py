"""
Purpose: Unified Variational Autoencoder (VAE) + Classifier wrapper.

Implements:
1. Standard scaling
2. VAE pretraining (reconstruction + KL)
3. Classifier head on latent representation (fine-tuning)

API:
- train(X_train, y_train)
- predict(X)
- predict_proba(X)
- transform(X)  (optional)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset


# =========================================================================
# 🔹 VAE backbone
# =========================================================================
class _VAE(nn.Module):
    def __init__(self, input_dim, latent_dim, hidden_dims, dropout):
        super().__init__()

        # -------- Encoder --------
        enc_layers = []
        prev = input_dim
        for h in hidden_dims:
            enc_layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        self.encoder = nn.Sequential(*enc_layers)

        self.fc_mu = nn.Linear(prev, latent_dim)
        self.fc_logvar = nn.Linear(prev, latent_dim)

        # -------- Decoder --------
        dec_layers = []
        prev = latent_dim
        for h in reversed(hidden_dims):
            dec_layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        dec_layers += [nn.Linear(prev, input_dim)]
        self.decoder = nn.Sequential(*dec_layers)

    def encode(self, x):
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    @staticmethod
    def reparameterize(mu, logvar):
        # z = mu + sigma * eps, sigma = exp(0.5*logvar)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_hat = self.decode(z)
        return x_hat, mu, logvar, z


# =========================================================================
# 🔹 Unified VAE + Classifier
# =========================================================================
class VaeClassifier:
    """
    Raman AI Classifier: VAE pretraining + classifier on latent space.

    Parameters
    ----------
    latent_dim : int
        Size of latent embedding (e.g., 16–128).
    hidden_dims : tuple[int, ...]
        Hidden layer sizes for encoder/decoder (e.g., (512, 256)).
    dropout : float
        Dropout probability.
    beta : float
        Weight on KL term (beta-VAE). Try 0.1–1.0.
    pretrain_epochs : int
        Epochs for VAE pretraining.
    finetune_epochs : int
        Epochs for classifier fine-tuning.
    batch_size : int
        Batch size.
    lr_vae : float
        Learning rate for VAE.
    lr_clf : float
        Learning rate for classifier fine-tune.
    freeze_encoder : bool
        Freeze encoder during fine-tuning.
    use_mu_for_classif : bool
        If True, use mu as deterministic embedding for classification (often more stable).
        If False, use sampled z (stochastic).
    device : str
        'cpu' or 'cuda'
    """

    def __init__(
        self,
        latent_dim=32,
        hidden_dims=(512, 256),
        dropout=0.2,
        beta=0.3,
        pretrain_epochs=100,
        finetune_epochs=80,
        batch_size=128,
        lr_vae=1e-3,
        lr_clf=5e-4,
        freeze_encoder=False,
        use_mu_for_classif=True,
        device=None,
    ):
        self.latent_dim = latent_dim
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        self.beta = beta
        self.pretrain_epochs = pretrain_epochs
        self.finetune_epochs = finetune_epochs
        self.batch_size = batch_size
        self.lr_vae = lr_vae
        self.lr_clf = lr_clf
        self.freeze_encoder = freeze_encoder
        self.use_mu_for_classif = use_mu_for_classif
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()

        self.vae = None
        self.classifier = None
        self.n_classes = None

    # ------------------------------------------------------------------
    # ✅ Loss components
    # ------------------------------------------------------------------
    @staticmethod
    def _kl_divergence(mu, logvar):
        # KL(q(z|x) || N(0,1)) = -0.5 * sum(1 + logvar - mu^2 - exp(logvar))
        return -0.5 * torch.mean(torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=1))

    # ------------------------------------------------------------------
    # ✅ Train: VAE pretrain then classifier fine-tune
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
        self.vae = _VAE(
            input_dim=input_dim,
            latent_dim=self.latent_dim,
            hidden_dims=self.hidden_dims,
            dropout=self.dropout,
        ).to(self.device)

        self.classifier = nn.Linear(self.latent_dim, self.n_classes).to(self.device)

        # ---------------------------
        # 1) Pretrain VAE
        # ---------------------------
        vae_opt = torch.optim.Adam(self.vae.parameters(), lr=self.lr_vae, weight_decay=1e-4)
        recon_loss_fn = nn.MSELoss()

        self.vae.train()
        for _ in range(self.pretrain_epochs):
            for xb, _ in loader:
                xb = xb.to(self.device)

                vae_opt.zero_grad()
                xb_hat, mu, logvar, _ = self.vae(xb)

                recon = recon_loss_fn(xb_hat, xb)
                kl = self._kl_divergence(mu, logvar)
                loss = recon + self.beta * kl

                loss.backward()
                vae_opt.step()

        # ---------------------------
        # 2) Fine-tune classifier
        # ---------------------------
        if self.freeze_encoder:
            for p in self.vae.encoder.parameters():
                p.requires_grad = False
            for p in self.vae.fc_mu.parameters():
                p.requires_grad = False
            for p in self.vae.fc_logvar.parameters():
                p.requires_grad = False

        params = list(self.classifier.parameters()) + (
            []
            if self.freeze_encoder
            else list(self.vae.encoder.parameters())
            + list(self.vae.fc_mu.parameters())
            + list(self.vae.fc_logvar.parameters())
        )

        clf_opt = torch.optim.Adam(params, lr=self.lr_clf, weight_decay=1e-4)
        clf_loss_fn = nn.CrossEntropyLoss()

        self.vae.train()
        self.classifier.train()
        for _ in range(self.finetune_epochs):
            for xb, yb in loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)

                clf_opt.zero_grad()

                mu, logvar = self.vae.encode(xb)
                if self.use_mu_for_classif:
                    z_used = mu
                else:
                    z_used = _VAE.reparameterize(mu, logvar)

                logits = self.classifier(z_used)
                loss = clf_loss_fn(logits, yb)
                loss.backward()
                clf_opt.step()

        return self

    # ------------------------------------------------------------------
    # ✅ Predict probabilities
    # ------------------------------------------------------------------
    def predict_proba(self, X):
        self.vae.eval()
        self.classifier.eval()

        X_scaled = self.scaler.transform(X)
        X_tensor = torch.tensor(X_scaled, dtype=torch.float32).to(self.device)

        with torch.no_grad():
            mu, logvar = self.vae.encode(X_tensor)
            z_used = mu if self.use_mu_for_classif else _VAE.reparameterize(mu, logvar)
            logits = self.classifier(z_used)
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
        """Return deterministic latent embedding (mu) for each sample."""
        self.vae.eval()

        X_scaled = self.scaler.transform(X)
        X_tensor = torch.tensor(X_scaled, dtype=torch.float32).to(self.device)

        with torch.no_grad():
            mu, _ = self.vae.encode(X_tensor)

        return mu.cpu().numpy()
