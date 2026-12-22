"""A small PyTorch MLP with early stopping, wrapped like a scikit-learn classifier."""
import copy

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split
from torch import nn


class TorchClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, hidden=32, lr=0.01, epochs=100, batch_size=256, patience=10, seed=42):
        self.hidden = hidden
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.seed = seed

    def fit(self, X, y):
        torch.manual_seed(self.seed)
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        X_tr, X_va, y_tr, y_va = train_test_split(
            X, y, test_size=0.15, stratify=y, random_state=self.seed)
        X_tr, X_va, y_tr, y_va = map(torch.from_numpy, (X_tr, X_va, y_tr, y_va))
        self.net_ = nn.Sequential(
            nn.Linear(X.shape[1], self.hidden), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(self.hidden, 1))
        opt = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=0.01)
        loss_fn = nn.BCEWithLogitsLoss()
        best, best_state, wait = float("inf"), None, 0
        for _ in range(self.epochs):
            self.net_.train()
            for idx in torch.randperm(len(X_tr)).split(self.batch_size):
                opt.zero_grad()
                loss_fn(self.net_(X_tr[idx]).squeeze(1), y_tr[idx]).backward()
                opt.step()
            self.net_.eval()
            with torch.no_grad():
                val = loss_fn(self.net_(X_va).squeeze(1), y_va).item()
            if val < best:
                best, best_state, wait = val, copy.deepcopy(self.net_.state_dict()), 0
            else:
                wait += 1
                if wait >= self.patience:
                    break
        self.net_.load_state_dict(best_state)
        self.net_.eval()
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        with torch.no_grad():
            p = torch.sigmoid(self.net_(torch.from_numpy(np.asarray(X, dtype=np.float32)))).squeeze(1).numpy()
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
