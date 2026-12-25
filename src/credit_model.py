"""Preprocessing, the MLP and a wrapper that scores raw customer records."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from torch import nn

TARGET = "default.payment.next.month"
RAW_FEATURES = (
    "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
    "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
    *(f"BILL_AMT{month}" for month in range(1, 7)),
    *(f"PAY_AMT{month}" for month in range(1, 7)),
)
PAY_STATUS = ("PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6")
CATEGORICAL = ("SEX", "EDUCATION", "MARRIAGE", *PAY_STATUS)
NUMERICAL = tuple(name for name in RAW_FEATURES if name not in CATEGORICAL)
CATEGORY_LEVELS = {
    "SEX": [1, 2],
    "EDUCATION": [1, 2, 3, 4],
    "MARRIAGE": [1, 2, 3],
    **{name: list(range(-2, 10)) for name in PAY_STATUS},
}


def canonicalize(frame):
    """Return the ordered 23-feature table with undefined education and marriage codes merged into "other"."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Expected a DataFrame with the raw 23 credit feature names.")
    if not frame.columns.is_unique or set(frame.columns) != set(RAW_FEATURES):
        raise ValueError("Input must contain each raw credit feature exactly once.")
    ordered = frame.loc[:, list(RAW_FEATURES)].copy()
    ordered["EDUCATION"] = ordered["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    ordered["MARRIAGE"] = ordered["MARRIAGE"].replace({0: 3})
    return ordered


def make_preprocessor():
    columns = ColumnTransformer(
        [
            ("num", StandardScaler(), list(NUMERICAL)),
            (
                "cat",
                OneHotEncoder(
                    categories=[CATEGORY_LEVELS[name] for name in CATEGORICAL],
                    handle_unknown="error",
                    sparse_output=False,
                    dtype=np.float32,
                ),
                list(CATEGORICAL),
            ),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline([
        ("canonicalize", FunctionTransformer(canonicalize, feature_names_out="one-to-one")),
        ("columns", columns),
    ])


class CreditMLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, inputs):
        return self.network(inputs).squeeze(-1)


@torch.inference_mode()
def tensor_probabilities(model, matrix, device, batch_size=1024):
    matrix = np.asarray(matrix, dtype=np.float32)
    if not len(matrix):
        return np.empty(0, dtype=np.float32)
    return np.concatenate([
        torch.sigmoid(model(torch.as_tensor(matrix[start:start + batch_size], device=device)))
        .cpu().numpy()
        for start in range(0, len(matrix), batch_size)
    ])


class CreditPredictor:
    """Loads the saved model and scores raw rows. The explanation methods use this class."""

    def __init__(self, model_dir, device="cpu"):
        model_dir = Path(model_dir)
        self.device = torch.device(device)
        self.preprocessor = joblib.load(model_dir / "preprocessor.joblib")
        state = torch.load(model_dir / "mlp_credit.pt", map_location=self.device, weights_only=True)
        self.feature_names_in_ = np.asarray(state["raw_feature_names"])
        self.classes_ = np.array([0, 1])
        self.feature_names_out_ = np.asarray(state["transformed_feature_names"])
        if list(self.feature_names_in_) != list(RAW_FEATURES) or list(self.feature_names_out_) != list(
            self.preprocessor.get_feature_names_out()
        ):
            raise ValueError("Saved feature schema differs between the model and preprocessor.")
        self.model = CreditMLP(len(self.feature_names_out_)).to(self.device)
        self.model.load_state_dict(state["state_dict"])
        self.model.eval()
        self.threshold = state["threshold"]

    def transform(self, raw):
        if not isinstance(raw, pd.DataFrame):
            matrix = np.asarray(raw)
            if matrix.ndim != 2 or matrix.shape[1] != len(self.feature_names_in_):
                raise ValueError("Expected a two-dimensional array with the 23 raw features.")
            raw = pd.DataFrame(matrix, columns=self.feature_names_in_)
        return np.asarray(self.preprocessor.transform(raw), dtype=np.float32)

    def predict_proba_tensor(self, inputs):
        """Return differentiable positive-class scores in the saved column order."""
        return torch.sigmoid(self.model(inputs.to(self.device)))

    def predict_proba(self, raw):
        positive = tensor_probabilities(self.model, self.transform(raw), self.device)
        return np.column_stack((1.0 - positive, positive))

    def predict(self, raw):
        return (self.predict_proba(raw)[:, 1] >= self.threshold).astype(np.int64)
