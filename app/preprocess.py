"""EEG Signal Preprocessing Pipeline for Epilepsy Detection.

Handles loading, normalization, and segmentation of EEG feature data
from the BEED dataset (16 EEG features X1-X16, 4-class target y).
"""

import os
import logging
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

CLASS_NAMES = {
    0: "Healthy",
    1: "Generalized Seizure",
    2: "Focal Seizure",
    3: "Seizure Event",
}

CLASS_COLORS = {
    0: "#28a745",   # green
    1: "#ffc107",   # yellow
    2: "#fd7e14",   # orange
    3: "#dc3545",   # red
}


class EEGPreprocessor:
    """Handles loading, scaling, and splitting of EEG feature data."""

    def __init__(self, feature_columns=None, target_column="y", test_size=0.15,
                 val_size=0.15, random_state=42):
        self.feature_columns = feature_columns
        self.target_column = target_column
        self.test_size = test_size
        self.val_size = val_size
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_names = None
        self.n_features = None
        self.n_classes = None
        self.class_names = None

    def load_csv(self, filepath):
        """Load EEG feature data from a CSV file."""
        df = pd.read_csv(filepath)
        if self.target_column not in df.columns:
            raise ValueError(f"Target column '{self.target_column}' not found in CSV")
        if self.feature_columns is None:
            self.feature_columns = [c for c in df.columns if c != self.target_column]
        self.feature_names = list(self.feature_columns)
        self.n_features = len(self.feature_columns)
        X = df[self.feature_columns].values.astype("float32")
        y = df[self.target_column].values
        return X, y, df

    def fit(self, X, y):
        """Fit scaler and label encoder on training data."""
        self.scaler.fit(X)
        self.label_encoder.fit(y)
        self.n_classes = len(self.label_encoder.classes_)
        self.class_names = [CLASS_NAMES.get(int(c), f"Class {c}")
                            for c in self.label_encoder.classes_]
        logger.info(f"Fitted preprocessor: {self.n_features} features, {self.n_classes} classes: {self.class_names}")
        return self

    def transform(self, X, y=None):
        """Scale features and encode labels."""
        X_scaled = self.scaler.transform(X)
        if y is not None:
            y_enc = self.label_encoder.transform(y)
            return X_scaled, y_enc
        return X_scaled

    def fit_transform(self, X, y):
        """Fit and transform training data."""
        self.fit(X, y)
        return self.transform(X, y)

    def split_train_val_test(self, X, y):
        """Split data into train/validation/test sets (70/15/15)."""
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state,
            stratify=y
        )
        val_relative = self.val_size / (1 - self.test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_relative, random_state=self.random_state,
            stratify=y_temp
        )
        logger.info(f"Split: train={X_train.shape}, val={X_val.shape}, test={X_test.shape}")
        return X_train, X_val, X_test, y_train, y_val, y_test

    def preprocess_file(self, filepath):
        """Full pipeline: load -> fit -> split -> scale."""
        X, y, df = self.load_csv(filepath)
        X_scaled, y_enc = self.fit_transform(X, y)
        X_train, X_val, X_test, y_train, y_val, y_test = self.split_train_val_test(X_scaled, y_enc)
        return {
            "X_train": X_train, "X_val": X_val, "X_test": X_test,
            "y_train": y_train, "y_val": y_val, "y_test": y_test,
            "df": df, "X": X_scaled, "y": y_enc,
        }

    def transform_single(self, features):
        """Transform a single feature vector for prediction."""
        features = np.asarray(features, dtype="float32").reshape(1, -1)
        return self.scaler.transform(features)

    def save(self, filepath):
        with open(filepath, "wb") as f:
            pickle.dump(self, f)
        logger.info(f"Preprocessor saved to {filepath}")

    @staticmethod
    def load(filepath):
        with open(filepath, "rb") as f:
            obj = pickle.load(f)
        logger.info(f"Preprocessor loaded from {filepath}")
        return obj
