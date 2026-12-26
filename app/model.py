"""Enhanced Deep Learning and Traditional ML Models for Multi-Class Epilepsy Detection."""

import os
import logging
import pickle
import inspect
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, models, callbacks, regularizers
    TF_AVAILABLE = True
except Exception as e:
    logger.warning(f"TensorFlow not available: {e}")
    TF_AVAILABLE = False

from sklearn.ensemble import RandomForestClassifier, VotingClassifier, StackingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.utils.class_weight import compute_class_weight

TRADITIONAL_MODELS = {
    "random_forest", "svm", "logistic_regression",
    "knn", "decision_tree", "naive_bayes",
    "stacking",
}

# ---------------------------------------------------------------------------
# Attention & Residual Building Blocks
# ---------------------------------------------------------------------------

def se_attention_block(inputs, reduction_ratio=4):
    """Squeeze-and-Excitation channel attention block."""
    channels = inputs.shape[-1]
    se = layers.GlobalAveragePooling1D()(inputs) if len(inputs.shape) == 3 else layers.GlobalAveragePooling1D()(tf.expand_dims(inputs, -1)) if TF_AVAILABLE else inputs
    # For 2D input (batch, features), use a simple channel-wise attention
    se = layers.Dense(channels // reduction_ratio, activation="relu")(se)
    se = layers.Dense(channels, activation="sigmoid")(se)
    if len(inputs.shape) == 2:
        # inputs: (batch, features), se: (batch, features)
        return layers.Multiply()([inputs, se])
    return layers.Multiply()([inputs, se])


def residual_mlp_block(inputs, units, dropout_rate=0.3, l2_reg=1e-4):
    """Residual MLP block with skip connection."""
    x = layers.Dense(units, activation="relu",
                     kernel_regularizer=regularizers.l2(l2_reg))(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(units,
                     kernel_regularizer=regularizers.l2(l2_reg))(x)
    x = layers.BatchNormalization()(x)
    # Skip connection: project inputs if dimensions differ
    if inputs.shape[-1] != units:
        inputs_proj = layers.Dense(units)(inputs)
    else:
        inputs_proj = inputs
    x = layers.Add()([x, inputs_proj])
    x = layers.Activation("relu")(x)
    return x


def residual_conv1d_block(inputs, filters, kernel_size=3, dropout_rate=0.3, l2_reg=1e-4):
    """Residual Conv1D block with skip connection."""
    x = layers.Conv1D(filters, kernel_size, padding="same",
                      kernel_regularizer=regularizers.l2(l2_reg))(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Conv1D(filters, kernel_size, padding="same",
                      kernel_regularizer=regularizers.l2(l2_reg))(x)
    x = layers.BatchNormalization()(x)
    # Skip connection
    if inputs.shape[-1] != filters:
        inputs_proj = layers.Conv1D(filters, 1, padding="same")(inputs)
    else:
        inputs_proj = inputs
    x = layers.Add()([x, inputs_proj])
    x = layers.Activation("relu")(x)
    return x


# ---------------------------------------------------------------------------
# Label Smoothing Loss
# ---------------------------------------------------------------------------

class LabelSmoothingCrossEntropy(keras.losses.Loss):
    """Label smoothing cross-entropy loss to prevent overconfident predictions."""

    def __init__(self, label_smoothing=0.1, **kwargs):
        super().__init__(**kwargs)
        self.label_smoothing = label_smoothing

    def call(self, y_true, y_pred):
        y_true = tf.cast(y_true, tf.int32)
        # Flatten to 1D in case labels come as (batch, 1) or similar
        y_true = tf.reshape(y_true, [-1])
        num_classes = y_pred.shape[-1]
        # Convert labels to one-hot with smoothing
        y_true_onehot = tf.one_hot(y_true, depth=num_classes)
        y_true_smooth = y_true_onehot * (1.0 - self.label_smoothing) + \
                        self.label_smoothing / tf.cast(num_classes, tf.float32)
        return keras.losses.categorical_crossentropy(y_true_smooth, y_pred, from_logits=False)

    def get_config(self):
        config = super().get_config()
        config.update({"label_smoothing": self.label_smoothing})
        return config


# ---------------------------------------------------------------------------
# Model Builders
# ---------------------------------------------------------------------------

def build_mlp_model(input_shape, num_classes=4, hidden_units=(256, 128, 64, 32),
                    dropout_rate=0.3, l2_reg=1e-4, learning_rate=0.001,
                    label_smoothing=0.1, use_attention=True):
    """Build an enhanced MLP with residual connections, attention, and regularization.

    input_shape: (n_features,) e.g. (16,)
    num_classes: number of seizure classes (4 for BEED dataset)
    """
    if not TF_AVAILABLE:
        raise ImportError("TensorFlow is required to build the model.")

    inputs = keras.Input(shape=input_shape)
    x = inputs

    # Initial projection
    x = layers.Dense(hidden_units[0], activation="relu",
                     kernel_regularizer=regularizers.l2(l2_reg))(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate)(x)

    # Residual MLP blocks
    for i, units in enumerate(hidden_units):
        x = residual_mlp_block(x, units, dropout_rate=dropout_rate, l2_reg=l2_reg)
        if use_attention:
            x = se_attention_block(x, reduction_ratio=4)

    # Final classification head
    x = layers.Dense(64, activation="relu",
                     kernel_regularizer=regularizers.l2(l2_reg))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate * 0.5)(x)
    outputs = layers.Dense(num_classes, activation="softmax",
                           kernel_regularizer=regularizers.l2(l2_reg))(x)

    model = models.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=LabelSmoothingCrossEntropy(label_smoothing=label_smoothing),
        metrics=["accuracy"],
    )
    return model


def build_cnn1d_model(input_shape, num_classes=4, filters=(64, 128, 256),
                      learning_rate=0.001, label_smoothing=0.1,
                      dropout_rate=0.3, l2_reg=1e-4, use_attention=True):
    """Build an enhanced 1D CNN with residual blocks, attention, and more filters.

    Treats the 16 EEG features as a short sequence.
    """
    if not TF_AVAILABLE:
        raise ImportError("TensorFlow is required to build the model.")

    inputs = keras.Input(shape=input_shape)
    x = layers.Reshape((input_shape[0], 1))(inputs)

    # Initial conv
    x = layers.Conv1D(filters[0], 3, padding="same",
                      kernel_regularizer=regularizers.l2(l2_reg))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(dropout_rate * 0.5)(x)

    # Residual Conv1D blocks with increasing filters
    for i, f in enumerate(filters):
        x = residual_conv1d_block(x, f, dropout_rate=dropout_rate, l2_reg=l2_reg)
        x = layers.MaxPooling1D(2)(x)
        x = layers.Dropout(dropout_rate)(x)
        if use_attention and i < len(filters) - 1:
            # SE attention on 3D tensor
            se = layers.GlobalAveragePooling1D()(x)
            se = layers.Dense(f // 4, activation="relu")(se)
            se = layers.Dense(f, activation="sigmoid")(se)
            se = layers.Reshape((1, f))(se)
            x = layers.Multiply()([x, se])

    # Global pooling
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(128, activation="relu",
                     kernel_regularizer=regularizers.l2(l2_reg))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(64, activation="relu",
                     kernel_regularizer=regularizers.l2(l2_reg))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate * 0.5)(x)
    outputs = layers.Dense(num_classes, activation="softmax",
                           kernel_regularizer=regularizers.l2(l2_reg))(x)

    model = models.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=LabelSmoothingCrossEntropy(label_smoothing=label_smoothing),
        metrics=["accuracy"],
    )
    return model


def build_random_forest_model(num_classes=4, n_estimators=500, max_depth=None,
                              min_samples_split=2, min_samples_leaf=1,
                              random_state=42, class_weight="balanced"):
    """Build an enhanced Random Forest classifier."""
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
        n_jobs=-1,
        class_weight=class_weight,
        bootstrap=True,
        oob_score=True,
    )


def build_svm_model(num_classes=4, C=10.0, kernel="rbf", gamma="scale",
                    random_state=42, class_weight="balanced"):
    """Build an enhanced SVM classifier."""
    return SVC(
        C=C,
        kernel=kernel,
        gamma=gamma,
        probability=True,
        random_state=random_state,
        class_weight=class_weight,
    )


def build_logistic_regression_model(num_classes=4, C=10.0, max_iter=5000,
                                    random_state=42, class_weight="balanced"):
    """Build an enhanced Logistic Regression classifier."""
    return LogisticRegression(
        C=C,
        max_iter=max_iter,
        multi_class="multinomial",
        solver="lbfgs",
        random_state=random_state,
        n_jobs=-1,
        class_weight=class_weight,
    )


def build_knn_model(num_classes=4, n_neighbors=1, weights="distance",
                    algorithm="auto", metric="minkowski", p=2):
    """Build an enhanced KNN classifier.
    
    n_neighbors=1 often works best on clean, well-separated EEG feature data.
    """
    return KNeighborsClassifier(
        n_neighbors=n_neighbors,
        weights=weights,
        algorithm=algorithm,
        metric=metric,
        p=p,
        n_jobs=-1,
    )


def build_decision_tree_model(num_classes=4, max_depth=None,
                              min_samples_split=2, min_samples_leaf=1,
                              random_state=42, class_weight="balanced"):
    """Build an enhanced Decision Tree classifier."""
    return DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
        class_weight=class_weight,
    )


def build_naive_bayes_model(num_classes=4, var_smoothing=1e-9):
    """Build an enhanced Gaussian Naive Bayes classifier."""
    return GaussianNB(var_smoothing=var_smoothing)


def build_voting_ensemble(models_dict, weights=None):
    """Build a voting ensemble from trained models.
    
    models_dict: dict of {model_type: trained_sklearn_model}
    Uses soft voting (averages predicted probabilities) which typically
    outperforms hard voting.
    """
    estimators = []
    for mt, model in models_dict.items():
        if mt in TRADITIONAL_MODELS:
            estimators.append((mt, model))
    if len(estimators) < 2:
        raise ValueError("Need at least 2 traditional ML models for voting ensemble")
    return VotingClassifier(estimators=estimators, voting="soft", weights=weights, n_jobs=-1)


def build_stacking_ensemble(models_dict=None, cv=5):
    """Build a stacking ensemble from trained base models.
    
    Uses a Logistic Regression meta-learner to combine base model predictions.
    Typically outperforms simple voting ensembles.
    
    models_dict: dict of {model_type: trained_sklearn_model} or None to build fresh
    cv: cross-validation folds for stacking
    """
    from sklearn.linear_model import LogisticRegression
    
    base_models = []
    for mt, model in models_dict.items():
        if mt in TRADITIONAL_MODELS:
            base_models.append((mt, model))
    
    if len(base_models) < 2:
        raise ValueError("Need at least 2 traditional ML models for stacking ensemble")
    
    stack = StackingClassifier(
        estimators=base_models,
        final_estimator=LogisticRegression(max_iter=5000, random_state=42),
        cv=cv,
        n_jobs=-1,
        passthrough=False,
    )
    return stack


# ---------------------------------------------------------------------------
# EpilepsyDetector Class
# ---------------------------------------------------------------------------

class EpilepsyDetector:
    """Wrapper for training, evaluating, and predicting with the epilepsy model.
    Supports both deep learning (MLP, CNN1D) and traditional ML models
    (Random Forest, SVM, Logistic Regression, KNN, Decision Tree, Naive Bayes).
    """

    DL_MODELS = {"mlp", "cnn1d"}

    def __init__(self, model_path=None, input_shape=None, num_classes=4,
                 model_type="mlp", learning_rate=0.001):
        self.model_path = model_path
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model_type = model_type
        self.learning_rate = learning_rate
        self.model = None
        self.history = None
        self.class_names = None
        self.class_weights = None
        self.is_traditional = model_type in TRADITIONAL_MODELS

        if model_path and os.path.exists(model_path):
            self.load(model_path)
        elif input_shape or self.is_traditional:
            self.build()

    def build(self):
        if self.model_type == "cnn1d":
            self.model = build_cnn1d_model(self.input_shape, self.num_classes,
                                           learning_rate=self.learning_rate)
        elif self.model_type == "mlp":
            self.model = build_mlp_model(self.input_shape, self.num_classes,
                                         learning_rate=self.learning_rate)
        elif self.model_type == "random_forest":
            self.model = build_random_forest_model(num_classes=self.num_classes)
        elif self.model_type == "svm":
            self.model = build_svm_model(num_classes=self.num_classes)
        elif self.model_type == "logistic_regression":
            self.model = build_logistic_regression_model(num_classes=self.num_classes)
        elif self.model_type == "knn":
            self.model = build_knn_model(num_classes=self.num_classes)
        elif self.model_type == "decision_tree":
            self.model = build_decision_tree_model(num_classes=self.num_classes)
        elif self.model_type == "naive_bayes":
            self.model = build_naive_bayes_model(num_classes=self.num_classes)
        elif self.model_type == "stacking":
            # Stacking ensemble needs base models - create fresh ones
            base_models = {
                "random_forest": build_random_forest_model(num_classes=self.num_classes),
                "svm": build_svm_model(num_classes=self.num_classes),
                "logistic_regression": build_logistic_regression_model(num_classes=self.num_classes),
                "knn": build_knn_model(num_classes=self.num_classes),
                "decision_tree": build_decision_tree_model(num_classes=self.num_classes),
                "naive_bayes": build_naive_bayes_model(num_classes=self.num_classes),
            }
            self.model = build_stacking_ensemble(base_models, cv=5)
        else:
            raise ValueError(f"Unknown model_type: {self.model_type}")

        if self.is_traditional:
            logger.info(f"Built traditional ML model: {self.model_type} "
                        f"({self.num_classes} classes)")
        else:
            logger.info(f"Built {self.model_type} model: {self.input_shape} -> "
                        f"{self.num_classes} classes (lr={self.learning_rate})")
        return self.model

    def compute_class_weights(self, y_train):
        """Compute class weights for imbalanced datasets."""
        classes = np.unique(y_train)
        weights = compute_class_weight("balanced", classes=classes, y=y_train)
        self.class_weights = dict(zip(classes, weights))
        logger.info(f"Class weights: {self.class_weights}")
        return self.class_weights

    def train(self, X_train, y_train, X_val=None, y_val=None, epochs=200,
              batch_size=32, learning_rate=None, use_class_weights=True):
        if self.model is None:
            self.build()

        if self.is_traditional:
            # Traditional ML: sklearn fit with class weights where supported
            fit_params = {}
            if use_class_weights and self.class_weights is not None:
                sample_weight = np.array([self.class_weights.get(int(y), 1.0)
                                          for y in y_train])
                # Use try/except since some models (KNN, NaiveBayes) don't support sample_weight
                try:
                    self.model.fit(X_train, y_train, sample_weight=sample_weight)
                except TypeError:
                    self.model.fit(X_train, y_train)
            else:
                self.model.fit(X_train, y_train)
            self.history = None
            logger.info(f"Trained {self.model_type} on {X_train.shape[0]} samples")
            return None
        else:
            # Deep learning: Keras fit with epochs/batch_size/callbacks
            if learning_rate is not None and learning_rate != self.learning_rate:
                self.learning_rate = learning_rate
                self.model.compile(
                    optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
                    loss=LabelSmoothingCrossEntropy(label_smoothing=0.1),
                    metrics=["accuracy"],
                )
            # Compute class weights for DL
            class_weight_dict = None
            if use_class_weights:
                class_weight_dict = self.compute_class_weights(y_train)

            cb = [
                keras.callbacks.EarlyStopping(
                    monitor="val_loss", patience=30, restore_best_weights=True, verbose=1
                ),
                keras.callbacks.ReduceLROnPlateau(
                    monitor="val_loss", factor=0.3, patience=10, min_lr=1e-6, verbose=1
                ),
                keras.callbacks.ModelCheckpoint(
                    self.model_path or "temp_model.h5",
                    monitor="val_accuracy", save_best_only=True, verbose=0,
                ),
            ]
            fit_kwargs = {
                "x": X_train,
                "y": y_train,
                "validation_data": (X_val, y_val),
                "epochs": epochs,
                "batch_size": batch_size,
                "callbacks": cb,
                "verbose": 1,
            }
            if class_weight_dict is not None:
                fit_kwargs["class_weight"] = class_weight_dict

            self.history = self.model.fit(**fit_kwargs)
            return self.history

    def evaluate(self, X_test, y_test):
        if self.is_traditional:
            from sklearn.metrics import accuracy_score
            y_pred = self.model.predict(X_test)
            acc = float(accuracy_score(y_test, y_pred))
            return {"accuracy": acc, "loss": 0.0}
        else:
            results = self.model.evaluate(X_test, y_test, verbose=0)
            metrics = dict(zip(self.model.metrics_names, results))
            return metrics

    def predict_proba(self, X):
        """Return class probabilities."""
        if self.is_traditional:
            return self.model.predict_proba(X)
        else:
            return self.model.predict(X, verbose=0)

    def predict(self, X):
        """Return probabilities and predicted class indices."""
        probs = self.predict_proba(X)
        preds = np.argmax(probs, axis=1)
        return probs, preds

    def predict_single(self, features):
        """Predict on a single feature vector.

        features: array-like of length n_features
        Returns: (probabilities array, predicted class index)
        """
        X = np.asarray(features, dtype="float32").reshape(1, -1)
        probs, pred = self.predict(X)
        return probs[0], int(pred[0])

    def save(self, filepath=None):
        path = filepath or self.model_path
        if path is None:
            raise ValueError("No save path specified.")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if self.is_traditional:
            with open(path, "wb") as f:
                pickle.dump(self.model, f)
            logger.info(f"Traditional ML model saved to {path}")
        else:
            self.model.save(path)
            logger.info(f"Model saved to {path}")

    def load(self, filepath):
        self.model_path = filepath
        if self.is_traditional:
            with open(filepath, "rb") as f:
                self.model = pickle.load(f)
            logger.info(f"Traditional ML model loaded from {filepath}")
        else:
            self.model = keras.models.load_model(filepath,
                                                  custom_objects={
                                                      "LabelSmoothingCrossEntropy":
                                                      LabelSmoothingCrossEntropy
                                                  })
            logger.info(f"Model loaded from {filepath}")
        return self.model
