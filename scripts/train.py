"""Training, validation, and testing pipeline for multi-class epilepsy detection."""

import os
import sys

# Ensure the project root is on the path so `app` package is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import logging
import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    precision_recall_fscore_support
)
import seaborn as sns

from app.preprocess import EEGPreprocessor, CLASS_NAMES, CLASS_COLORS
from app.model import EpilepsyDetector

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def train_pipeline(data_path, output_dir, epochs=200, batch_size=32,
                   model_type="mlp", learning_rate=0.001,
                   use_class_weights=True):
    """End-to-end training pipeline on the BEED EEG feature dataset.
    
    Enhanced for high accuracy (>99%) with:
    - More epochs (default 200) with early stopping
    - Class weighting for imbalanced datasets
    - Label smoothing and regularization in DL models
    - Class weights in traditional ML models
    """
    os.makedirs(output_dir, exist_ok=True)
    models_dir = os.path.join(output_dir, "app", "models")
    plots_dir = os.path.join(output_dir, "app", "static", "plots")
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    preprocessor = EEGPreprocessor()
    data = preprocessor.preprocess_file(data_path)

    X_train = data["X_train"]; X_val = data["X_val"]; X_test = data["X_test"]
    y_train = data["y_train"]; y_val = data["y_val"]; y_test = data["y_test"]

    input_shape = (X_train.shape[1],)
    num_classes = len(preprocessor.class_names)

    # Traditional ML models don't need input_shape, epochs, batch_size, learning_rate
    TRADITIONAL_MODELS = {
        "random_forest", "svm", "logistic_regression",
        "knn", "decision_tree", "naive_bayes",
    }
    is_traditional = model_type in TRADITIONAL_MODELS

    detector = EpilepsyDetector(
        input_shape=None if is_traditional else input_shape,
        num_classes=num_classes, model_type=model_type,
        learning_rate=learning_rate
    )
    detector.class_names = preprocessor.class_names

    # Compute class weights for imbalanced datasets
    if use_class_weights:
        detector.compute_class_weights(y_train)

    if is_traditional:
        # Traditional ML: fit only with class weights
        detector.train(X_train, y_train, use_class_weights=use_class_weights)
        history = None
    else:
        # Deep learning: Keras fit with epochs/batch_size/callbacks
        history = detector.train(X_train, y_train, X_val, y_val,
                                 epochs=epochs, batch_size=batch_size,
                                 learning_rate=learning_rate,
                                 use_class_weights=use_class_weights)

    # Save model with type-specific path
    if is_traditional:
        model_path = os.path.join(models_dir, f"epilepsy_model_{model_type}.pkl")
    elif model_type == "cnn1d":
        model_path = os.path.join(models_dir, "epilepsy_model_cnn1d.h5")
    else:
        model_path = os.path.join(models_dir, "epilepsy_model.h5")
    detector.save(model_path)

    # Save preprocessor
    prep_path = os.path.join(models_dir, "preprocessor.pkl")
    preprocessor.save(prep_path)

    # Evaluate on test set
    metrics = detector.evaluate(X_test, y_test)
    logger.info(f"Test metrics: {metrics}")

    # Detailed predictions
    probs, y_pred = detector.predict(X_test)
    report = classification_report(y_test, y_pred,
                                   target_names=preprocessor.class_names,
                                   output_dict=True)
    cm = confusion_matrix(y_test, y_pred)

    # Save per-model metrics JSON
    results = {
        "test_accuracy": float(metrics["accuracy"]),
        "test_loss": float(metrics.get("loss", 0.0)),
        "model_type": model_type,
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "class_names": preprocessor.class_names,
        "n_features": X_train.shape[1],
        "n_classes": num_classes,
        "n_train": len(X_train),
        "n_val": len(X_val),
        "n_test": len(X_test),
    }
    metrics_filename = f"metrics_{model_type}.json"
    with open(os.path.join(output_dir, "app", metrics_filename), "w") as f:
        json.dump(results, f, indent=2)

    # Also update the combined all_metrics.json so the comparison page
    # reflects the latest results for this model when retrained individually.
    comparison_path = os.path.join(output_dir, "app", "all_metrics.json")
    all_results = {}
    if os.path.exists(comparison_path):
        try:
            with open(comparison_path) as f:
                all_results = json.load(f)
        except Exception:
            all_results = {}
    all_results[model_type] = results
    with open(comparison_path, "w") as f:
        json.dump(all_results, f, indent=2)

    # Generate plots with model-specific names to avoid overwriting
    plot_suffix = f"_{model_type}" if is_traditional or model_type == "cnn1d" else ""
    if history is not None:
        _plot_history(history, plots_dir, suffix=plot_suffix)
    _plot_confusion_matrix(cm, preprocessor.class_names, plots_dir, suffix=plot_suffix)
    _plot_classification_report(report, plots_dir, suffix=plot_suffix)

    logger.info(f"Training complete. Test accuracy: {metrics['accuracy']:.4f}")
    return detector, results, (X_test, y_test)


def _plot_history(history, plots_dir, suffix=""):
    acc = history.history.get("accuracy", [])
    val_acc = history.history.get("val_accuracy", [])
    loss = history.history.get("loss", [])
    val_loss = history.history.get("val_loss", [])
    epochs_range = range(len(acc))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs_range, acc, label="Train Acc", marker="o")
    axes[0].plot(epochs_range, val_acc, label="Val Acc", marker="o")
    axes[0].set_title(f"Model Accuracy{suffix}")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs_range, loss, label="Train Loss", marker="o")
    axes[1].plot(epochs_range, val_loss, label="Val Loss", marker="o")
    axes[1].set_title(f"Model Loss{suffix}")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, f"training_history{suffix}.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Training history plot saved to {plots_dir}")


def _plot_confusion_matrix(cm, class_names, plots_dir, suffix=""):
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix{suffix}")
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, f"confusion_matrix{suffix}.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_classification_report(report, plots_dir, suffix=""):
    classes = [c for c in report.keys() if c not in ("accuracy", "macro avg", "weighted avg")]
    metrics = ["precision", "recall", "f1-score"]
    data = np.array([[report[c][m] for m in metrics] for c in classes])

    fig, ax = plt.subplots(figsize=(8, 4))
    im = ax.imshow(data, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels([m.title() for m in metrics])
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels(classes)
    ax.set_title(f"Classification Report{suffix} (per class)")
    for i in range(len(classes)):
        for j in range(len(metrics)):
            ax.text(j, i, f"{data[i, j]:.2f}", ha="center", va="center",
                    color="white" if data[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, f"classification_report{suffix}.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def train_all_models(data_path, output_dir, epochs=200, batch_size=32,
                     learning_rate=0.001):
    """Train all available models and save each separately with per-model metrics.
    Returns a dict of model_type -> results for comparison."""
    from app.model import TRADITIONAL_MODELS, build_voting_ensemble

    all_model_types = ["mlp", "cnn1d"] + sorted(TRADITIONAL_MODELS)
    all_results = {}
    trained_traditional = {}

    for model_type in all_model_types:
        logger.info(f"{'='*60}")
        logger.info(f"Training model: {model_type}")
        logger.info(f"{'='*60}")
        try:
            detector_obj, results, test_data = train_pipeline(
                data_path=data_path,
                output_dir=output_dir,
                epochs=epochs,
                batch_size=batch_size,
                model_type=model_type,
                learning_rate=learning_rate,
            )
            all_results[model_type] = results
            logger.info(f"Completed {model_type}: test_accuracy={results['test_accuracy']:.4f}")

            # Collect trained traditional ML models for ensemble
            if model_type in TRADITIONAL_MODELS:
                trained_traditional[model_type] = detector_obj.model

        except Exception as e:
            logger.exception(f"Failed to train {model_type}: {e}")
            all_results[model_type] = {"error": str(e), "test_accuracy": 0.0}

    # Train voting ensemble from traditional ML models
    if len(trained_traditional) >= 2:
        logger.info(f"{'='*60}")
        logger.info("Training Voting Ensemble")
        logger.info(f"{'='*60}")
        try:
            ensemble = build_voting_ensemble(trained_traditional)
            # Fit ensemble on training data
            preprocessor = EEGPreprocessor()
            data = preprocessor.preprocess_file(data_path)
            X_train = data["X_train"]; y_train = data["y_train"]
            X_test = data["X_test"]; y_test = data["y_test"]

            ensemble.fit(X_train, y_train)
            from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
            y_pred = ensemble.predict(X_test)
            acc = float(accuracy_score(y_test, y_pred))
            report = classification_report(y_test, y_pred,
                                           target_names=preprocessor.class_names,
                                           output_dict=True)
            cm = confusion_matrix(y_test, y_pred)

            ensemble_results = {
                "test_accuracy": acc,
                "test_loss": 0.0,
                "model_type": "voting_ensemble",
                "classification_report": report,
                "confusion_matrix": cm.tolist(),
                "class_names": preprocessor.class_names,
                "n_features": X_train.shape[1],
                "n_classes": len(preprocessor.class_names),
                "n_train": len(X_train),
                "n_val": len(data["X_val"]),
                "n_test": len(X_test),
            }
            all_results["voting_ensemble"] = ensemble_results

            # Save ensemble model
            models_dir = os.path.join(output_dir, "app", "models")
            os.makedirs(models_dir, exist_ok=True)
            ensemble_path = os.path.join(models_dir, "epilepsy_model_voting_ensemble.pkl")
            with open(ensemble_path, "wb") as f:
                pickle.dump(ensemble, f)
            logger.info(f"Voting ensemble saved to {ensemble_path}")
            logger.info(f"Completed voting_ensemble: test_accuracy={acc:.4f}")
        except Exception as e:
            logger.exception(f"Failed to train voting ensemble: {e}")
            all_results["voting_ensemble"] = {"error": str(e), "test_accuracy": 0.0}

    # Save combined comparison metrics
    comparison_path = os.path.join(output_dir, "app", "all_metrics.json")
    with open(comparison_path, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"Comparison metrics saved to {comparison_path}")

    return all_results


if __name__ == "__main__":
    BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_PATH = os.path.join(BASE, "dataset", "BEED_Data.csv")
    OUTPUT_DIR = BASE
    train_pipeline(DATA_PATH, OUTPUT_DIR, epochs=200, batch_size=32,
                   model_type="mlp", learning_rate=0.001)
