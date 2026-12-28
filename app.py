"""Flask Web Application for EEG Epilepsy Detection (Multi-Class)."""

import os
import io
import json
import base64
import logging
import pickle
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from flask import Flask, render_template, request, jsonify, send_from_directory, redirect, url_for, flash
from werkzeug.utils import secure_filename

from app.preprocess import EEGPreprocessor, CLASS_NAMES, CLASS_COLORS
from app.model import EpilepsyDetector, TRADITIONAL_MODELS
from app.xai import explain_prediction

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.join(BASE_DIR, "app")
UPLOAD_FOLDER = os.path.join(APP_DIR, "static", "uploads")
PLOTS_FOLDER = os.path.join(APP_DIR, "static", "plots")
MODELS_FOLDER = os.path.join(APP_DIR, "models")
ALLOWED_EXTENSIONS = {"csv"}

# ── Offline XAI / Ollama chat server integration ──────────────────────────
XAI_DIR = os.path.join(BASE_DIR, "xai", "Shared")
CHAT_SERVER_SCRIPT = os.path.join(XAI_DIR, "chat_server.py")
CHAT_SERVER_PORT = 3333
CHAT_SERVER_BASE = f"http://127.0.0.1:{CHAT_SERVER_PORT}"
OLLAMA_HOST = "http://127.0.0.1:11434"
XAI_CHAT_PROCESS = None
XAI_CHAT_AVAILABLE = False
LAST_PREDICTION_RESULT = None

# ── Domain-specific system prompt (EEG seizure / epilepsy detection) ───────
DOMAIN_SYSTEM_PROMPT = (
    "You are a domain-specific offline AI assistant for an EEG seizure/epilepsy "
    "detection system. You ONLY discuss EEG-based seizure classification results, "
    "the model's output probabilities, confidence scores, feature values (X1-X16), "
    "and what POSITIVE (seizure/epilepsy detected) or NEGATIVE (healthy/normal) "
    "means in this context. "
    "You must NOT provide medical diagnosis, treatment advice, prescriptions, or "
    "general health information outside this EEG seizure detection context. "
    "If asked about unrelated topics, politely refuse and remind the user to stay "
    "on topic: this assistant only explains the current EEG seizure prediction output. "
    "Always ground answers in the provided probabilities and class labels. "
    "Do not claim certainty beyond the model's probabilities. "
    "Advise confirming results with a qualified neurologist. "
    "Keep answers short, objective, and clinical."
)

SEIZURE_WORDS = frozenset([
    "seizure", "epilepsy", "positive", "negative", "healthy",
    "focal", "generalized", "class", "probability", "probabilities",
    "confidence", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8",
    "x9", "x10", "x11", "x12", "x13", "x14", "x15", "x16", "feature",
    "eeg", "brain", "detect", "prediction", "result", "neurologist",
])

app = Flask(__name__, template_folder=os.path.join(APP_DIR, "templates"),
            static_folder=os.path.join(APP_DIR, "static"))
app.secret_key = "epilepsy-detection-secret-key"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PLOTS_FOLDER, exist_ok=True)
os.makedirs(MODELS_FOLDER, exist_ok=True)
detector = None
preprocessor = None


# ── Port helpers ──────────────────────────────────────────────────────────
def port_in_use(host="127.0.0.1", port=CHAT_SERVER_PORT, timeout=1.0):
    """Return True if something is already listening on host:port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        return s.connect_ex((host, port)) == 0


def find_free_port(preferred=5000, max_tries=20):
    """Return the first free port starting at ``preferred``."""
    port = preferred
    for _ in range(max_tries):
        if not port_in_use(port=port):
            return port
        port += 1
    raise RuntimeError(f"No free port found starting at {preferred}")


# ── Offline fallback responder (works without Ollama) ─────────────────────
def _domain_fallback_response(message: str, result: dict | None = None) -> str:
    """Return a domain-specific response without needing Ollama."""
    import re as _re
    # Tokenize into words for exact word matching (avoids "hi" matching "this")
    words = set(_re.findall(r"\w+", message.lower()))

    if result is None:
        # General domain chat with no prediction context
        if words & {"hello", "hi", "hey", "good", "morning", "afternoon"}:
            return ("Hello. I am the offline EEG seizure detection assistant. "
                    "I can only discuss seizure prediction results and related EEG "
                    "classification output. Please run a detection first, then ask me "
                    "about the result.")
        if words & SEIZURE_WORDS:
            return ("Please run an EEG seizure detection first so I have a result to "
                    "discuss. Once you have a prediction, I can explain the class, "
                    "confidence, and probabilities within this seizure-detection context only.")
        if words & {"help"} or words & {"who", "are", "you"} == {"who", "are", "you"}:
            return ("I am a domain-specific assistant for EEG seizure/epilepsy detection. "
                    "Ask me about a prediction result's class, confidence, probabilities, "
                    "or what POSITIVE/NEGATIVE means. I do not give medical advice.")
        return ("I can only discuss EEG seizure/epilepsy detection results. "
                "Please run a detection first, then ask about the result. "
                "Stay on topic: seizure classification context only.")

    # Context-locked: answer only about this prediction
    pred_name = result.get("prediction_name", "Unknown")
    pred_class = result.get("prediction_class", "?")
    confidence = result.get("confidence", 0)
    verdict = "POSITIVE (seizure/epilepsy detected)" if int(result.get("prediction_class", -1)) in {1, 2, 3} else "NEGATIVE (healthy/normal)"
    epilepsy_test = bool(result.get("epilepsy_test"))
    probs = result.get("class_probabilities") or {}
    detailed = result.get("detailed_probs") or {}

    # Greeting / intro
    if words & {"hello", "hi", "hey"}:
        return (f"I am reviewing your EEG seizure prediction: {pred_name} "
                f"(class {pred_class}) with {confidence}% confidence — verdict: {verdict}. "
                "Ask me about the class, confidence, or probabilities. "
                "This is not medical advice; confirm with a neurologist.")

    # What does result mean / positive negative (check before generic help)
    if words & {"mean", "positive", "negative", "verdict", "result", "diagnos", "diagnosis"}:
        return (f"Your EEG seizure prediction is {pred_name} (class {pred_class}) "
                f"with {confidence}% confidence. Verdict: {verdict}. "
                "POSITIVE means seizure/epilepsy activity was detected; "
                "NEGATIVE means healthy/normal. This is an automated output, "
                "not a medical diagnosis. Confirm with a neurologist.")

    # Confidence
    if "confidence" in words:
        return (f"The model's confidence for this prediction is {confidence}%. "
                "Higher confidence means the model is more sure about the class, "
                "but this is still an automated EEG output, not medical advice.")

    # Probabilities
    if words & {"probab", "class", "distribution", "breakdown"}:
        parts = []
        if epilepsy_test:
            parts.append(f"Healthy: {probs.get('Healthy', 0)}%, Epilepsy: {probs.get('Epilepsy', 0)}%")
        else:
            for name, p in (detailed or {}).items():
                parts.append(f"{name}: {p}%")
        return ("Class probabilities for this prediction: " + ", ".join(parts) +
                ". These are the model's output scores; confirm with a neurologist.")

    # Features
    if words & {"feature", "eeg"} or any(w in words for w in ("x1", "x2", "x3", "x4", "x5",
                                                                 "x6", "x7", "x8", "x9",
                                                                 "x10", "x11", "x12", "x13",
                                                                 "x14", "x15", "x16")):
        fv = result.get("feature_values") or []
        fn = result.get("feature_names") or []
        if fv:
            pairs = [f"{n}={v}" for n, v in zip(fn, fv)]
            return ("Input EEG features used: " + ", ".join(pairs) +
                    ". These 16 features (X1-X16) were fed to the seizure classifier.")
        return ("The prediction used 16 EEG features (X1-X16). Feature values are not "
                "stored for this result; re-run detection to see them.")

    # Generic help / who are you (only after specific checks)
    if words & {"help"} or words & {"who", "are", "you"} == {"who", "are", "you"}:
        return ("I am a domain-specific assistant for EEG seizure/epilepsy detection. "
                "Ask me about a prediction result's class, confidence, probabilities, "
                "or what POSITIVE/NEGATIVE means. I do not give medical advice.")

    # Neurologist / medical advice
    if words & {"doctor", "neurologist", "advice", "treat", "medicine", "drug"}:
        return ("I cannot give medical advice, diagnosis, or treatment recommendations. "
                "Please confirm this EEG seizure detection result with a qualified neurologist.")

    # Off-topic refusal
    return ("I can only discuss this EEG seizure prediction result — its class, "
            "confidence, probabilities, and what POSITIVE/NEGATIVE means here. "
            "Please stay on topic: seizure classification context only. "
            "For anything else, consult a qualified medical professional.")


def _chat_with_ollama_or_fallback(system_prompt, user_message, model, temperature):
    """Try Ollama via chat server; fall back to domain responder if unreachable."""
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        "stream": False,
        "options": {"temperature": float(temperature)},
    }
    status, raw, _ = _forward_to_chat_server("/ollama/api/chat", method="POST", body=body)
    if status == 200:
        try:
            payload = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            payload = {"response": raw.decode("utf-8", errors="replace")}
        message_text = payload.get("message") or {}
        content = message_text.get("content") or payload.get("response") or ""
        if content:
            return content, model, True
    # Fallback to domain responder
    logger.warning("Ollama unreachable (status %s); using domain fallback responder", status)
    fallback = _domain_fallback_response(user_message)
    return fallback, model, False


# ── Offline Ollama chat server management ─────────────────────────────────
def ensure_xai_chat_server(blocking=False):
    """Start the offline XAI/Ollama chat server (chat_server.py) if it is not
    already running. When ``blocking`` is False (default) it returns
    immediately and a background thread polls for availability so Flask
    startup is never delayed."""
    global XAI_CHAT_PROCESS, XAI_CHAT_AVAILABLE

    if port_in_use(port=CHAT_SERVER_PORT):
        XAI_CHAT_AVAILABLE = True
        return True

    if not os.path.exists(CHAT_SERVER_SCRIPT):
        logger.warning("XAI chat server script not found: %s", CHAT_SERVER_SCRIPT)
        XAI_CHAT_AVAILABLE = False
        return False

    def _start_and_poll():
        global XAI_CHAT_PROCESS, XAI_CHAT_AVAILABLE
        try:
            logger.info("Starting offline XAI chat server on port %d ...", CHAT_SERVER_PORT)
            creationflags = 0
            if sys.platform == "win32":
                creationflags = subprocess.CREATE_NEW_PROCESS_GROUP
            XAI_CHAT_PROCESS = subprocess.Popen(
                [sys.executable, CHAT_SERVER_SCRIPT, "--no-browser"],
                cwd=XAI_DIR,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=creationflags,
            )
        except Exception as e:
            logger.error("Failed to launch XAI chat server: %s", e)
            XAI_CHAT_AVAILABLE = False
            return

        for _ in range(30):
            time.sleep(0.5)
            if port_in_use(port=CHAT_SERVER_PORT):
                XAI_CHAT_AVAILABLE = True
                logger.info("XAI chat server reachable on port %d", CHAT_SERVER_PORT)
                return
        logger.warning("XAI chat server did not become reachable on port %d", CHAT_SERVER_PORT)
        XAI_CHAT_AVAILABLE = False

    if blocking:
        _start_and_poll()
        return XAI_CHAT_AVAILABLE

    thread = threading.Thread(target=_start_and_poll, daemon=True)
    thread.start()
    return False


def _forward_to_chat_server(path, method="POST", body=None, timeout=600):
    """Proxy a request to the running XAI chat server and return (status, data, headers)."""
    # Best-effort: start the chat server if it isn't already, but never block.
    ensure_xai_chat_server(blocking=False)
    url = CHAT_SERVER_BASE + path
    data = None
    headers = {"Content-Type": "application/json"}
    if body is not None:
        data = json.dumps(body).encode("utf-8") if isinstance(body, (dict, list)) else body
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            resp_headers = {k: v for k, v in resp.getheaders()
                            if k.lower() not in ("transfer-encoding", "connection", "content-length")}
            return resp.status, raw, resp_headers
    except urllib.error.HTTPError as e:
        try:
            raw = e.read()
        except Exception:
            raw = b""
        return e.code, raw, {}
    except (urllib.error.URLError, OSError, TimeoutError) as e:
        logger.error("Failed to reach XAI chat server: %s", e)
        XAI_CHAT_AVAILABLE = False
        return 502, json.dumps({"error": f"Cannot reach XAI chat server: {e}"}).encode(), {}


# Training status tracker for live frontend updates
training_status = {
    "running": False,
    "mode": None,  # "single" or "all"
    "current_model": None,
    "current_model_index": 0,
    "total_models": 0,
    "progress": 0,  # 0-100
    "message": "",
    "logs": [],
    "results": None,
    "error": None,
    "start_time": None,
    "completed_models": [],
}
training_lock = threading.Lock()


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def get_detector(model_type=None):
    global detector, preprocessor
    from app.model import TRADITIONAL_MODELS, build_voting_ensemble
    prep_path = os.path.join(MODELS_FOLDER, "preprocessor.pkl")
    if not os.path.exists(prep_path):
        return None, None

    # Reload preprocessor always (it's shared across models)
    preprocessor = EEGPreprocessor.load(prep_path)

    # Build ordered list of candidate model types to try (preference order)
    candidates = []
    if model_type is not None:
        candidates.append(model_type)
    else:
        # Auto-detect: prefer DL .h5, then traditional ML .pkl, then ensemble
        dl_model_path = os.path.join(MODELS_FOLDER, "epilepsy_model.h5")
        if os.path.exists(dl_model_path):
            candidates.append("mlp")
        for mt in sorted(TRADITIONAL_MODELS):
            pkl_path = os.path.join(MODELS_FOLDER, f"epilepsy_model_{mt}.pkl")
            if os.path.exists(pkl_path):
                candidates.append(mt)
        ensemble_path = os.path.join(MODELS_FOLDER, "epilepsy_model_voting_ensemble.pkl")
        if os.path.exists(ensemble_path):
            candidates.append("voting_ensemble")

    if not candidates:
        return None, None

    # Try each candidate in preference order; skip ones that fail to load
    last_error = None
    for mt in candidates:
        try:
            loaded = _load_detector_by_type(mt, preprocessor)
            if loaded is not None:
                return loaded
        except Exception as e:
            last_error = e
            logger.warning("Skipping model '%s' (failed to load): %s", mt, e)
            continue

    if last_error:
        logger.error("All candidate models failed to load; last error: %s", last_error)
    return None, None


def _load_detector_by_type(model_type, preprocessor):
    """Load a single model by type. Returns (detector, preprocessor) or None."""
    from app.model import TRADITIONAL_MODELS, build_voting_ensemble

    if model_type == "voting_ensemble":
        model_path = os.path.join(MODELS_FOLDER, "epilepsy_model_voting_ensemble.pkl")
        if not os.path.exists(model_path):
            return None
        with open(model_path, "rb") as f:
            ensemble_model = pickle.load(f)
        detector = EpilepsyDetector.__new__(EpilepsyDetector)
        detector.model_path = model_path
        detector.input_shape = None
        detector.num_classes = len(preprocessor.class_names)
        detector.model_type = "voting_ensemble"
        detector.learning_rate = 0.001
        detector.model = ensemble_model
        detector.history = None
        detector.class_names = preprocessor.class_names
        detector.class_weights = None
        detector.is_traditional = False
        detector.predict_proba = lambda X: ensemble_model.predict_proba(X)
        detector.predict = lambda X: (ensemble_model.predict_proba(X), ensemble_model.predict(X))
        detector.evaluate = lambda X_test, y_test: {"accuracy": float(
            __import__('sklearn.metrics', fromlist=['accuracy_score']).accuracy_score(y_test, ensemble_model.predict(X_test))),
            "loss": 0.0}
        logger.info(f"Voting ensemble loaded from {model_path}")
        return detector, preprocessor

    if model_type in TRADITIONAL_MODELS:
        model_path = os.path.join(MODELS_FOLDER, f"epilepsy_model_{model_type}.pkl")
    elif model_type == "cnn1d":
        model_path = os.path.join(MODELS_FOLDER, "epilepsy_model_cnn1d.h5")
    else:
        model_path = os.path.join(MODELS_FOLDER, "epilepsy_model.h5")

    if not os.path.exists(model_path):
        return None

    detector = EpilepsyDetector(model_path=model_path, model_type=model_type)
    detector.class_names = preprocessor.class_names
    return detector, preprocessor


def plot_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    buf.seek(0)
    img_b64 = base64.b64encode(buf.read()).decode("utf-8")
    buf.close()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.close(fig)
    return img_b64


def generate_feature_plots(features, class_idx, class_names, class_colors):
    """Generate visualization plots for a single EEG feature vector."""
    import matplotlib.pyplot as plt

    features = np.asarray(features).flatten()
    n_features = len(features)
    x_labels = [f"X{i+1}" for i in range(n_features)]

    figs = {}

    # Feature bar chart colored by prediction class
    fig, ax = plt.subplots(figsize=(10, 4))
    colors = [class_colors.get(class_idx, "#6c757d")] * n_features
    bars = ax.bar(range(n_features), features, color=colors, alpha=0.8)
    ax.set_xticks(range(n_features))
    ax.set_xticklabels(x_labels, rotation=45)
    ax.set_title(f"EEG Feature Values (Predicted: {class_names[class_idx]})")
    ax.set_ylabel("Feature Value")
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    figs["features"] = plot_to_base64(fig)

    # Class probability radar-style bar (we only have one prediction, show class distribution)
    fig, ax = plt.subplots(figsize=(6, 4))
    class_indices = list(range(len(class_names)))
    class_labels = [class_names[c] for c in class_indices]
    # Use uniform height since we don't have per-class probs here (will be overridden in predict route)
    heights = [100 if i == class_idx else 5 for i in class_indices]
    bar_colors = [class_colors.get(c, "#6c757d") for c in class_indices]
    ax.bar(class_labels, heights, color=bar_colors, alpha=0.8)
    ax.set_title(f"Predicted Class: {class_names[class_idx]}")
    ax.set_ylabel("Confidence (arbitrary)")
    ax.set_ylim(0, 110)
    ax.grid(True, alpha=0.3, axis="y")
    for i, h in enumerate(heights):
        ax.text(i, h + 2, f"{h}%", ha="center", fontweight="bold")
    fig.tight_layout()
    figs["class_prediction"] = plot_to_base64(fig)

    return figs


def generate_comparison_plots(results):
    """Generate comparison visualisations across multiple model predictions."""
    import matplotlib.pyplot as plt

    valid = [r for r in results if not r.get("error")]
    if not valid:
        return {}

    figs = {}
    model_labels = [r["model_label"] for r in valid]
    confidences = [float(r["confidence"]) for r in valid]
    pred_classes = [int(r["prediction_class"]) for r in valid]
    pred_names = [r["prediction_name"] for r in valid]
    colors = [r.get("prediction_color", "#6c757d") for r in valid]

    # 1. Confidence bar chart across models
    fig, ax = plt.subplots(figsize=(10, 4.5))
    bars = ax.bar(model_labels, confidences, color=colors, alpha=0.85, edgecolor="black", linewidth=0.5)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Confidence (%)")
    ax.set_title("Model Confidence Comparison")
    ax.tick_params(axis="x", rotation=30, labelsize=9)
    ax.grid(True, alpha=0.3, axis="y")
    for bar, conf in zip(bars, confidences):
        ax.text(bar.get_x() + bar.get_width() / 2, conf + 2, f"{conf:.1f}%",
                ha="center", va="bottom", fontsize=9, fontweight="bold")
    fig.tight_layout()
    figs["confidence_comparison"] = plot_to_base64(fig)

    # 2. Class probability grouped bar chart (4 classes x models)
    class_names = list(valid[0].get("class_probabilities", {}).keys())
    n_classes = len(class_names)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(n_classes)
    width = 0.8 / len(valid)
    for i, r in enumerate(valid):
        probs = [float(r["class_probabilities"].get(c, 0)) for c in class_names]
        ax.bar(x + i * width, probs, width, label=r["model_label"],
               color=r.get("prediction_color", "#6c757d"), alpha=0.85)
    ax.set_ylabel("Probability (%)")
    ax.set_title("Class Probability Distribution by Model")
    ax.set_xticks(x + width * (len(valid) - 1) / 2)
    ax.set_xticklabels(class_names, fontsize=9)
    ax.set_ylim(0, 100)
    ax.legend(fontsize=8, loc="upper right", bbox_to_anchor=(1.15, 1))
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    figs["class_prob_comparison"] = plot_to_base64(fig)

    # 3. Prediction agreement / voting donut
    from collections import Counter
    class_votes = Counter(pred_names)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    labels = list(class_votes.keys())
    sizes = list(class_votes.values())
    vote_colors = [CLASS_COLORS.get(int(list(pred_classes)[list(pred_names).index(l)]), "#6c757d") for l in labels]
    wedges, texts, autotexts = ax.pie(sizes, labels=labels, autopct="%1.0f%%",
                                      colors=vote_colors, startangle=90,
                                      textprops={"fontsize": 9})
    ax.set_title("Prediction Agreement (Voting)")
    fig.tight_layout()
    figs["agreement_donut"] = plot_to_base64(fig)

    return figs


@app.route("/")
def index():
    det, prep = get_detector()
    model_loaded = det is not None
    return render_template("index.html", model_loaded=model_loaded)


@app.route("/train", methods=["GET", "POST"])
def train():
    det, prep = get_detector()
    if request.method == "POST":
        epochs = int(request.form.get("epochs", 200))
        batch_size = int(request.form.get("batch_size", 32))
        model_type = request.form.get("model_type", "mlp")
        learning_rate = float(request.form.get("learning_rate", 0.001))

        data_path = os.path.join(BASE_DIR, "dataset", "BEED_Data.csv")
        data_path = os.path.abspath(data_path)

        # Start training in background thread
        with training_lock:
            if training_status["running"]:
                flash("Training already in progress. Please wait.", "warning")
                return redirect(url_for("train_live"))

            training_status.update({
                "running": True,
                "mode": "single",
                "current_model": model_type,
                "current_model_index": 0,
                "total_models": 1,
                "progress": 0,
                "message": f"Starting training: {model_type}...",
                "logs": [f"[{time.strftime('%H:%M:%S')}] Initializing training for {model_type}"],
                "results": None,
                "error": None,
                "start_time": time.time(),
                "completed_models": [],
            })

        thread = threading.Thread(
            target=_run_single_training,
            args=(data_path, BASE_DIR, epochs, batch_size, model_type, learning_rate),
            daemon=True,
        )
        thread.start()

        return redirect(url_for("train_live"))

    return render_template("train.html", model_loaded=det is not None)


def _run_single_training(data_path, output_dir, epochs, batch_size, model_type, learning_rate):
    """Run single model training in background and update training_status."""
    global detector, preprocessor
    try:
        from scripts.train import train_pipeline

        with training_lock:
            training_status["message"] = f"Training {model_type}..."
            training_status["logs"].append(f"[{time.strftime('%H:%M:%S')}] Training {model_type} (epochs={epochs}, batch={batch_size}, lr={learning_rate})")
            training_status["progress"] = 10

        detector_obj, results, test_data = train_pipeline(
            data_path=data_path,
            output_dir=output_dir,
            epochs=epochs,
            batch_size=batch_size,
            model_type=model_type,
            learning_rate=learning_rate,
            use_class_weights=True,
        )

        with training_lock:
            detector = detector_obj
            preprocessor = EEGPreprocessor.load(os.path.join(MODELS_FOLDER, "preprocessor.pkl"))
            training_status["running"] = False
            training_status["progress"] = 100
            training_status["message"] = f"Training complete! Test Accuracy: {results['test_accuracy']:.2%}"
            training_status["logs"].append(f"[{time.strftime('%H:%M:%S')}] {model_type} complete - Accuracy: {results['test_accuracy']:.2%}")
            training_status["results"] = results
            training_status["completed_models"].append(model_type)

    except Exception as e:
        logger.exception("Single training failed")
        with training_lock:
            training_status["running"] = False
            training_status["error"] = str(e)
            training_status["message"] = f"Training failed: {str(e)}"
            training_status["logs"].append(f"[{time.strftime('%H:%M:%S')}] ERROR: {str(e)}")


@app.route("/train-all", methods=["POST"])
def train_all():
    """Start training all 8 models in background."""
    epochs = int(request.form.get("epochs", 200))
    batch_size = int(request.form.get("batch_size", 32))
    learning_rate = float(request.form.get("learning_rate", 0.001))

    data_path = os.path.join(BASE_DIR, "dataset", "BEED_Data.csv")
    data_path = os.path.abspath(data_path)

    all_model_types = ["mlp", "cnn1d"] + sorted(TRADITIONAL_MODELS)

    with training_lock:
        if training_status["running"]:
            flash("Training already in progress. Please wait.", "warning")
            return redirect(url_for("train_live"))

        training_status.update({
            "running": True,
            "mode": "all",
            "current_model": None,
            "current_model_index": 0,
            "total_models": len(all_model_types),
            "progress": 0,
            "message": f"Starting training all {len(all_model_types)} models...",
            "logs": [f"[{time.strftime('%H:%M:%S')}] Queued {len(all_model_types)} models for training"],
            "results": None,
            "error": None,
            "start_time": time.time(),
            "completed_models": [],
        })

    thread = threading.Thread(
        target=_run_all_training,
        args=(data_path, BASE_DIR, epochs, batch_size, learning_rate, all_model_types),
        daemon=True,
    )
    thread.start()

    return redirect(url_for("train_live"))


def _run_all_training(data_path, output_dir, epochs, batch_size, learning_rate, all_model_types):
    """Train all models sequentially in background."""
    global detector, preprocessor
    from scripts.train import train_pipeline

    all_results = {}
    total = len(all_model_types)

    for idx, model_type in enumerate(all_model_types):
        try:
            with training_lock:
                training_status["current_model"] = model_type
                training_status["current_model_index"] = idx
                training_status["progress"] = int((idx / total) * 100)
                training_status["message"] = f"Training {model_type} ({idx + 1}/{total})..."
                training_status["logs"].append(f"[{time.strftime('%H:%M:%S')}] Training {model_type} ({idx + 1}/{total})")

            detector_obj, results, test_data = train_pipeline(
                data_path=data_path,
                output_dir=output_dir,
                epochs=epochs,
                batch_size=batch_size,
                model_type=model_type,
                learning_rate=learning_rate,
                use_class_weights=True,
            )

            all_results[model_type] = results

            with training_lock:
                training_status["logs"].append(
                    f"[{time.strftime('%H:%M:%S')}] {model_type} complete - Accuracy: {results['test_accuracy']:.2%}"
                )
                training_status["completed_models"].append(model_type)
                detector = detector_obj
                preprocessor = EEGPreprocessor.load(os.path.join(MODELS_FOLDER, "preprocessor.pkl"))

        except Exception as e:
            logger.exception(f"Failed to train {model_type}")
            all_results[model_type] = {"error": str(e), "test_accuracy": 0.0}
            with training_lock:
                training_status["logs"].append(
                    f"[{time.strftime('%H:%M:%S')}] {model_type} FAILED: {str(e)}"
                )

    # Train voting ensemble from traditional ML models
    from scripts.train import train_pipeline as _tp
    from app.model import TRADITIONAL_MODELS, build_voting_ensemble
    trained_traditional = {}
    for mt in TRADITIONAL_MODELS:
        if mt in all_results and "error" not in all_results[mt]:
            # Reload the trained model
            if mt in TRADITIONAL_MODELS:
                model_path = os.path.join(MODELS_FOLDER, f"epilepsy_model_{mt}.pkl")
                if os.path.exists(model_path):
                    import pickle
                    with open(model_path, "rb") as f:
                        trained_traditional[mt] = pickle.load(f)

    if len(trained_traditional) >= 2:
        with training_lock:
            training_status["message"] = "Training Voting Ensemble..."
            training_status["logs"].append(f"[{time.strftime('%H:%M:%S')}] Training Voting Ensemble")
        
        try:
            ensemble = build_voting_ensemble(trained_traditional)
            preprocessor_ens = EEGPreprocessor()
            data_ens = preprocessor_ens.preprocess_file(data_path)
            X_train_ens = data_ens["X_train"]; y_train_ens = data_ens["y_train"]
            X_test_ens = data_ens["X_test"]; y_test_ens = data_ens["y_test"]
            
            ensemble.fit(X_train_ens, y_train_ens)
            from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
            y_pred_ens = ensemble.predict(X_test_ens)
            acc_ens = float(accuracy_score(y_test_ens, y_pred_ens))
            report_ens = classification_report(y_test_ens, y_pred_ens,
                                               target_names=preprocessor_ens.class_names,
                                               output_dict=True)
            cm_ens = confusion_matrix(y_test_ens, y_pred_ens)
            
            ensemble_results = {
                "test_accuracy": acc_ens,
                "test_loss": 0.0,
                "model_type": "voting_ensemble",
                "classification_report": report_ens,
                "confusion_matrix": cm_ens.tolist(),
                "class_names": preprocessor_ens.class_names,
                "n_features": X_train_ens.shape[1],
                "n_classes": len(preprocessor_ens.class_names),
                "n_train": len(X_train_ens),
                "n_val": len(data_ens["X_val"]),
                "n_test": len(X_test_ens),
            }
            all_results["voting_ensemble"] = ensemble_results
            
            # Save ensemble model
            ensemble_path = os.path.join(MODELS_FOLDER, "epilepsy_model_voting_ensemble.pkl")
            with open(ensemble_path, "wb") as f:
                pickle.dump(ensemble, f)
            logger.info(f"Voting ensemble saved to {ensemble_path}")
            logger.info(f"Completed voting_ensemble: test_accuracy={acc_ens:.4f}")
            
            with training_lock:
                training_status["logs"].append(
                    f"[{time.strftime('%H:%M:%S')}] Voting Ensemble complete - Accuracy: {acc_ens:.2%}"
                )
                training_status["completed_models"].append("voting_ensemble")
        except Exception as e:
            logger.exception("Failed to train voting ensemble")
            all_results["voting_ensemble"] = {"error": str(e), "test_accuracy": 0.0}
            with training_lock:
                training_status["logs"].append(
                    f"[{time.strftime('%H:%M:%S')}] Voting Ensemble FAILED: {str(e)}"
                )

    # Save combined comparison metrics
    comparison_path = os.path.join(output_dir, "app", "all_metrics.json")
    with open(comparison_path, "w") as f:
        json.dump(all_results, f, indent=2)

    with training_lock:
        training_status["running"] = False
        training_status["progress"] = 100
        successes = [mt for mt, r in all_results.items() if "error" not in r]
        failures = [mt for mt, r in all_results.items() if "error" in r]
        msg = f"All models trained! Success: {len(successes)}/{total}"
        if failures:
            msg += f". Failed: {', '.join(failures)}"
        training_status["message"] = msg
        training_status["logs"].append(f"[{time.strftime('%H:%M:%S')}] {msg}")
        training_status["results"] = all_results


@app.route("/train-status")
def train_status():
    """Return current training status as JSON for frontend polling."""
    with training_lock:
        status = dict(training_status)
        # Convert datetime to string if needed
        if status["start_time"] is not None:
            status["elapsed"] = round(time.time() - status["start_time"], 1)
        else:
            status["elapsed"] = 0
    return jsonify(status)


@app.route("/train-live")
def train_live():
    """Live training progress page."""
    with training_lock:
        mode = training_status["mode"]
    return render_template("train_live.html", training_mode=mode)


@app.route("/compare")
def compare():
    """Model comparison page showing metrics for all trained models."""
    from app.model import TRADITIONAL_MODELS

    all_model_types = ["mlp", "cnn1d"] + sorted(TRADITIONAL_MODELS)
    model_labels = {
        "mlp": "MLP (Neural Network)",
        "cnn1d": "1D CNN",
        "random_forest": "Random Forest",
        "svm": "Support Vector Machine",
        "logistic_regression": "Logistic Regression",
        "knn": "K-Nearest Neighbors",
        "decision_tree": "Decision Tree",
        "naive_bayes": "Naive Bayes",
        "stacking": "Stacking Ensemble",
    }
    model_descriptions = {
        "mlp": "Multi-layer perceptron with ReLU, batch norm, and dropout",
        "cnn1d": "1D Convolutional Neural Network treating features as a sequence",
        "random_forest": "Ensemble of decision trees with bagging",
        "svm": "Support Vector Machine with RBF kernel",
        "logistic_regression": "Multinomial Logistic Regression with L-BFGS solver",
        "knn": "K-Nearest Neighbors with distance weighting",
        "decision_tree": "Single Decision Tree classifier",
        "naive_bayes": "Gaussian Naive Bayes probabilistic classifier",
        "stacking": "Stacked ensemble combining multiple base models",
    }

    # Try to load combined comparison metrics first
    comparison_path = os.path.join(APP_DIR, "all_metrics.json")
    all_results = None
    if os.path.exists(comparison_path):
        with open(comparison_path) as f:
            all_results = json.load(f)

    # Build per-model summary from individual metrics files
    model_summaries = []
    for mt in all_model_types:
        metrics_path = os.path.join(APP_DIR, f"metrics_{mt}.json")
        model_path = None
        if mt in TRADITIONAL_MODELS:
            model_path = os.path.join(MODELS_FOLDER, f"epilepsy_model_{mt}.pkl")
        elif mt == "cnn1d":
            model_path = os.path.join(MODELS_FOLDER, "epilepsy_model_cnn1d.h5")
        else:
            model_path = os.path.join(MODELS_FOLDER, "epilepsy_model.h5")

        is_trained = os.path.exists(model_path)
        summary = {
            "model_type": mt,
            "label": model_labels[mt],
            "is_trained": is_trained,
            "test_accuracy": None,
            "test_loss": None,
            "classification_report": None,
            "n_features": None,
            "n_classes": None,
            "n_train": None,
            "n_test": None,
        }

        # Use combined results if available, otherwise individual metrics file
        if all_results and mt in all_results and "error" not in all_results[mt]:
            r = all_results[mt]
            summary.update({
                "test_accuracy": r.get("test_accuracy"),
                "test_loss": r.get("test_loss"),
                "classification_report": r.get("classification_report"),
                "n_features": r.get("n_features"),
                "n_classes": r.get("n_classes"),
                "n_train": r.get("n_train"),
                "n_test": r.get("n_test"),
            })
        elif is_trained and os.path.exists(metrics_path):
            with open(metrics_path) as f:
                r = json.load(f)
            summary.update({
                "test_accuracy": r.get("test_accuracy"),
                "test_loss": r.get("test_loss"),
                "classification_report": r.get("classification_report"),
                "n_features": r.get("n_features"),
                "n_classes": r.get("n_classes"),
                "n_train": r.get("n_train"),
                "n_test": r.get("n_test"),
            })

        model_summaries.append(summary)

    # Sort by test_accuracy descending (trained models first)
    model_summaries.sort(key=lambda x: (x["is_trained"], x["test_accuracy"] or 0), reverse=True)

    # Best accuracy among trained models
    best_accuracy = None
    for s in model_summaries:
        if s["is_trained"] and s["test_accuracy"] is not None:
            best_accuracy = s["test_accuracy"]
            break

    # Pre-format values for template (avoid None * int errors in Jinja2)
    for s in model_summaries:
        if s["test_accuracy"] is not None:
            s["acc_display"] = f"{s['test_accuracy'] * 100:.2f}%"
            s["acc_is_best"] = (s["test_accuracy"] == best_accuracy)
        else:
            s["acc_display"] = "-"
            s["acc_is_best"] = False
        if s["test_loss"] is not None:
            s["loss_display"] = f"{s['test_loss']:.4f}"
        else:
            s["loss_display"] = "-"

    return render_template("compare.html",
                           model_summaries=model_summaries,
                           all_results=all_results,
                           best_accuracy=best_accuracy,
                           chart_models=[s["label"] for s in model_summaries if s["is_trained"]],
                           chart_accuracies=[round(s["test_accuracy"] * 100, 2) for s in model_summaries if s["is_trained"]],
                           model_descriptions=model_descriptions)


@app.route("/predict", methods=["GET", "POST"])
def predict():
    global LAST_PREDICTION_RESULT

    # Load preprocessor once (shared across all models)
    _, prep = get_detector()
    if prep is None:
        flash("No trained model found. Please train a model first.", "warning")
        return redirect(url_for("train"))

    # Build list of available trained models
    from app.model import TRADITIONAL_MODELS
    available_models = []
    model_labels = {
        "mlp": "MLP (Neural Network)",
        "cnn1d": "1D CNN",
        "random_forest": "Random Forest",
        "svm": "Support Vector Machine",
        "logistic_regression": "Logistic Regression",
        "knn": "K-Nearest Neighbors",
        "decision_tree": "Decision Tree",
        "naive_bayes": "Naive Bayes",
        "stacking": "Stacking Ensemble",
    }
    dl_path = os.path.join(MODELS_FOLDER, "epilepsy_model.h5")
    if os.path.exists(dl_path):
        available_models.append("mlp")
    for mt in TRADITIONAL_MODELS:
        pkl_path = os.path.join(MODELS_FOLDER, f"epilepsy_model_{mt}.pkl")
        if os.path.exists(pkl_path):
            available_models.append(mt)

    # Use all available trained models automatically on every analysis
    if request.method == "POST":
        requested_models = list(available_models)
    else:
        requested_models = [request.args.get("model_type", None)] if request.args.get("model_type") else []

    results = []
    plots = None
    filename = None
    source = "CSV Upload"
    epilepsy_test = False
    features = None

    if request.method == "POST":
        epilepsy_test = request.form.get("epilepsy_test") == "1"

        # --- Extract features once (works for all models) ---
        manual_features = request.form.getlist("feature_1")
        if manual_features and manual_features[0] != "":
            # Manual input mode
            try:
                features = [float(request.form.get(f"feature_{i}", 0)) for i in range(1, 17)]
                source = "Manual Input"
                if epilepsy_test:
                    source = "Manual Input (Epilepsy Test)"
                filename = "manual_input"
            except Exception as e:
                flash(f"Invalid input: {str(e)}", "error")
                return redirect(request.url)
        elif "file" in request.files:
            file = request.files["file"]
            if file.filename == "":
                flash("No selected file", "error")
                return redirect(request.url)
            if file and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
                file.save(filepath)
                try:
                    X, y, df = prep.load_csv(filepath)
                    features = X[0]
                    source = "CSV Upload"
                    if epilepsy_test:
                        source = "CSV Upload (Epilepsy Test)"
                except Exception as e:
                    flash(f"Failed to read CSV: {str(e)}", "error")
                    return redirect(request.url)
            else:
                flash("Invalid file type. Please upload a CSV file.", "error")
                return redirect(request.url)
        else:
            flash("Please provide manual input or upload a CSV file.", "error")
            return redirect(request.url)

        if features is None:
            flash("No features available for prediction.", "error")
            return redirect(request.url)

        # --- Run prediction for each selected model ---
        for mt in requested_models:
            det_mt, _ = get_detector(model_type=mt)
            if det_mt is None:
                results.append({
                    "model_type": mt,
                    "model_label": model_labels.get(mt, mt),
                    "error": f"Model '{mt}' is not available or failed to load."
                })
                continue

            try:
                X_scaled = prep.transform_single(features)
                probs, pred_class = det_mt.predict_single(X_scaled.flatten())
                class_names = prep.class_names

                if epilepsy_test:
                    healthy_prob = float(probs[0])
                    epilepsy_prob = 1.0 - healthy_prob
                    is_epilepsy = epilepsy_prob > healthy_prob
                    result = {
                        "model_type": mt,
                        "model_label": model_labels.get(mt, mt),
                        "prediction_class": 1 if is_epilepsy else 0,
                        "prediction_name": "Epilepsy Detected" if is_epilepsy else "Healthy",
                        "prediction_color": "#dc3545" if is_epilepsy else "#28a745",
                        "confidence": round((epilepsy_prob if is_epilepsy else healthy_prob) * 100, 2),
                        "class_probabilities": {
                            "Healthy": round(healthy_prob * 100, 2),
                            "Epilepsy": round(epilepsy_prob * 100, 2),
                        },
                        "n_features": len(features),
                        "feature_values": [round(float(v), 2) for v in features],
                        "feature_names": [f"X{i+1}" for i in range(len(features))],
                        "source": source,
                        "epilepsy_test": True,
                        "detailed_probs": {cname: round(float(probs[i]) * 100, 2) for i, cname in enumerate(class_names)},
                        "filename": filename,
                    }
                else:
                    pred_name = CLASS_NAMES.get(pred_class, f"Class {pred_class}")
                    confidence = float(probs[pred_class]) * 100
                    class_probs = {cname: round(float(probs[i]) * 100, 2) for i, cname in enumerate(class_names)}
                    result = {
                        "model_type": mt,
                        "model_label": model_labels.get(mt, mt),
                        "prediction_class": pred_class,
                        "prediction_name": pred_name,
                        "prediction_color": CLASS_COLORS.get(pred_class, "#6c757d"),
                        "confidence": round(confidence, 2),
                        "class_probabilities": class_probs,
                        "n_features": len(features),
                        "feature_values": [round(float(v), 2) for v in features],
                        "feature_names": [f"X{i+1}" for i in range(len(features))],
                        "source": source,
                        "filename": filename,
                    }

                # Attach XAI explanation
                try:
                    result["xai"] = explain_prediction(result)
                    LAST_PREDICTION_RESULT = dict(result)
                except Exception as e:
                    logger.exception("XAI explanation failed")
                    result["xai"] = {"error": str(e)}

                results.append(result)

                # Generate plots for the first successful result only
                if plots is None:
                    try:
                        plots = generate_feature_plots(features, pred_class, class_names, CLASS_COLORS)
                    except Exception as e:
                        logger.exception("Failed to generate feature plots")

            except Exception as e:
                logger.exception(f"Prediction failed for model {mt}")
                results.append({
                    "model_type": mt,
                    "model_label": model_labels.get(mt, mt),
                    "error": str(e)
                })

    # Generate comparison visualisations across all models
    comparison_plots = None
    if len(results) > 1:
        try:
            comparison_plots = generate_comparison_plots(results)
        except Exception as e:
            logger.exception("Failed to generate comparison plots")

    is_multi = len(results) > 1

    return render_template("predict.html",
                           results=results,
                           is_multi=is_multi,
                           result=results[0] if results and not is_multi else None,
                           plots=plots, comparison_plots=comparison_plots,
                           filename=filename,
                           available_models=available_models,
                           model_labels=model_labels,
                           selected_models=requested_models,
                           epilepsy_test=epilepsy_test,
                            n_features=len(features) if features is not None else 0,
                           source=source)


@app.route("/results")
def results():
    """Model evaluation results page showing all trained models' metrics."""
    from app.model import TRADITIONAL_MODELS

    all_model_types = ["mlp", "cnn1d"] + sorted(TRADITIONAL_MODELS)
    model_labels = {
        "mlp": "MLP (Neural Network)",
        "cnn1d": "1D CNN",
        "random_forest": "Random Forest",
        "svm": "Support Vector Machine",
        "logistic_regression": "Logistic Regression",
        "knn": "K-Nearest Neighbors",
        "decision_tree": "Decision Tree",
        "naive_bayes": "Naive Bayes",
        "stacking": "Stacking Ensemble",
    }
    model_descriptions = {
        "mlp": "Multi-layer perceptron with ReLU, batch norm, and dropout",
        "cnn1d": "1D Convolutional Neural Network treating features as a sequence",
        "random_forest": "Ensemble of decision trees with bagging",
        "svm": "Support Vector Machine with RBF kernel",
        "logistic_regression": "Multinomial Logistic Regression with L-BFGS solver",
        "knn": "K-Nearest Neighbors with distance weighting",
        "decision_tree": "Single Decision Tree classifier",
        "naive_bayes": "Gaussian Naive Bayes probabilistic classifier",
        "stacking": "Stacked ensemble combining multiple base models",
    }

    # Load combined comparison metrics if available
    comparison_path = os.path.join(APP_DIR, "all_metrics.json")
    all_results = None
    if os.path.exists(comparison_path):
        with open(comparison_path) as f:
            all_results = json.load(f)

    # Build per-model summary for evaluation display
    model_summaries = []
    for mt in all_model_types:
        metrics_path = os.path.join(APP_DIR, f"metrics_{mt}.json")
        model_path = None
        if mt in TRADITIONAL_MODELS:
            model_path = os.path.join(MODELS_FOLDER, f"epilepsy_model_{mt}.pkl")
        elif mt == "cnn1d":
            model_path = os.path.join(MODELS_FOLDER, "epilepsy_model_cnn1d.h5")
        else:
            model_path = os.path.join(MODELS_FOLDER, "epilepsy_model.h5")

        is_trained = os.path.exists(model_path)
        summary = {
            "model_type": mt,
            "label": model_labels[mt],
            "is_trained": is_trained,
            "test_accuracy": None,
            "test_loss": None,
            "classification_report": None,
            "confusion_matrix": None,
            "n_features": None,
            "n_classes": None,
            "n_train": None,
            "n_test": None,
        }

        # Use combined results if available, otherwise individual metrics file
        if all_results and mt in all_results and "error" not in all_results[mt]:
            r = all_results[mt]
            summary.update({
                "test_accuracy": r.get("test_accuracy"),
                "test_loss": r.get("test_loss"),
                "classification_report": r.get("classification_report"),
                "confusion_matrix": r.get("confusion_matrix"),
                "n_features": r.get("n_features"),
                "n_classes": r.get("n_classes"),
                "n_train": r.get("n_train"),
                "n_test": r.get("n_test"),
            })
        elif is_trained and os.path.exists(metrics_path):
            with open(metrics_path) as f:
                r = json.load(f)
            summary.update({
                "test_accuracy": r.get("test_accuracy"),
                "test_loss": r.get("test_loss"),
                "classification_report": r.get("classification_report"),
                "confusion_matrix": r.get("confusion_matrix"),
                "n_features": r.get("n_features"),
                "n_classes": r.get("n_classes"),
                "n_train": r.get("n_train"),
                "n_test": r.get("n_test"),
            })

        model_summaries.append(summary)

    # Sort by test_accuracy descending (trained models first)
    model_summaries.sort(key=lambda x: (x["is_trained"], x["test_accuracy"] or 0), reverse=True)

    # Best accuracy among trained models
    best_accuracy = None
    for s in model_summaries:
        if s["is_trained"] and s["test_accuracy"] is not None:
            best_accuracy = s["test_accuracy"]
            break

    # Pre-format values for template
    for s in model_summaries:
        if s["test_accuracy"] is not None:
            s["acc_display"] = f"{s['test_accuracy'] * 100:.2f}%"
            s["loss_display"] = f"{s['test_loss']:.4f}" if s["test_loss"] is not None else "-"
            s["acc_is_best"] = (s["test_accuracy"] == best_accuracy)
        else:
            s["acc_display"] = "-"
            s["loss_display"] = "-"
            s["acc_is_best"] = False

    # Determine which model to show detailed metrics for (default: best trained model)
    selected_model = request.args.get("model", None)
    selected_summary = None
    if selected_model:
        for s in model_summaries:
            if s["model_type"] == selected_model:
                selected_summary = s
                break
    if selected_summary is None:
        # Default to best trained model, or first trained model
        for s in model_summaries:
            if s["is_trained"]:
                selected_summary = s
                break

    # Check for plots for the selected model
    plot_suffix = ""
    if selected_summary and selected_summary["is_trained"]:
        mt = selected_summary["model_type"]
        if mt in TRADITIONAL_MODELS or mt == "cnn1d":
            plot_suffix = f"_{mt}"
    has_history = os.path.exists(os.path.join(PLOTS_FOLDER, f"training_history{plot_suffix}.png"))
    has_cm = os.path.exists(os.path.join(PLOTS_FOLDER, f"confusion_matrix{plot_suffix}.png"))
    has_cr = os.path.exists(os.path.join(PLOTS_FOLDER, f"classification_report{plot_suffix}.png"))

    CLASS_COLORS_LIST = ["#28a745", "#ffc107", "#fd7e14", "#dc3545"]

    # Chart data for Plotly comparison
    chart_models = [s["label"] for s in model_summaries if s["is_trained"]]
    chart_accuracies = [round(s["test_accuracy"] * 100, 2) for s in model_summaries if s["is_trained"]]

    return render_template("results.html",
                           model_summaries=model_summaries,
                           selected_summary=selected_summary,
                           selected_model=selected_summary["model_type"] if selected_summary else None,
                           best_accuracy=best_accuracy,
                           has_history=has_history,
                           has_cm=has_cm,
                           has_cr=has_cr,
                           loop_colors=CLASS_COLORS_LIST,
                           plot_suffix=plot_suffix,
                           chart_models=chart_models,
                           chart_accuracies=chart_accuracies,
                           model_descriptions=model_descriptions)


@app.route("/dataset")
def dataset():
    """Dataset exploration page showing database entries and graphical data."""
    import math

    data_path = os.path.join(BASE_DIR, "dataset", "BEED_Data.csv")
    data_path = os.path.abspath(data_path)

    if not os.path.exists(data_path):
        flash("Dataset file not found: dataset/BEED_Data.csv", "error")
        return redirect(url_for("index"))

    df = pd.read_csv(data_path)
    feature_cols = [f"X{i}" for i in range(1, 17)]
    target_col = "y"

    # ---- Basic stats ----
    n_rows, n_cols = df.shape
    missing_total = int(df.isnull().sum().sum())
    duplicates = int(df.duplicated().sum())
    class_counts = df[target_col].value_counts().sort_index()
    class_dist = {int(k): int(v) for k, v in class_counts.items()}

    # ---- Pagination for data table ----
    page = request.args.get("page", 1, type=int)
    per_page = request.args.get("per_page", 25, type=int)
    per_page = min(max(per_page, 10), 100)
    total_pages = math.ceil(n_rows / per_page)
    page = max(1, min(page, total_pages)) if total_pages > 0 else 1
    start = (page - 1) * per_page
    end = min(start + per_page, n_rows)
    page_df = df.iloc[start:end]

    # ---- Helper: fig to base64 ----
    def fig_to_b64(fig):
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
        buf.seek(0)
        return base64.b64encode(buf.read()).decode("utf-8")

    # ---- Graph 1: Class distribution bar ----
    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = plt.cm.Set3(np.linspace(0, 1, len(class_counts)))
    bars = ax.bar([f"Class {k}" for k in class_counts.index], class_counts.values,
                  color=colors, edgecolor="black", linewidth=1)
    ax.set_title("Patient Class Distribution", fontweight="bold")
    ax.set_ylabel("Number of Patients")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + max(class_counts.values) * 0.01,
                f"{int(h)}", ha="center", va="bottom", fontweight="bold")
    plt.tight_layout()
    class_dist_b64 = fig_to_b64(fig)
    plt.close(fig)

    # ---- Graph 2: Feature distributions (histograms, grid) ----
    n_feat = len(feature_cols)
    n_cols_g = 4
    n_rows_g = int(np.ceil(n_feat / n_cols_g))
    fig, axes = plt.subplots(n_rows_g, n_cols_g, figsize=(16, 4 * n_rows_g))
    axes = axes.flatten()
    palette = sns.color_palette("tab10")
    for i, col in enumerate(feature_cols):
        axes[i].hist(df[col], bins=30, color=palette[i % len(palette)],
                     edgecolor="black", alpha=0.7)
        axes[i].set_title(col, fontweight="bold", fontsize=10)
        axes[i].set_xlabel(col, fontsize=9)
        axes[i].set_ylabel("Freq", fontsize=9)
        axes[i].grid(axis="y", alpha=0.3, linestyle="--")
        axes[i].tick_params(labelsize=8)
    for j in range(n_feat, len(axes)):
        axes[j].set_visible(False)
    plt.suptitle("Feature Distributions (X1-X16)", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    feature_dist_b64 = fig_to_b64(fig)
    plt.close(fig)

    # ---- Graph 3: Correlation heatmap ----
    fig, ax = plt.subplots(figsize=(10, 9))
    corr = df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, cmap="RdBu_r", center=0, square=True,
                linewidths=0.5, cbar_kws={"shrink": 0.7}, ax=ax, annot=False)
    ax.set_title("Feature Correlation Matrix", fontweight="bold", pad=15)
    plt.tight_layout()
    corr_heatmap_b64 = fig_to_b64(fig)
    plt.close(fig)

    # ---- Graph 4: Correlation with target ----
    fig, ax = plt.subplots(figsize=(9, 6))
    target_corr = df.corr()[target_col].drop(target_col).sort_values(ascending=True)
    bar_colors = ["#d73027" if v < 0 else "#1a9850" for v in target_corr.values]
    bars = ax.barh(target_corr.index, target_corr.values, color=bar_colors,
                   edgecolor="black", linewidth=1)
    ax.set_title("Feature Correlation with Target (y)", fontweight="bold")
    ax.set_xlabel("Correlation Coefficient")
    ax.grid(axis="x", alpha=0.3, linestyle="--")
    for b in bars:
        w = b.get_width()
        ax.text(w + (0.01 if w >= 0 else -0.01), b.get_y() + b.get_height() / 2,
                f"{w:.2f}", va="center", ha="left" if w >= 0 else "right",
                fontweight="bold", fontsize=9)
    plt.tight_layout()
    target_corr_b64 = fig_to_b64(fig)
    plt.close(fig)

    # ---- Graph 5: Average feature profile by class ----
    fig, ax = plt.subplots(figsize=(10, 5))
    palette = sns.color_palette("tab10")
    for cls in sorted(df[target_col].unique()):
        class_rows = df[df[target_col] == cls]
        mean_vals = [class_rows[col].mean() for col in feature_cols]
        ax.plot(range(1, 17), mean_vals, marker="o", linewidth=2, markersize=5,
                label=f"Class {cls} (n={len(class_rows)})",
                color=palette[cls % len(palette)])
    ax.set_title("Average Feature Profile by Patient Class", fontweight="bold")
    ax.set_xlabel("Feature")
    ax.set_ylabel("Mean Value")
    ax.set_xticks(range(1, 17))
    ax.set_xticklabels([f"X{i}" for i in range(1, 17)], rotation=45)
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(loc="best", fontsize=9)
    plt.tight_layout()
    avg_profile_b64 = fig_to_b64(fig)
    plt.close(fig)

    # ---- Graph 6: Box plots by class (top 6 features) ----
    top_features = target_corr.abs().sort_values(ascending=False).head(6).index.tolist()
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    axes = axes.flatten()
    for i, col in enumerate(top_features):
        sns.boxplot(x=target_col, y=col, data=df, ax=axes[i], palette="Set3")
        axes[i].set_title(f"{col} by Class", fontweight="bold", fontsize=11)
        axes[i].set_xlabel("Class", fontsize=10)
        axes[i].set_ylabel(col, fontsize=10)
        axes[i].grid(axis="y", alpha=0.3, linestyle="--")
    plt.suptitle("Top Features Box Plots by Class", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    box_plots_b64 = fig_to_b64(fig)
    plt.close(fig)

    # ---- Descriptive stats table ----
    desc_stats = df.describe().round(2)
    desc_html = desc_stats.to_html(classes="table table-sm table-striped table-hover",
                                   border=0)

    # Pagination range for template
    _lo = max(1, page - 2)
    _hi = min(total_pages, page + 2)
    pagination_pages = list(range(_lo, _hi + 1)) if total_pages > 0 else []

    return render_template("dataset.html",
                           n_rows=n_rows,
                           n_cols=n_cols,
                           missing_total=missing_total,
                           duplicates=duplicates,
                           class_dist=class_dist,
                           class_dist_b64=class_dist_b64,
                           feature_dist_b64=feature_dist_b64,
                           corr_heatmap_b64=corr_heatmap_b64,
                           target_corr_b64=target_corr_b64,
                           avg_profile_b64=avg_profile_b64,
                           box_plots_b64=box_plots_b64,
                           desc_html=desc_html,
                           page_df=page_df,
                           page=page,
                           per_page=per_page,
                           total_pages=total_pages,
                           total_rows=n_rows,
                           start=start + 1,
                           end=end,
                           pagination_pages=pagination_pages,
                           feature_cols=feature_cols,
                           target_col=target_col)


@app.route("/static/plots/<path:filename>")
def plots(filename):
    return send_from_directory(PLOTS_FOLDER, filename)


@app.route("/static/uploads/<path:filename>")
def uploads(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    global LAST_PREDICTION_RESULT
    # Determine model type(s) from JSON body or form data
    requested_models = None
    if request.is_json:
        data = request.get_json(silent=True) or {}
        mt = data.get("model_type", None)
        if isinstance(mt, list):
            requested_models = mt
        elif mt:
            requested_models = [mt]
    else:
        requested_models = request.form.getlist("model_type")
        if not requested_models:
            single = request.form.get("model_type", None)
            requested_models = [single] if single else []

    if not requested_models:
        return jsonify({"error": "Provide 'model_type' (string or array)"}), 400

    # Load preprocessor once (shared across all models)
    _, prep = get_detector()
    if prep is None:
        return jsonify({"error": "No preprocessor loaded"}), 400

    from app.model import TRADITIONAL_MODELS
    model_labels = {
        "mlp": "MLP (Neural Network)",
        "cnn1d": "1D CNN",
        "random_forest": "Random Forest",
        "svm": "Support Vector Machine",
        "logistic_regression": "Logistic Regression",
        "knn": "K-Nearest Neighbors",
        "decision_tree": "Decision Tree",
        "naive_bayes": "Naive Bayes",
        "stacking": "Stacking Ensemble",
    }

    results = []

    # Support JSON manual input: {"features": [v1, ..., v16], "epilepsy_test": true}
    if request.is_json:
        data = request.get_json()
        features = data.get("features")
        if features is None:
            return jsonify({"error": "Provide 'features' array of 16 values"}), 400
        if len(features) != 16:
            return jsonify({"error": f"Expected 16 features, got {len(features)}"}), 400
        try:
            features = [float(f) for f in features]
        except Exception as e:
            return jsonify({"error": str(e)}), 400
        epilepsy_test = data.get("epilepsy_test", False)
        explain = str(
            data.get("explain", request.args.get("explain", "0"))
        ).lower() in ("1", "true", "yes")

        for mt in requested_models:
            det_mt, _ = get_detector(model_type=mt)
            if det_mt is None:
                results.append({
                    "model_type": mt,
                    "model_label": model_labels.get(mt, mt),
                    "error": f"Model '{mt}' not available."
                })
                continue

            try:
                X_scaled = prep.transform_single(features)
                probs, pred_class = det_mt.predict_single(X_scaled.flatten())
                class_names = prep.class_names

                if epilepsy_test:
                    healthy_prob = float(probs[0])
                    epilepsy_prob = 1.0 - healthy_prob
                    is_epilepsy = epilepsy_prob > healthy_prob
                    response = {
                        "model_type": mt,
                        "model_label": model_labels.get(mt, mt),
                        "epilepsy_test": True,
                        "prediction_class": 1 if is_epilepsy else 0,
                        "prediction_name": "Epilepsy Detected" if is_epilepsy else "Healthy",
                        "confidence": round((epilepsy_prob if is_epilepsy else healthy_prob) * 100, 2),
                        "class_probabilities": {
                            "Healthy": round(healthy_prob * 100, 2),
                            "Epilepsy": round(epilepsy_prob * 100, 2),
                        },
                        "detailed_probs": {
                            class_names[i]: round(float(p) * 100, 2) for i, p in enumerate(probs)
                        },
                    }
                else:
                    response = {
                        "model_type": mt,
                        "model_label": model_labels.get(mt, mt),
                        "prediction_class": int(pred_class),
                        "prediction_name": CLASS_NAMES.get(int(pred_class), f"Class {pred_class}"),
                        "confidence": round(float(probs[pred_class]) * 100, 2),
                        "class_probabilities": {
                            class_names[i]: round(float(p) * 100, 2) for i, p in enumerate(probs)
                        },
                    }

                if explain:
                    try:
                        response["xai"] = explain_prediction(response)
                    except Exception as e:
                        logger.exception("XAI explanation failed")
                        response["xai"] = {"error": str(e)}
                try:
                    LAST_PREDICTION_RESULT = dict(response)
                except Exception:
                    pass
                results.append(response)
            except Exception as e:
                logger.exception(f"Prediction failed for model {mt}")
                results.append({
                    "model_type": mt,
                    "model_label": model_labels.get(mt, mt),
                    "error": str(e)
                })

        return jsonify({"results": results, "is_multi": len(results) > 1})

    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400
    file = request.files["file"]
    if not allowed_file(file.filename):
        return jsonify({"error": "Invalid file type"}), 400

    epilepsy_test = request.form.get("epilepsy_test", "").lower() in ("1", "true", "yes")

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)

    try:
        X, y, df = prep.load_csv(filepath)
        features = X[0]

        for mt in requested_models:
            det_mt, _ = get_detector(model_type=mt)
            if det_mt is None:
                results.append({
                    "model_type": mt,
                    "model_label": model_labels.get(mt, mt),
                    "error": f"Model '{mt}' not available."
                })
                continue

            try:
                X_scaled = prep.transform_single(features)
                probs, pred_class = det_mt.predict_single(X_scaled.flatten())
                class_names = prep.class_names
                explain = str(
                    request.form.get("explain", request.args.get("explain", "0"))
                ).lower() in ("1", "true", "yes")

                if epilepsy_test:
                    healthy_prob = float(probs[0])
                    epilepsy_prob = 1.0 - healthy_prob
                    is_epilepsy = epilepsy_prob > healthy_prob
                    response = {
                        "model_type": mt,
                        "model_label": model_labels.get(mt, mt),
                        "filename": filename,
                        "epilepsy_test": True,
                        "prediction_class": 1 if is_epilepsy else 0,
                        "prediction_name": "Epilepsy Detected" if is_epilepsy else "Healthy",
                        "confidence": round((epilepsy_prob if is_epilepsy else healthy_prob) * 100, 2),
                        "class_probabilities": {
                            "Healthy": round(healthy_prob * 100, 2),
                            "Epilepsy": round(epilepsy_prob * 100, 2),
                        },
                        "detailed_probs": {
                            class_names[i]: round(float(p) * 100, 2) for i, p in enumerate(probs)
                        },
                    }
                else:
                    response = {
                        "model_type": mt,
                        "model_label": model_labels.get(mt, mt),
                        "filename": filename,
                        "prediction_class": int(pred_class),
                        "prediction_name": CLASS_NAMES.get(int(pred_class), f"Class {pred_class}"),
                        "confidence": round(float(probs[pred_class]) * 100, 2),
                        "class_probabilities": {
                            class_names[i]: round(float(p) * 100, 2) for i, p in enumerate(probs)
                        },
                    }

                if explain:
                    try:
                        response["xai"] = explain_prediction(response)
                    except Exception as e:
                        logger.exception("XAI explanation failed")
                        response["xai"] = {"error": str(e)}
                try:
                    LAST_PREDICTION_RESULT = dict(response)
                except Exception:
                    pass
                results.append(response)
            except Exception as e:
                logger.exception(f"Prediction failed for model {mt}")
                results.append({
                    "model_type": mt,
                    "model_label": model_labels.get(mt, mt),
                    "error": str(e)
                })

        return jsonify({"results": results, "is_multi": len(results) > 1})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/xai/explain", methods=["POST"])
def xai_explain():
    """Explain a prediction result using the offline local XAI LLM.

    Body: {"result": {...prediction output...}}
    Returns: {"explanation": str, "verdict": "positive"|"negative", "source": "llm"|"fallback"}
    """
    if request.is_json:
        data = request.get_json(silent=True) or {}
    else:
        data = request.form or {}
    result = data.get("result")
    if not result or not isinstance(result, dict):
        return jsonify(
            {"error": "Provide a 'result' object with the prediction output"}
        ), 400
    try:
        explanation = explain_prediction(result)
        return jsonify(explanation)
    except Exception as e:
        logger.exception("XAI explanation failed")
        return jsonify({"error": str(e)}), 500


@app.route("/api/xai/chat", methods=["POST"])
def xai_chat():
    """Context-locked chat about the last seizure prediction result.

    Body: {"message": "user question", "result": {...optional prediction result...}}
    Only answers in context of the provided/stored prediction; off-topic queries
    are refused with a stay-on-topic reminder.
    """
    global LAST_PREDICTION_RESULT
    data = request.get_json(silent=True) or {}
    message = data.get("message", "").strip()
    if not message:
        return jsonify({"error": "Provide a non-empty 'message'"}), 400

    # Prefer result passed in the request body; fall back to stored result.
    result = data.get("result")
    if result is None:
        result = LAST_PREDICTION_RESULT
    else:
        # Persist for subsequent chat turns
        try:
            LAST_PREDICTION_RESULT = dict(result)
        except Exception:
            pass

    if result is None:
        return jsonify({
            "response": "No seizure prediction result is available yet. "
                        "Please run a detection first on the Detect page, "
                        "then ask me about the result.",
            "model": data.get("model", "llama3.2"),
            "on_topic": False,
        }), 200

    # Build a strict domain-specific + context-locked system prompt bound to this prediction.
    pred_class = result.get("prediction_class")
    pred_name = result.get("prediction_name")
    confidence = result.get("confidence")
    probs = result.get("class_probabilities") or {}
    detailed = result.get("detailed_probs") or {}
    epilepsy_test = bool(result.get("epilepsy_test"))
    source = result.get("source")

    context_lines = [
        DOMAIN_SYSTEM_PROMPT,
        "",
        "CURRENT SEIZURE PREDICTION RESULT (the ONLY topic you may discuss):",
        f"- Prediction: {pred_name} (class {pred_class})",
        f"- Confidence: {confidence}%",
        f"- Binary epilepsy test: {epilepsy_test}",
        f"- Class probabilities: {json.dumps(probs)}",
        f"- Detailed probabilities: {json.dumps(detailed)}",
        f"- Source: {source}",
        "",
        "STRICT RULES:",
        "1. You must ONLY answer questions directly related to THIS seizure prediction result.",
        "2. Do NOT provide medical diagnosis, treatment advice, or general medical information.",
        "3. If the user asks anything outside the context of these specific seizure prediction "
        "results (e.g., general health, other diseases, unrelated topics), politely refuse and "
        "tell them to stay on topic. Remind them this assistant only explains the current "
        "EEG seizure prediction output.",
        "4. Always ground your answers in the probabilities and class above. "
        "State whether the output is POSITIVE (seizure/epilepsy detected) or NEGATIVE (healthy) "
        "when relevant.",
        "5. Do not claim certainty beyond what the probabilities show. "
        "Advise confirming results with a neurologist.",
    ]
    system_prompt = "\n".join(context_lines)

    model = data.get("model", "llama3.2")
    temperature = data.get("temperature", 0.3)

    response_text, used_model, used_ollama = _chat_with_ollama_or_fallback(
        system_prompt, message, model, temperature
    )
    return jsonify({
        "response": response_text,
        "model": used_model,
        "done": True,
        "on_topic": True,
        "source": "ollama" if used_ollama else "domain-fallback",
    })


@app.route("/health")
def health():
    det, _ = get_detector()
    return jsonify({"status": "ok", "model_loaded": det is not None,
                    "xai_chat_server": bool(XAI_CHAT_AVAILABLE or port_in_use(port=CHAT_SERVER_PORT))})


@app.route("/chat")
def chat():
    """Offline AI chat page powered by the local XAI/Ollama server."""
    return render_template("chat.html", xai_server=port_in_use(port=CHAT_SERVER_PORT))


@app.route("/api/chat", methods=["POST"])
def api_chat():
    """Domain-specific chat powered by the local offline XAI/Ollama server."""
    data = request.get_json(silent=True) or {}
    messages = data.get("messages")
    if not isinstance(messages, list) or not messages:
        return jsonify({"error": "Provide a non-empty 'messages' array"}), 400

    model = data.get("model", "llama3.2")
    stream = bool(data.get("stream", False))
    temperature = data.get("temperature", 0.7)

    # Compose user message from the messages array
    user_message = ""
    for m in messages:
        if isinstance(m, dict):
            role = m.get("role", "user")
            content = m.get("content", "")
            if role == "user":
                user_message += str(content) + "\n"
    user_message = user_message.strip()
    if not user_message:
        return jsonify({"error": "Provide at least one user message"}), 400

    # Default system prompt is domain-specific unless caller overrides
    system_prompt = data.get("system_prompt") or DOMAIN_SYSTEM_PROMPT

    response_text, used_model, used_ollama = _chat_with_ollama_or_fallback(
        system_prompt, user_message, model, temperature
    )
    return jsonify({
        "response": response_text,
        "model": used_model,
        "done": True,
        "source": "ollama" if used_ollama else "domain-fallback",
    })


# ── Global error handlers (prevent crash pages) ───────────────────────────
@app.errorhandler(404)
def handle_404(e):
    if request.path.startswith("/api/"):
        return jsonify({"error": "Not found"}), 404
    return render_template("index.html", model_loaded=get_detector()[0] is not None), 404


@app.errorhandler(500)
def handle_500(e):
    logger.exception("Unhandled server error")
    if request.path.startswith("/api/"):
        return jsonify({"error": "Internal server error"}), 500
    flash("An unexpected error occurred. The server is still running.", "warning")
    return render_template("index.html", model_loaded=get_detector()[0] is not None), 500


if __name__ == "__main__":
    # Start the XAI chat server non-blocking so Flask comes up immediately.
    ensure_xai_chat_server(blocking=False)

    flask_port = int(os.environ.get("FLASK_PORT", find_free_port(preferred=5000)))
    try:
        app.run(debug=False, host="0.0.0.0", port=flask_port, use_reloader=False)
    except OSError as e:
        if "only one usage of each socket address" in str(e) or "address already in use" in str(e).lower():
            alternate = find_free_port(preferred=flask_port + 1)
            logger.error("Port %d is already in use. Retrying on port %d ...", flask_port, alternate)
            app.run(debug=False, host="0.0.0.0", port=alternate, use_reloader=False)
        else:
            raise
