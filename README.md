# Encephron — EEG Epilepsy Detection & Brain Digital Twin

Multi-class EEG seizure/epilepsy detection platform built with **Flask**, **TensorFlow/Keras**, **scikit-learn**, and an **offline Explainable AI (XAI)** chat stack. Trains and compares 9+ models (MLP, 1D CNN, Random Forest, SVM, Logistic Regression, KNN, Decision Tree, Naive Bayes, Stacking, Voting Ensemble) on the BEED EEG feature dataset and explains every prediction in clinical, non-diagnostic language.

[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-3.0.0-000?logo=flask)](https://flask.palletsprojects.com/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-FF6F00?logo=tensorflow)](https://www.tensorflow.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4.2-F7931E?logo=scikit-learn)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 📑 Table of Contents

1. [Project Overview](#project-overview)
2. [Features](#features)
3. [Project Structure](#project-structure)
4. [Dataset](#dataset)
5. [Models Implemented](#models-implemented)
6. [Installation](#installation)
7. [Usage](#usage)
8. [API Reference](#api-reference)
9. [Explainable AI (XAI)](#explainable-ai-xai)
10. [Training Pipeline](#training-pipeline)
11. [Project Status / Roadmap](#project-status--roadmap)
12. [License](#license)
13. [Memory / Agent Log](#memory--agent-log)

---

## 1. Project Overview

**Encephron** is a clinical neuro-analytics web platform for EEG-based epilepsy/seizure detection. It accepts 16 EEG features (X1–X16) per patient record — either by manual entry or CSV upload — runs them through a trained classifier, and returns the predicted seizure class, confidence, class probabilities, and an explainable-AI rationale.

Target classes (4-class multi-class):
- **Class 0 — Healthy** (normal / negative)
- **Class 1 — Generalized Seizure**
- **Class 2 — Focal Seizure**
- **Class 3 — Seizure Event**

A binary "epilepsy test" mode is also available (Healthy vs Epilepsy).

The system is intended as a decision-support aid only. All outputs carry a disclaimer that results are **not medical diagnoses** and must be confirmed by a qualified neurologist.

---

## 2. Features

- **Multi-class epilepsy detection** (4 classes) via Flask web UI.
- **Manual input** (16 feature fields X1–X16) and **CSV upload** prediction modes.
- **9+ models**: MLP, 1D CNN, Random Forest, SVM, Logistic Regression, KNN, Decision Tree, Naive Bayes, Stacking Ensemble, Voting Ensemble.
- **Model training** with background threads, live progress polling, early stopping, class-weight balancing, and label smoothing.
- **Model comparison** page with accuracy charts, confusion matrices, and classification reports.
- **Dataset exploration** page with pagination, class distribution, correlation heatmaps, feature distributions, and box plots.
- **Streamlit dashboard** (`dashboard.py`) for interactive patient dataset analysis.
- **Offline XAI chat**: local Ollama/llama.cpp server (Portable AI Chat Server in `xai/Shared`) with a domain-specific rule-based fallback — works without internet.
- **REST APIs**: `/api/predict`, `/api/xai/explain`, `/api/xai/chat`, `/api/chat`, `/health`.
- **Pre-trained models** included (regenerable via training routes).

---

## 3. Project Structure

```
Epilepsy-Detection-and-brain-digitaltwin/
├── app.py                      # Flask application (routes, training, XAI chat)
├── dashboard.py                # Streamlit dataset analysis dashboard
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── AGENTS.md                   # Agent memory / change log (this project's working log)
├── .gitignore                  # Git ignore rules
├── test.csv                    # Sample test CSV
├── temp_model.h5               # Temporary model artifact
├── mermaid-diagram.png         # System architecture diagram
├── Methodology_EEG_Epilepsy_Detection.docx
├── Methodology_Detailed_EEG_Epilepsy.docx
├── create_methodology.py       # Word document methodology generator
├── create_detailed_methodology.py
├── dataset/
│   └── BEED_Data.csv           # EEG feature dataset (8001 rows, X1-X16 + y)
├── dataset_graphs/             # Pre-generated dataset analysis PNGs
│   ├── 01_class_distribution.png
│   └── ... (12 plots)
├── scripts/
│   └── train.py                # End-to-end training pipeline (train_pipeline, train_all_models)
├── app/
│   ├── __init__.py
│   ├── model.py                # EpilepsyDetector wrapper + model builders (MLP, CNN1D, RF, SVM, LR, KNN, DT, NB, Stacking, Voting)
│   ├── preprocess.py           # EEGPreprocessor (load, scale, encode, split 70/15/15)
│   ├── xai.py                  # Offline explainable AI (LLM + rule-based fallback)
│   ├── models/                 # Trained model artifacts (.h5, .pkl, preprocessor.pkl)
│   ├── static/
│   │   ├── css/style.css
│   │   ├── js/
│   │   ├── plots/              # Generated training/confusion-matrix plots
│   │   └── uploads/            # Uploaded CSVs
│   └── templates/              # Jinja2 HTML templates
│       ├── base.html
│       ├── index.html
│       ├── predict.html
│       ├── train.html
│       ├── train_live.html
│       ├── compare.html
│       ├── results.html
│       ├── dataset.html
│       └── chat.html
└── xai/Shared/                 # Portable offline AI chat server (Ollama / llama.cpp)
    ├── chat_server.py
    ├── bin/                    # ollama-windows.exe, llama-server.exe, DLLs (gitignored)
    ├── models/                 # GGUF language models (gitignored, multi-GB)
    ├── config/, vendor/, chat_data/, scripts/
    └── FastChatUI.html
```

---

## 4. Dataset

**File:** `dataset/BEED_Data.csv`
- **Rows:** 8,001 patient records
- **Features:** 16 EEG features (`X1` … `X16`)
- **Target:** `y` with classes `0, 1, 2, 3`
- **Split:** 70% train / 15% validation / 15% test (stratified)
- **Preprocessing:** `StandardScaler` feature scaling + `LabelEncoder` target encoding

Class mapping (see `app/preprocess.py:18`):
| Class | Label |
|-------|-------|
| 0 | Healthy |
| 1 | Generalized Seizure |
| 2 | Focal Seizure |
| 3 | Seizure Event |

---

## 5. Models Implemented

All models live in `app/model.py` and are trained via `scripts/train.py`.

| Model | Type | File |
|-------|------|------|
| MLP | Deep Neural Network (residual blocks + SE attention) | `epilepsy_model.h5` |
| CNN1D | 1D Convolutional Neural Network | `epilepsy_model_cnn1d.h5` |
| Random Forest | Ensemble of decision trees | `epilepsy_model_random_forest.pkl` |
| SVM | Support Vector Machine (RBF) | `epilepsy_model_svm.pkl` |
| Logistic Regression | Multinomial (L-BFGS) | `epilepsy_model_logistic_regression.pkl` |
| KNN | K-Nearest Neighbors | `epilepsy_model_knn.pkl` |
| Decision Tree | Single decision tree | `epilepsy_model_decision_tree.pkl` |
| Naive Bayes | Gaussian NB | `epilepsy_model_naive_bayes.pkl` |
| Stacking | Stacked ensemble (LR meta-learner) | built at train time |
| Voting Ensemble | Soft voting over traditional ML models | `epilepsy_model_voting_ensemble.pkl` |

Training enhancements: class-weight balancing for imbalanced data, early stopping (patience 30), ReduceLROnPlateau, label smoothing (0.1), L2 regularization, dropout, and batch normalization.

---

## 6. Installation

### Prerequisites
- Python 3.10+
- pip

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/Coding-with-Akrash/Epilepsy-Detection-and-brain-digitaltwin.git
cd Epilepsy-Detection-and-brain-digitaltwin

# 2. Create and activate a virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the Flask app
python app.py
```

The app starts on `http://127.0.0.1:5000` (or the next free port if 5000 is taken).

### Run the Streamlit dashboard (separate process)
```bash
streamlit run dashboard.py
```

---

## 7. Usage

Open `http://127.0.0.1:5000` in your browser.

| Page | Purpose |
|------|---------|
| `/` | Home — model load status |
| `/predict` | Detect epilepsy from manual input or CSV upload |
| `/train` | Train a single model (background) |
| `/train-all` | Train all models + voting ensemble |
| `/train-live` | Live training progress |
| `/train-status` | JSON training status (polling endpoint) |
| `/compare` | Compare all trained models |
| `/results` | Detailed evaluation results per model |
| `/dataset` | Explore the BEED dataset with charts |
| `/chat` | Offline AI chat about seizure predictions |
| `/health` | Health check (model + XAI server status) |

### Train a model
1. Go to **Train Model**.
2. Select model type, epochs, batch size, learning rate.
3. Click Train. Progress streams to **Live Training**.
4. Trained models are saved to `app/models/`.

### Run a prediction
1. Go to **Detect**.
2. Enter 16 feature values (X1–X16) manually, or upload a CSV.
3. Optionally enable **Epilepsy Test** (binary Healthy vs Epilepsy mode).
4. Select one or more models and submit.
5. View predicted class, confidence, probabilities, feature plots, and XAI explanation.

---

## 8. API Reference

### `POST /api/predict`
Predict from JSON or multipart file.
- JSON body: `{"features": [16 floats], "model_type": "mlp", "epilepsy_test": false, "explain": true}`
- Multipart: `file` (CSV) + `model_type` + `epilepsy_test` + `explain`

### `POST /api/xai/explain`
Explain a prediction result.
- Body: `{"result": {...prediction output...}}`
- Returns: `{"explanation", "verdict", "source"}`

### `POST /api/xai/chat`
Context-locked chat about the last prediction.
- Body: `{"message": "...", "result": {...optional...}, "model": "llama3.2", "temperature": 0.3}`

### `POST /api/chat`
General domain-specific chat.
- Body: `{"messages": [...], "model": "llama3.2", "temperature": 0.7}`

### `GET /health`
Returns `{"status", "model_loaded", "xai_chat_server"}`.

---

## 9. Explainable AI (XAI)

Each prediction is paired with an XAI explanation (`app/xai.py`):

- **Primary:** Offline local LLM via the Portable AI Chat Server (`xai/Shared/chat_server.py`) on port 3333, proxying Ollama (`127.0.0.1:11434`) or llama.cpp.
- **Fallback:** Deterministic rule-based explanation when the LLM is unreachable — predictions are never blocked.
- **Verdict:** `positive` (epilepsy/seizure detected, classes 1–3) or `negative` (healthy, class 0).
- All explanations are clinical, short, objective, and include a neurologist-confirmation disclaimer. The assistant refuses off-topic/medical-advice queries.

The domain system prompt lives in `app.py:51` (`DOMAIN_SYSTEM_PROMPT`).

---

## 10. Training Pipeline

Entry point: `scripts/train.py` → `train_pipeline(...)`.

Flow:
1. `EEGPreprocessor.preprocess_file()` loads `BEED_Data.csv`, fits scaler/encoder, splits 70/15/15.
2. `EpilepsyDetector` builds the selected model (DL via Keras or traditional via scikit-learn).
3. Class weights computed for imbalance; model trained with callbacks (early stopping, LR reduction, checkpoint).
4. Model saved to `app/models/`; preprocessor saved to `app/models/preprocessor.pkl`.
5. Test-set metrics, classification report, and confusion matrix saved as JSON/PNG.
6. `train_all_models()` trains MLP, CNN1D, all traditional models, then a voting ensemble, and writes `app/all_metrics.json`.

Run all:
```bash
python scripts/train.py   # trains MLP by default
```
Or use the web UI at `/train` / `/train-all`.

---

## 11. Project Status / Roadmap

✅ **Completed**
- Flask web application with all detection/training/comparison/dataset/chat routes
- 9+ ML/DL models implemented and trainable
- Pre-trained models saved in `app/models/`
- Offline XAI with LLM + rule-based fallback
- Streamlit dataset dashboard
- Dataset graphs and methodology documents
- REST API endpoints

🗓️ **Remaining / Future Work**
- Fine-tune model hyperparameters for higher accuracy on imbalanced classes
- Add patient-level longitudinal tracking (brain digital twin time-series)
- Deploy to a cloud platform (Heroku / Render / AWS)
- Add user authentication and prediction history persistence
- Expand XAI with feature-attribution visualizations (SHAP / Grad-CAM)
- Add CI/CD pipeline and unit/integration tests

---

## 12. License

MIT License. See `LICENSE` (to be added) for details.

> **Disclaimer:** This system is an educational/research decision-support tool. It does **not** provide medical diagnosis, treatment, or prescriptions. Always confirm EEG seizure detection results with a qualified neurologist.

---

## 13. Memory / Agent Log

Agent working memory and change history for this project is maintained in **`AGENTS.md`**. Any agent continuing work on this repository must read `AGENTS.md` first to understand what is completed, what has been changed, and what remains.
