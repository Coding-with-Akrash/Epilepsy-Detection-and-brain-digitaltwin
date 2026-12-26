# AGENTS.md — Agent Working Memory & Change Log

**Project:** Epilepsy-Detection-and-brain-digitaltwin  
**Repo:** https://github.com/Coding-with-Akrash/Epilepsy-Detection-and-brain-digitaltwin.git  
**Local path:** `D:\fyp demo`  
**Branch:** `main`  
**Agent:** Kilo (software engineer)

> PURPOSE: This file is the agent's long-term memory. Any agent (including a different one) assigned to this repository MUST read this file first to understand what the project is, what has been completed, what files were changed/added, and what remains. Entries are recorded by timestamp (UTC).

---

## 1. Project Snapshot (as of first agent session)

**What this project is:**
A Flask web application for multi-class EEG epilepsy/seizure detection (4 classes: Healthy, Generalized Seizure, Focal Seizure, Seizure Event) using 16 EEG features (X1–X16) from the BEED dataset (`dataset/BEED_Data.csv`, 8,001 rows). Includes 9+ trainable models (MLP, 1D CNN, Random Forest, SVM, Logistic Regression, KNN, Decision Tree, Naive Bayes, Stacking, Voting Ensemble), an offline Explainable AI (XAI) chat stack (Ollama/llama.cpp via Portable AI Chat Server in `xai/Shared`) with a rule-based fallback, a Streamlit dataset dashboard (`dashboard.py`), and REST APIs.

**Brand/UI name:** Encephron (see `app/templates/base.html`).

**Key entry points:**
- `app.py` — Flask app, all routes, training orchestration, XAI chat server management
- `scripts/train.py` — end-to-end training pipeline (`train_pipeline`, `train_all_models`)
- `app/preprocess.py` — `EEGPreprocessor` (load/scale/encode/split 70/15/15)
- `app/model.py` — `EpilepsyDetector` wrapper + model builders
- `app/xai.py` — offline XAI explanation (LLM + rule-based fallback)
- `dashboard.py` — Streamlit dataset analysis dashboard
- `requirements.txt` — Flask 3.0.0, numpy, pandas, scikit-learn, tensorflow 2.15.0, matplotlib, plotly, werkzeug

**Pre-trained models present** (in `app/models/`):
`epilepsy_model.h5`, `epilepsy_model_cnn1d.h5`, `epilepsy_model_random_forest.pkl`, `epilepsy_model_svm.pkl`, `epilepsy_model_logistic_regression.pkl`, `epilepsy_model_knn.pkl`, `epilepsy_model_decision_tree.pkl`, `epilepsy_model_naive_bayes.pkl`, `preprocessor.pkl`. (`voting_ensemble.pkl` is gitignored — 104 MB, over GitHub's 100 MB file limit; regenerate via `/train-all`.)

**Key routes:** `/`, `/predict`, `/train`, `/train-all`, `/train-live`, `/train-status`, `/compare`, `/results`, `/dataset`, `/chat`, `/health`, `/api/predict`, `/api/xai/explain`, `/api/xai/chat`, `/api/chat`.

**Notable design details:**
- Class names/colors: `app/preprocess.py:18` (0=Healthy green, 1=Generalized yellow, 2=Focal orange, 3=Seizure Event red)
- Domain system prompt: `app.py:51` (`DOMAIN_SYSTEM_PROMPT`); XAI fallback responder `app.py:107` (`_domain_fallback_response`)
- XAI chat server port 3333; Ollama host `127.0.0.1:11434`; `XAI_CHAT_AVAILABLE` flag
- Training status tracked in-memory via `training_status` dict + `training_lock` (`app.py:315`)
- GitHub file limit note: multi-GB GGUF models, venv, compiled DLLs/EXEs, and the 104 MB voting ensemble are gitignored (see `.gitignore`). Smaller trained models (.h5, smaller .pkl) are kept.

---

## 2. Timestamped Change Log

| Timestamp (UTC) | Action | File(s) | Summary |
|-----------------|--------|---------|---------|
| 2026-12-26T08:07:43Z | INITIAL REVIEW (this session) | All | Explored full repository structure. Read `app.py` (1,833 lines), `scripts/train.py`, `app/preprocess.py`, `app/model.py`, `app/xai.py`, `dashboard.py`, `requirements.txt`, templates, and confirmed pre-trained models + dataset present. Identified project as a complete, runnable Flask epilepsy-detection platform. |
| 2026-12-26T08:07:43Z | GIT SETUP | `.gitignore` (NEW) | Initialized git repo concept; created `.gitignore` excluding `venv/`, `__pycache__/`, `*.pyc`, `*.gguf`, `*.bin`, `*.dll`, `*.exe`, `*.lib`, `*.pyd`, `xai/Shared/bin/`, `xai/Shared/models/`, `temp_model.h5`, `*.log`, `.env`. Keeps pushable trained models (.h5, smaller .pkl). |
| 2026-12-26T08:07:43Z | DOCUMENTATION | `README.md` (NEW) | Created complete detailed README: overview, features, project structure, dataset, models, installation, usage, API reference, XAI, training pipeline, project status/roadmap, license + disclaimer. |
| 2026-12-26T08:07:43Z | AGENT MEMORY | `AGENTS.md` (NEW) | Created this file — agent working memory & change log with timestamps. |

---

## 3. Completion Status

### ✅ COMPLETED
| Area | Details |
|------|---------|
| Flask web app | All routes implemented in `app.py`; Jinja2 templates in `app/templates/`; CSS `app/static/css/style.css` |
| Prediction | Manual input (16 features) + CSV upload; multi-model selection; epilepsy-test binary mode; feature plots; XAI attached per result |
| Training | Single (`/train`) and all-models (`/train-all`) background training with live progress polling (`/train-status`, `/train-live`) |
| Models | MLP, CNN1D, RF, SVM, Logistic Regression, KNN, Decision Tree, Naive Bayes, Stacking, Voting Ensemble (`app/model.py`, `scripts/train.py`) |
| Preprocessing | `EEGPreprocessor` — load/scale/encode/stratified split (`app/preprocess.py`) |
| XAI | Offline LLM chat server (`xai/Shared/chat_server.py`) + rule-based fallback (`app/xai.py`); domain-locked system prompt |
| APIs | `/api/predict`, `/api/xai/explain`, `/api/xai/chat`, `/api/chat`, `/health` |
| Dataset dashboard | `dashboard.py` (Streamlit) + `/dataset` Flask page with charts |
| Pre-trained models | Saved in `app/models/` (except voting ensemble, gitignored due to size) |
| Docs | `README.md`, `AGENTS.md`, methodology `.docx` files, `mermaid-diagram.png`, `dataset_graphs/` |

### ⏳ REMAINING / FUTURE WORK
1. Push this session's changes (`.gitignore`, `README.md`, `AGENTS.md`) to `main` branch on GitHub.
2. Fine-tune hyperparameters for higher accuracy on imbalanced classes.
3. Add patient-level longitudinal tracking (brain digital twin time-series).
4. Add user authentication + prediction-history persistence.
5. Expand XAI with feature-attribution visualizations (SHAP / Grad-CAM).
6. Deploy to cloud (Heroku / Render / AWS) + add CI/CD and unit/integration tests.
7. Resolve GitHub push of large binaries: `voting_ensemble.pkl` (104 MB) and GGUF models are gitignored; consider Git LFS if they must be versioned.

---

## 4. Handoff Notes for the Next Agent

1. **Read this file first.** It is the source of truth for project state.
2. The repo is **not yet pushed** to GitHub (as of this session). The immediate next step is: `git init`, add remote `https://github.com/Coding-with-Akrash/Epilepsy-Detection-and-brain-digitaltwin.git`, commit, and push to `main`.
3. Large binaries are gitignored — do NOT force-add `*.gguf`, `venv/`, `xai/Shared/bin/`, or `voting_ensemble.pkl`. Regenerate models via `/train-all` or `/train`.
4. To run locally: `python -m venv venv` → activate → `pip install -r requirements.txt` → `python app.py`. Streamlit: `streamlit run dashboard.py`.
5. Default port: 5000 (auto-finds next free port if busy). XAI chat server starts non-blocking on port 3333.
6. If retraining, ensure TensorFlow can load `app/model.py` custom loss `LabelSmoothingCrossEntropy` (registered via `custom_objects` in `load`).

---

## 5. Session Template (copy for future sessions)

```
[YYYY-MM-DDT HH:MM:SSZ] <AGENT NAME>
- Action: <what was done>
- Files: <list>
- Summary: <one-line summary>
- Status: <completed / in_progress / blocked>
- Next: <what to do next>
```

Append each new session's work to the table in section 2 and update section 3 as work progresses.
