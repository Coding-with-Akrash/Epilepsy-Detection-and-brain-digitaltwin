from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

doc = Document()

# ── Base style ──────────────────────────────────────────────────────────
style = doc.styles["Normal"]
style.font.name = "Calibri"
style.font.size = Pt(11)

def set_cell_shading(cell, color):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), color)
    tcPr.append(shd)

def add_heading(text, level=1):
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.color.rgb = RGBColor(0x1F, 0x3B, 0x5C)
    return h

def add_para(text, bold=False, italic=False, size=11, align=None, space_after=6):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = bold
    run.italic = italic
    run.font.size = Pt(size)
    if align:
        p.alignment = align
    p.paragraph_format.space_after = Pt(space_after)
    return p

def add_bullet(text, level=0):
    p = doc.add_paragraph(style="List Bullet" if level == 0 else "List Bullet 2")
    run = p.add_run(text)
    run.font.size = Pt(11)
    p.paragraph_format.space_after = Pt(3)
    return p

def add_numbered(text):
    p = doc.add_paragraph(style="List Number")
    run = p.add_run(text)
    run.font.size = Pt(11)
    p.paragraph_format.space_after = Pt(3)
    return p

def add_table(headers, rows, widths=None):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr_cells = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr_cells[i].text = h
        set_cell_shading(hdr_cells[i], "D9E2F3")
        for p in hdr_cells[i].paragraphs:
            for r in p.runs:
                r.bold = True
                r.font.size = Pt(10)
    for row in rows:
        cells = table.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = str(val)
            for p in cells[i].paragraphs:
                for r in p.runs:
                    r.font.size = Pt(10)
    if widths:
        for i, w in enumerate(widths):
            for row in table.rows:
                row.cells[i].width = Inches(w)
    doc.add_paragraph()
    return table

# ── Title ───────────────────────────────────────────────────────────────
title = doc.add_heading("Methodology: EEG-Based Epilepsy Detection System", level=0)
for run in title.runs:
    run.font.color.rgb = RGBColor(0x1F, 0x3B, 0x5C)
title.alignment = WD_ALIGN_PARAGRAPH.CENTER

sub = add_para("Comprehensive Model, Training, and Working Methodology for Research Publication",
               bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=12)

# ── 1. Introduction ─────────────────────────────────────────────────────
add_heading("1. Introduction", 1)
add_para("This section presents the complete methodology of the EEG-based epilepsy detection "
         "system developed for multi-class seizure classification. The system processes "
         "electroencephalogram (EEG) recordings, extracts discriminative features, and classifies "
         "brain activity into normal or epileptic/seizure states using a suite of traditional "
         "machine learning and deep learning classifiers. A Flask-based web interface provides "
         "model training, prediction, and explainable AI (XAI) capabilities.")

# ── 2. Dataset ──────────────────────────────────────────────────────────
add_heading("2. Dataset Description", 1)
add_para("The system is trained on the BEED (Brain EEG Epilepsy Detection) dataset, stored as "
         "BEED_Data.csv. Each sample consists of 16 numerical EEG features denoted X1 through X16, "
         "capturing time-domain and frequency-domain characteristics of the recorded brain signals, "
         "together with a class label indicating the seizure/epilepsy status.")

add_table(
    ["Attribute", "Description"],
    [
        ["Dataset file", "BEED_Data.csv"],
        ["Feature set", "16 EEG features (X1–X16)"],
        ["Task type", "Multi-class classification"],
        ["Classes", "Normal / Healthy and Epilepsy / Seizure subclasses"],
        ["Input format", "CSV (manual entry or file upload)"],
        ["Preprocessing", "Standard scaling, train/validation/test split"],
    ],
    widths=[1.8, 4.7]
)

add_para("Class distribution is inspected prior to training. Where class imbalance is detected, "
         "class weights are computed inversely proportional to class frequencies and applied during "
         "model training to prevent bias toward the majority class.", italic=True)

# ── 3. Data Preprocessing ───────────────────────────────────────────────
add_heading("3. Data Preprocessing Pipeline", 1)
add_para("Raw EEG feature vectors undergo the following preprocessing steps before model training "
         "and inference:")
add_numbered("Load CSV file or parse 16 manual feature inputs (X1–X16).")
add_numbered("Validate input: ensure all 16 features are present and numeric; reject malformed records.")
add_numbered("Standardize features using StandardScaler (zero mean, unit variance) fitted on the training set.")
add_numbered("Partition data into training, validation, and test subsets (stratified by class).")
add_numbered("Persist the fitted preprocessor (scaler + class names) as preprocessor.pkl for reuse at inference time.")
add_para("The same scaler instance is applied to both training data and live inference inputs, ensuring "
         "feature-space consistency between training and deployment.")

# ── 4. Model Architectures ──────────────────────────────────────────────
add_heading("4. Model Architectures", 1)
add_para("Nine classification models are implemented and compared: five traditional machine learning "
         "classifiers, two deep learning architectures, and two ensemble methods.")

add_heading("4.1 Traditional Machine Learning Models", 2)
add_table(
    ["Model", "Description", "Key Hyperparameters"],
    [
        ["Logistic Regression", "Multinomial logistic regression for multi-class classification", "Solver: L-BFGS; multi-class: multinomial"],
        ["Support Vector Machine (SVM)", "Maximum-margin classifier with kernel transformation", "Kernel: RBF; probability estimates enabled"],
        ["K-Nearest Neighbors (KNN)", "Instance-based classifier using majority vote of k nearest neighbors", "Weights: distance; neighbors tunable"],
        ["Decision Tree", "Single tree-based classifier using recursive binary splitting", "Criterion: Gini; max depth tunable"],
        ["Random Forest", "Bagged ensemble of decorrelated decision trees", "n_estimators tunable; bootstrap sampling"],
        ["Naive Bayes", "Probabilistic classifier assuming feature independence", "Gaussian Naive Bayes"],
    ],
    widths=[1.7, 2.6, 2.2]
)

add_heading("4.2 Deep Learning Models", 2)
add_table(
    ["Model", "Architecture Details"],
    [
        ["Multi-Layer Perceptron (MLP)",
         "Fully connected feedforward neural network with ReLU activations, batch normalization, "
         "and dropout regularization between hidden layers; softmax output layer for class probabilities."],
        ["1D Convolutional Neural Network (CNN1D)",
         "Treats the 16 EEG features as a short sequence; applies 1D convolutional filters to capture "
         "local feature patterns, followed by global pooling and dense classification layers."],
    ],
    widths=[1.7, 4.8]
)

add_heading("4.3 Ensemble Models", 2)
add_table(
    ["Model", "Working Principle"],
    [
        ["Stacking Ensemble",
         "Meta-classifier trained on out-of-fold predictions of multiple base learners to combine "
         "their strengths and reduce individual model bias."],
        ["Voting Ensemble",
         "Hard/soft voting ensemble aggregating predictions from trained traditional ML models "
         "(Random Forest, SVM, etc.) via majority vote or averaged class probabilities."],
    ],
    widths=[1.7, 4.8]
)

# ── 5. Training Methodology ─────────────────────────────────────────────
add_heading("5. Training Methodology", 1)
add_para("All models are trained through a centralized training pipeline (scripts.train.train_pipeline) "
         "invoked from the Flask application. Training may be launched for a single model or for all "
         "models sequentially, with an optional voting ensemble trained afterward from the traditional "
         "ML models.")

add_heading("5.1 Training Configuration", 2)
add_table(
    ["Hyperparameter", "Value / Range"],
    [
        ["Epochs (deep models)", "200 (configurable via UI)"],
        ["Batch size", "32 (configurable via UI)"],
        ["Learning rate", "0.001 (configurable via UI)"],
        ["Optimizer", "Adam (deep learning models)"],
        ["Loss function", "Categorical cross-entropy"],
        ["Class weighting", "Enabled (inverse class frequency)"],
        ["Early stopping", "Monitored on validation loss"],
        ["Train/validation/test split", "Stratified random split"],
    ],
    widths=[2.4, 4.1]
)

add_heading("5.2 Training Procedure", 2)
add_numbered("Load BEED_Data.csv and apply the preprocessing pipeline (scaling + stratified split).")
add_numbered("Initialize the selected model architecture with the configured hyperparameters.")
add_numbered("Fit the model on the training set; validate on the held-out validation set each epoch.")
add_numbered("Apply class weights to address imbalance during loss computation.")
add_numbered("Save model artifacts: deep models as .h5, traditional models as .pkl, ensemble as .pkl.")
add_numbered("Persist evaluation metrics (accuracy, loss, classification report, confusion matrix) as JSON.")
add_numbered("Reload the preprocessor and trained model for inference in the Flask application.")

add_para("Training progress is tracked live through a training status tracker (epochs completed, "
         "current model, accuracy, logs) exposed via a /train-status endpoint for frontend polling.")

# ── 6. Working of Models / Inference ────────────────────────────────────
add_heading("6. Working of Models and Inference Pipeline", 1)
add_para("At inference time, a user submits EEG features either through manual entry of X1–X16 or by "
         "uploading a CSV file. The system processes the input and generates predictions as follows:")

add_numbered("Input acquisition: 16 EEG features (X1–X16) collected manually or from CSV upload.")
add_numbered("Preprocessing: the fitted scaler transforms the raw feature vector to standardized space.")
add_numbered("Model selection: one or more trained models are chosen from the available model registry.")
add_numbered("Prediction: each model outputs class probabilities and a predicted class label.")
add_numbered("Post-processing: confidence is computed as the maximum class probability; results are "
         "packaged with class names, colors, and source metadata.")
add_numbered("Explainability: XAI explanations are generated for each prediction (see Section 8).")
add_numbered("Visualization: feature bar charts and class-prediction plots are rendered for review.")

add_para("Two prediction modes are supported: (a) standard multi-class classification across all EEG "
         "classes, and (b) binary epilepsy test mode collapsing outputs into Healthy vs. Epilepsy "
         "detected. In epilepsy test mode, the probability of epilepsy is computed as 1 − P(healthy).")

# ── 7. Evaluation Metrics ───────────────────────────────────────────────
add_heading("7. Evaluation Methodology", 1)
add_para("Model performance is assessed on an independent test set never seen during training. The "
         "following metrics are reported for each model:")

add_table(
    ["Metric", "Definition"],
    [
        ["Accuracy", "Proportion of correctly classified test samples"],
        ["Loss", "Categorical cross-entropy on the test set (deep models)"],
        ["Precision", "True positives / (true positives + false positives) per class"],
        ["Recall (Sensitivity)", "True positives / (true positives + false negatives) per class"],
        ["F1-Score", "Harmonic mean of precision and recall per class"],
        ["Confusion Matrix", "Matrix of predicted vs. true class counts"],
        ["Classification Report", "Per-class precision, recall, F1, and support"],
    ],
    widths=[2.2, 4.3]
)

add_para("Models are ranked by test accuracy. The best-performing model is highlighted in the "
         "comparison interface. Macro-averaged and weighted-averaged scores are computed for "
         "multi-class summary.")

# ── 8. Explainable AI (XAI) ─────────────────────────────────────────────
add_heading("8. Explainable AI (XAI) Integration", 1)
add_para("Each prediction is accompanied by an explainable AI module that provides domain-specific "
         "interpretation without offering medical diagnosis. The XAI component explains the predicted "
         "class, confidence score, class probability distribution, and the 16 input feature values "
         "(X1–X16) used by the model. An offline chat server (Ollama-backed with a local fallback "
         "responder) answers user queries restricted to the EEG seizure-detection context and advises "
         "confirmation by a qualified neurologist.")

# ── 9. Experimental Setup ───────────────────────────────────────────────
add_heading("9. Experimental Setup", 1)
add_table(
    ["Component", "Specification"],
    [
        ["Application framework", "Flask (Python)"],
        ["ML library", "scikit-learn (traditional models)"],
        ["Deep learning", "TensorFlow / Keras (MLP, CNN1D)"],
        ["Data handling", "pandas, NumPy"],
        ["Visualization", "Matplotlib, Seaborn"],
        ["Feature count", "16 EEG features (X1–X16)"],
        ["Interface", "Web-based (HTML templates, static assets)"],
        ["Model persistence", "Pickle (.pkl) and HDF5 (.h5)"],
    ],
    widths=[2.2, 4.3]
)

# ── 10. Summary of Workflow ─────────────────────────────────────────────
add_heading("10. End-to-End Workflow Summary", 1)
add_para("The complete methodology follows this sequence:")
workflow = [
    "Dataset collection (BEED_Data.csv) with 16 EEG features and class labels.",
    "Preprocessing: scaling, stratification, train/validation/test split.",
    "Model training across 9 candidate architectures with class weighting.",
    "Model persistence and metric logging (accuracy, loss, confusion matrix).",
    "Model comparison and selection of the best-performing classifier.",
    "Live inference via manual input or CSV upload with preprocessing.",
    "Prediction output: class label, confidence, probabilities, and XAI explanation.",
    "Clinical disclaimer: results are automated outputs, not medical diagnoses.",
]
for i, step in enumerate(workflow, 1):
    p = doc.add_paragraph()
    run = p.add_run(f"{i}. ")
    run.bold = True
    run.font.size = Pt(11)
    run2 = p.add_run(step)
    run2.font.size = Pt(11)
    p.paragraph_format.space_after = Pt(3)

# ── Footer ──────────────────────────────────────────────────────────────
doc.add_paragraph()
p = doc.add_paragraph()
run = p.add_run("End of Methodology Section")
run.italic = True
run.font.size = Pt(10)
p.alignment = WD_ALIGN_PARAGRAPH.CENTER

out_path = "D:\\fyp demo\\Methodology_EEG_Epilepsy_Detection.docx"
doc.save(out_path)
print(f"Saved: {out_path}")
