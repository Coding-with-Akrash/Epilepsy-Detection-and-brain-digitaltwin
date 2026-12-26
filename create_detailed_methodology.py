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

def add_equation(text, label=None, center=True):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.font.name = "Cambria Math"
    run.font.size = Pt(12)
    run.italic = True
    if center:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(2)
    if label:
        p2 = doc.add_paragraph()
        r2 = p2.add_run(label)
        r2.font.size = Pt(9)
        r2.italic = True
        p2.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        p2.paragraph_format.space_after = Pt(8)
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
title = doc.add_heading("Detailed Theoretical Methodology: Models, Training, and Working of EEG-Based Epilepsy Detection", level=0)
for run in title.runs:
    run.font.color.rgb = RGBColor(0x1F, 0x3B, 0x5C)
title.alignment = WD_ALIGN_PARAGRAPH.CENTER

sub = add_para("Complete mathematical formulation, training algorithms, and working mechanism for research publication",
               bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=12)

# ── 1. Problem Definition ───────────────────────────────────────────────
add_heading("1. Problem Definition", 1)
add_para("The task is multi-class classification of EEG recordings into seizure/epilepsy categories. "
         "Let the dataset consist of N samples, where each sample i is represented by a feature vector "
         "x_i \u2208 R^d with d = 16 EEG features (X1\u2026X16) and a class label y_i \u2208 {0, 1, ..., K-1}, "
         "where K = 4 classes: Healthy, Generalized Seizure, Focal Seizure, and Seizure Event.")
add_para("The goal is to learn a mapping f: R^d \u2192 {0, 1, ..., K-1} that predicts the class label "
         "for an unseen EEG feature vector.")

add_equation("x_i = [x_{i1}, x_{i2}, \\ldots, x_{id}]^T, \\quad d = 16",
             label="(1.1)")
add_equation("y_i \\in \\{0, 1, 2, 3\\}, \\quad \\text{(0: Healthy, 1: Generalized, 2: Focal, 3: Seizure Event)}",
             label="(1.2)")

# ── 2. Data Preprocessing ───────────────────────────────────────────────
add_heading("2. Data Preprocessing Pipeline", 1)
add_para("Raw EEG features undergo standardization, label encoding, and stratified splitting before training.")

add_heading("2.1 Feature Standardization (StandardScaler)", 2)
add_para("Each feature is standardized to zero mean and unit variance using statistics computed on the "
         "training set only, to prevent data leakage.")
add_equation("\\mu_j = \\frac{1}{N_{train}} \\sum_{i=1}^{N_{train}} x_{ij}, \\quad j = 1, \\ldots, d",
             label="(2.1)")
add_equation("\\sigma_j = \\sqrt{\\frac{1}{N_{train}} \\sum_{i=1}^{N_{train}} (x_{ij} - \\mu_j)^2}",
             label="(2.2)")
add_equation("x'_{ij} = \\frac{x_{ij} - \\mu_j}{\\sigma_j + \\epsilon}, \\quad \\epsilon \\approx 10^{-7}",
             label="(2.3)")

add_heading("2.2 Label Encoding", 2)
add_para("Class labels are encoded as integers y_i \\in {0, 1, 2, 3} using LabelEncoder. For deep learning "
         "models, labels are one-hot encoded:")
add_equation("\\mathbf{y}_i = [y_{i0}, y_{i1}, y_{i2}, y_{i3}]^T, \\quad y_{ik} = \\begin{cases} 1 & \\text{if } y_i = k \\\\ 0 & \\text{otherwise} \\end{cases}",
             label="(2.4)")

add_heading("2.3 Stratified Train/Validation/Test Split", 2)
add_para("Data is split preserving class proportions: 70% training, 15% validation, 15% testing. "
         "First, test is split off; then the remaining is split into train and validation with relative "
         "validation size val_size / (1 - test_size).")
add_equation("N_{train} : N_{val} : N_{test} = 0.70 : 0.15 : 0.15", label="(2.5)")

# ── 3. Class Weighting ──────────────────────────────────────────────────
add_heading("3. Class Weighting for Imbalanced Data", 1)
add_para("To handle class imbalance, balanced class weights are computed inversely proportional to class "
         "frequencies (compute_class_weight with \"balanced\" strategy):")
add_equation("w_k = \\frac{N_{total}}{K \\cdot N_k}, \\quad k = 1, \\ldots, K",
             label="(3.1)")
add_para("where N_k is the number of samples in class k and N_total is the total number of training samples. "
         "These weights are applied as sample weights during traditional ML fitting and as class_weight "
         "during Keras model.fit.")

# ── 4. Traditional Machine Learning Models ──────────────────────────────
add_heading("4. Traditional Machine Learning Models", 1)
add_para("Six traditional classifiers are implemented using scikit-learn. Each is trained with class "
         "weighting where supported (KNN and Naive Bayes do not support sample_weight and are fit without it).")

add_heading("4.1 Multinomial Logistic Regression (L-BFGS)", 2)
add_para("Models class probabilities using the softmax function over linear scores:")
add_equation("P(y = k \\mid \\mathbf{x}) = \\frac{e^{\\mathbf{w}_k^T \\mathbf{x} + b_k}}{\\sum_{j=1}^{K} e^{\\mathbf{w}_j^T \\mathbf{x} + b_j}}",
             label="(4.1)")
add_para("The model minimizes the regularized negative log-likelihood (cross-entropy) loss:")
add_equation("\\mathcal{L}_{LR} = -\\frac{1}{N} \\sum_{i=1}^{N} \\sum_{k=1}^{K} y_{ik} \\log P(y_i = k \\mid \\mathbf{x}_i) + \\frac{\\lambda}{2} \\sum_{k=1}^{K} \\|\\mathbf{w}_k\\|_2^2",
             label="(4.2)")
add_para("Optimized using the L-BFGS solver with multinomial multi-class strategy, C = 10.0 "
         "(inverse regularization strength), max_iter = 5000.")

add_heading("4.2 Support Vector Machine (RBF Kernel, Soft Margin)", 2)
add_para("SVM finds a maximum-margin hyperplane in a high-dimensional feature space induced by the RBF "
         "kernel. For multi-class, scikit-learn uses one-vs-one decomposition.")
add_equation("K(\\mathbf{x}_i, \\mathbf{x}_j) = \\exp\\left(-\\gamma \\|\\mathbf{x}_i - \\mathbf{x}_j\\|_2^2\\right)",
             label="(4.3)")
add_equation("\\min_{\\mathbf{w}, b, \\boldsymbol{\\xi}} \\frac{1}{2} \\|\\mathbf{w}\\|^2 + C \\sum_{i=1}^{N} \\xi_i \\quad \\text{s.t.} \\quad y_i(\\mathbf{w}^T \\phi(\\mathbf{x}_i) + b) \\geq 1 - \\xi_i, \\quad \\xi_i \\geq 0",
             label="(4.4)")
add_para("Parameters: C = 10.0 (regularization), kernel = \"rbf\", gamma = \"scale\", "
         "probability = True (enables predict_proba via Platt scaling), class_weight = \"balanced\".")

add_heading("4.3 K-Nearest Neighbors (Distance-Weighted)", 2)
add_para("KNN classifies a query point by majority vote of its k nearest neighbors, weighted by inverse "
         "distance:")
add_equation("P(y = k \\mid \\mathbf{x}) = \\frac{\\sum_{i \\in \\mathcal{N}_k(\\mathbf{x})} \\mathbb{I}(y_i = k) \\cdot w_i}{\\sum_{i \\in \\mathcal{N}_k(\\mathbf{x})} w_i}, \\quad w_i = \\frac{1}{\\text{dist}(\\mathbf{x}, \\mathbf{x}_i) + \\epsilon}",
             label="(4.5)")
add_para("Parameters: n_neighbors = 1, weights = \"distance\", metric = \"minkowski\" (p = 2, Euclidean).")

add_heading("4.4 Decision Tree (Gini Impurity)", 2)
add_para("A decision tree recursively partitions feature space by selecting the feature and threshold that "
         "minimize impurity. Gini impurity for a node t:")
add_equation("G(t) = 1 - \\sum_{k=1}^{K} p_k^2, \\quad p_k = \\frac{N_k(t)}{N(t)}",
             label="(4.6)")
add_para("The split gain is G(parent) - \\sum_{child} \\frac{N_{child}}{N_{parent}} G(child). "
         "Parameters: class_weight = \"balanced\", criterion = \"gini\".")

add_heading("4.5 Random Forest (Bagged Ensemble of Trees)", 2)
add_para("Random Forest builds B decorrelated decision trees on bootstrap samples and aggregates via "
         "majority vote (classification):")
add_equation("\\hat{y} = \\text{mode}\\left\\{ h_b(\\mathbf{x}) \\right\\}_{b=1}^{B}, \\quad h_b \\text{ trained on bootstrap sample } \\mathcal{D}_b",
             label="(4.7)")
add_para("Parameters: n_estimators = 500, bootstrap = True, oob_score = True, n_jobs = -1, "
         "class_weight = \"balanced\".")

add_heading("4.6 Gaussian Naive Bayes", 2)
add_para("Assumes features are conditionally independent given the class, each modeled as a Gaussian:")
add_equation("P(y = k \\mid \\mathbf{x}) \\propto P(y = k) \\prod_{j=1}^{d} \\mathcal{N}(x_j \\mid \\mu_{kj}, \\sigma_{kj}^2)",
             label="(4.8)")
add_equation("\\mathcal{N}(x \\mid \\mu, \\sigma^2) = \\frac{1}{\\sqrt{2\\pi\\sigma^2}} \\exp\\left(-\\frac{(x - \\mu)^2}{2\\sigma^2}\\right)",
             label="(4.9)")
add_para("Parameters: var_smoothing = 1e-9.")

# ── 5. Deep Learning Models ─────────────────────────────────────────────
add_heading("5. Deep Learning Models (MLP and CNN1D)", 1)
add_para("Two deep learning architectures are implemented in TensorFlow/Keras: a Residual Multi-Layer "
         "Perceptron (MLP) and a 1D Convolutional Neural Network (CNN1D). Both use residual connections, "
         "batch normalization, dropout, L2 regularization, Squeeze-and-Excitation (SE) attention, and "
         "label-smoothed cross-entropy loss.")

add_heading("5.1 Label-Smoothed Cross-Entropy Loss", 2)
add_para("To prevent overconfident predictions, label smoothing replaces one-hot targets with softened "
         "distributions:")
add_equation("\\tilde{y}_{ik} = y_{ik}(1 - \\alpha) + \\frac{\\alpha}{K}, \\quad \\alpha = 0.1",
             label="(5.1)")
add_equation("\\mathcal{L}_{LS} = -\\sum_{k=1}^{K} \\tilde{y}_{ik} \\log \\hat{y}_{ik}, \\quad \\hat{\\mathbf{y}}_i = \\text{softmax}(\\mathbf{z}_i)",
             label="(5.2)")
add_para("where \\hat{y}_{ik} is the predicted probability for class k and \\mathbf{z}_i are the logits.")

add_heading("5.2 Multi-Layer Perceptron (Residual MLP)", 2)
add_para("The MLP processes the 16-dimensional standardized feature vector through an initial dense "
         "projection followed by residual MLP blocks, each containing two dense layers with ReLU, batch "
         "normalization, dropout, and a skip connection, plus SE channel attention:")
add_equation("\\mathbf{x}^{(0)} = \\text{Dense}_{h_1}(\\mathbf{x}) \\xrightarrow{\\text{BN}} \\xrightarrow{\\text{ReLU}} \\xrightarrow{\\text{Dropout}}",
             label="(5.3)")
add_equation("\\mathbf{x}^{(l)} = \\text{ReLU}\\left( \\text{SE}\\left( \\text{BN}\\left( \\text{Dense}_2( \\text{Dropout}( \\text{ReLU}( \\text{BN}( \\text{Dense}_1( \\mathbf{x}^{(l-1)} ) ) ) ) ) \\right) + \\mathbf{x}^{(l-1)} \\right) \\right)",
             label="(5.4)")
add_para("Final classification head: Dense(64) \u2192 BN \u2192 Dropout \u2192 Dense(num_classes) with softmax "
         "activation. Hidden units: (256, 128, 64, 32), dropout_rate = 0.3, l2_reg = 1e-4.")

add_heading("5.3 Squeeze-and-Excitation (SE) Attention Block", 2)
add_para("SE attention adaptively recalibrates channel-wise feature responses by explicitly modelling "
         "interdependencies between channels:")
add_equation("\\mathbf{z} = \\text{GlobalAvgPool}(\\mathbf{X}), \\quad \\mathbf{s} = \\sigma\\left( \\text{Dense}_{r}\\left( \\text{ReLU}( \\text{Dense}_{C/r}(\\mathbf{z}) ) \\right) \\right), \\quad \\mathbf{X}' = \\mathbf{X} \\odot \\mathbf{s}",
             label="(5.5)")
add_para("where \\odot is element-wise multiplication, C is channel count, r = 4 is the reduction ratio, "
         "and \\sigma is the sigmoid function.")

add_heading("5.4 1D Convolutional Neural Network (Residual CNN1D)", 2)
add_para("The 16 EEG features are reshaped into a sequence of length 16 with 1 channel and processed "
         "through residual Conv1D blocks with max pooling and SE attention:")
add_equation("\\mathbf{X}^{(0)} = \\text{Reshape}_{16 \\times 1}(\\mathbf{x})",
             label="(5.6)")
add_equation("\\mathbf{X}^{(l)} = \\text{ReLU}\\left( \\text{BN}\\left( \\text{Conv1D}_2( \\text{Dropout}( \\text{ReLU}( \\text{BN}( \\text{Conv1D}_1( \\mathbf{X}^{(l-1)} ) ) ) ) ) + \\mathbf{X}^{(l-1)}_{\\text{proj}} \\right) \\right)",
             label="(5.7)")
add_para("Followed by MaxPooling1D(2), Dropout, GlobalAveragePooling1D, and dense classification head. "
         "Filters: (64, 128, 256), kernel_size = 3, dropout_rate = 0.3, l2_reg = 1e-4.")

add_heading("5.5 Batch Normalization", 2)
add_para("Batch normalization normalizes activations within a mini-batch to stabilize and accelerate "
         "training:")
add_equation("\\hat{x} = \\frac{x - \\mu_B}{\\sqrt{\\sigma_B^2 + \\epsilon}}, \\quad y = \\gamma \\hat{x} + \\beta",
             label="(5.8)")
add_para("where \\mu_B and \\sigma_B^2 are batch mean and variance, and \\gamma, \\beta are learnable parameters.")

add_heading("5.6 Dropout Regularization", 2)
add_para("Dropout randomly sets activations to zero during training with probability p to prevent overfitting:")
add_equation("\\mathbf{r} \\sim \\text{Bernoulli}(1 - p), \\quad \\mathbf{y} = \\mathbf{r} \\odot \\mathbf{x} / (1 - p)",
             label="(5.9)")

add_heading("5.7 L2 Weight Regularization", 2)
add_para("L2 regularization penalizes large weights, added to the loss:")
add_equation("\\mathcal{L}_{total} = \\mathcal{L}_{LS} + \\lambda \\sum_{w \\in \\mathcal{W}} w^2, \\quad \\lambda = 10^{-4}",
             label="(5.10)")

# ── 6. Training Algorithm ───────────────────────────────────────────────
add_heading("6. Training Algorithm", 1)
add_para("The end-to-end training pipeline (train_pipeline in scripts/train.py) executes the following steps:")

add_heading("6.1 Training Loop for Deep Learning Models", 2)
add_para("Deep models (MLP, CNN1D) are trained via mini-batch stochastic gradient descent using the Adam "
         "optimizer for up to 200 epochs with early stopping.")

add_equation("\\mathbf{\\theta}_{t+1} = \\mathbf{\\theta}_t - \\eta \\cdot \\hat{\\mathbf{m}}_t / (\\sqrt{\\hat{\\mathbf{v}}_t} + \\epsilon)",
             label="(6.1)")
add_para("where \\eta = 0.001 is the learning rate, and Adam maintains running estimates of gradient "
         "mean (\\mathbf{m}) and variance (\\mathbf{v}) with bias correction.")

add_equation("\\mathcal{L}_{batch} = \\frac{1}{B} \\sum_{i \\in \\mathcal{B}} \\mathcal{L}_{LS}(\\tilde{\\mathbf{y}}_i, \\hat{\\mathbf{y}}_i) + \\text{regularization}",
             label="(6.2)")

add_bullet("Epochs: 200 (configurable), Batch size: 32 (configurable)")
add_bullet("Optimizer: Adam with learning_rate = 0.001")
add_bullet("Loss: LabelSmoothingCrossEntropy (label_smoothing = 0.1)")
add_bullet("Metrics: accuracy")
add_bullet("Class weights: applied via class_weight dictionary in model.fit")

add_heading("6.2 Training Callbacks", 2)
add_bullet("EarlyStopping: monitor = val_loss, patience = 30, restore_best_weights = True")
add_bullet("ReduceLROnPlateau: monitor = val_loss, factor = 0.3, patience = 10, min_lr = 1e-6")
add_bullet("ModelCheckpoint: monitor = val_accuracy, save_best_only = True")

add_heading("6.3 Traditional ML Training", 2)
add_para("Traditional models are fit directly on the full scaled training set with sample weights derived "
         "from class weights (except KNN and Naive Bayes which do not support sample_weight):")
add_equation("\\min_{\\mathbf{\\theta}} \\sum_{i=1}^{N_{train}} w_{y_i} \\cdot \\ell(f_{\\mathbf{\\theta}}(\\mathbf{x}_i), y_i)",
             label="(6.3)")

# ── 7. Ensemble Models ──────────────────────────────────────────────────
add_heading("7. Ensemble Models", 1)
add_heading("7.1 Soft Voting Ensemble", 2)
add_para("The voting ensemble aggregates class probabilities from multiple trained traditional ML models "
         "using soft voting (averaging predicted probabilities):")
add_equation("P_{ens}(y = k \\mid \\mathbf{x}) = \\frac{1}{M} \\sum_{m=1}^{M} P_m(y = k \\mid \\mathbf{x}), \\quad \\hat{y} = \\arg\\max_k P_{ens}(y = k \\mid \\mathbf{x})",
             label="(7.1)")
add_para("where M is the number of base models (Random Forest, SVM, Logistic Regression, etc.) and "
         "voting = \"soft\".")

add_heading("7.2 Stacking Ensemble", 2)
add_para("Stacking uses out-of-fold predictions from base models as input features to a meta-learner "
         "(Logistic Regression) trained via K-fold cross-validation (cv = 5):")
add_equation("Z_{ij} = P_{base_j}(y = k \\mid \\mathbf{x}_i) \\text{ (out-of-fold)}, \\quad \\hat{y} = \\text{MetaLearner}(\\mathbf{Z}_i)",
             label="(7.2)")
add_para("The meta-learner learns to weight base model predictions optimally.")

# ── 8. Working of Models / Inference ────────────────────────────────────
add_heading("8. Working of Models and Inference Pipeline", 1)
add_para("At inference time, the system loads the saved preprocessor (scaler + label encoder) and the "
         "trained model, then performs the following steps:")

add_numbered("Input Acquisition: Collect 16 EEG features (X1\u2026X16) via manual entry or CSV upload.")
add_numbered("Standardization: Transform raw features using the fitted StandardScaler: x' = (x - \\mu) / \\sigma.")
add_numbered("Model Forward Pass: Compute class probabilities \\hat{\\mathbf{y}} = \\text{softmax}(\\mathbf{z}) (DL) or predict_proba (traditional ML).")
add_numbered("Prediction: Select predicted class \\hat{y} = \\arg\\max_k \\hat{y}_k.")
add_numbered("Confidence: Confidence = max_k \\hat{y}_k \\times 100\\%.")
add_numbered("Epilepsy Test Mode (binary): P(Epilepsy) = 1 - P(Healthy); \\hat{y} = 1 if P(Epilepsy) > P(Healthy).")
add_numbered("Explainability: XAI module explains class, confidence, probabilities, and feature values (X1\u2026X16).")
add_numbered("Visualization: Feature bar chart and class prediction plot are generated for review.")

# ── 9. Evaluation Metrics ───────────────────────────────────────────────
add_heading("9. Evaluation Methodology and Metrics", 1)
add_para("Performance is computed on the held-out test set. For each class k, define TP_k, FP_k, FN_k, TN_k:")
add_equation("\\text{Accuracy} = \\frac{\\sum_{k} TP_k}{N_{test}}",
             label="(9.1)")
add_equation("\\text{Precision}_k = \\frac{TP_k}{TP_k + FP_k}, \\quad \\text{Recall}_k = \\frac{TP_k}{TP_k + FN_k}",
             label="(9.2)")
add_equation("\\text{F1}_k = 2 \\cdot \\frac{\\text{Precision}_k \\cdot \\text{Recall}_k}{\\text{Precision}_k + \\text{Recall}_k}",
             label="(9.3)")
add_equation("\\text{Macro-F1} = \\frac{1}{K} \\sum_{k=1}^{K} \\text{F1}_k, \\quad \\text{Weighted-F1} = \\sum_{k=1}^{K} \\frac{N_k}{N} \\text{F1}_k",
             label="(9.4)")
add_para("A confusion matrix C \\in R^{K \\times K} records predicted vs. true class counts, and a "
         "classification report provides per-class precision, recall, F1, and support. Models are ranked "
         "by test accuracy.")

# ── 10. Experimental Setup ──────────────────────────────────────────────
add_heading("10. Experimental Setup", 1)
add_table(
    ["Component", "Specification"],
    [
        ["Application framework", "Flask (Python)"],
        ["Traditional ML library", "scikit-learn"],
        ["Deep learning framework", "TensorFlow / Keras"],
        ["Data handling", "pandas, NumPy"],
        ["Feature count", "16 EEG features (X1\u2026X16)"],
        ["Classes", "4 (Healthy, Generalized Seizure, Focal Seizure, Seizure Event)"],
        ["Train/Val/Test split", "70% / 15% / 15% (stratified)"],
        ["Deep learning epochs", "200 (configurable)"],
        ["Batch size", "32 (configurable)"],
        ["Learning rate", "0.001 (Adam)"],
        ["Label smoothing", "0.1"],
        ["L2 regularization", "1e-4"],
        ["Dropout rate", "0.3"],
        ["Early stopping patience", "30 (val_loss)"],
        ["LR reduction patience", "10 (factor 0.3, min_lr 1e-6)"],
        ["Class weighting", "Balanced (inverse frequency)"],
        ["Model persistence", "Pickle (.pkl) for ML, HDF5 (.h5) for DL"],
    ],
    widths=[2.6, 4.0]
)

# ── 11. Complexity Analysis ─────────────────────────────────────────────
add_heading("11. Computational Complexity", 1)
add_table(
    ["Model", "Training Complexity", "Inference Complexity"],
    [
        ["Logistic Regression", "O(N \\cdot d \\cdot K \\cdot I)", "O(d \\cdot K)"],
        ["SVM (RBF)", "O(N^2 \\cdot d) to O(N^3 \\cdot d)", "O(N_{SV} \\cdot d)"],
        ["KNN", "O(1) (lazy)", "O(N \\cdot d)"],
        ["Decision Tree", "O(N \\cdot d \\cdot \\log N)", "O(d \\cdot \\text{depth})"],
        ["Random Forest", "O(B \\cdot N \\cdot d \\cdot \\log N)", "O(B \\cdot d \\cdot \\text{depth})"],
        ["Naive Bayes", "O(N \\cdot d)", "O(d \\cdot K)"],
        ["MLP", "O(E \\cdot N \\cdot d \\cdot h)", "O(d \\cdot h + h \\cdot K)"],
        ["CNN1D", "O(E \\cdot N \\cdot L \\cdot F \\cdot K_s)", "O(L \\cdot F \\cdot K_s)"],
    ],
    widths=[1.8, 2.4, 2.4]
)
add_para("N = number of training samples, d = feature dimension (16), K = number of classes (4), "
         "I = iterations, B = number of trees, E = epochs, h = hidden units, L = sequence length "
         "(16), F = filters, K_s = kernel size.")

# ── 12. End-to-End Workflow Summary ─────────────────────────────────────
add_heading("12. End-to-End Training and Working Workflow", 1)
workflow = [
    "Load BEED_Data.csv containing 16 EEG features (X1\u2026X16) and class labels.",
    "Fit StandardScaler and LabelEncoder on the full dataset; standardize features and encode labels.",
    "Stratified split into train (70%), validation (15%), test (15%).",
    "Compute balanced class weights from training label distribution.",
    "Initialize model architecture (MLP, CNN1D, or traditional ML) with hyperparameters.",
    "Train: DL models via Keras fit with Adam, label-smoothing loss, class weights, and callbacks; "
    "traditional ML via sklearn fit with sample weights.",
    "Apply EarlyStopping (restore best weights), ReduceLROnPlateau, and ModelCheckpoint during DL training.",
    "Save trained model (HDF5 for DL, Pickle for ML) and fitted preprocessor to disk.",
    "Evaluate on test set: compute accuracy, loss, classification report, and confusion matrix.",
    "Persist metrics as JSON for model comparison and visualization.",
    "Optionally train Voting/Stacking ensembles from trained traditional ML models.",
    "At inference, load preprocessor + model, standardize input, forward-pass, predict class and confidence.",
    "Generate XAI explanation and visualization for the prediction.",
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
run = p.add_run("End of Detailed Theoretical Methodology")
run.italic = True
run.font.size = Pt(10)
p.alignment = WD_ALIGN_PARAGRAPH.CENTER

out_path = "D:\\fyp demo\\Methodology_Detailed_EEG_Epilepsy.docx"
doc.save(out_path)
print(f"Saved: {out_path}")
