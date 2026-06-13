import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection  import train_test_split
from sklearn.preprocessing    import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.compose          import ColumnTransformer
from sklearn.pipeline         import Pipeline
from sklearn.impute            import SimpleImputer
from sklearn.tree             import DecisionTreeClassifier
from sklearn.naive_bayes      import GaussianNB
from sklearn.linear_model     import LogisticRegression
from sklearn.metrics          import (accuracy_score, precision_score,
                                      recall_score, f1_score,
                                      confusion_matrix, ConfusionMatrixDisplay)

DATA_SOURCE       = r"C:\Users\USER\Desktop\Cluster\ML\ML-MID\heart.csv"
CONTINUOUS_COLS   = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
CATEGORICAL_COLS  = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'thal']
RANKED_COLS       = ['slope', 'ca']


def convert_to_dense(matrix):
    if hasattr(matrix, "toarray"):
        return matrix.toarray()
    return matrix


def load_and_preprocess_data(data_path):

    if not os.path.exists(data_path):
        print("File not found:", data_path)
        return None

    frame = pd.read_csv(data_path)
    print("Dataset loaded successfully")
    print("Shape:", frame.shape)

    absent = frame.isnull().sum()
    if absent.any():
        print("Missing values found:")
        print(absent[absent > 0])
    else:
        print("No missing values found")

    print("\nOutlier handling (IQR method):")
    for attribute in CONTINUOUS_COLS:
        if attribute in frame.columns:
            q1_val  = frame[attribute].quantile(0.25)
            q3_val  = frame[attribute].quantile(0.75)
            iqr_val = q3_val - q1_val
            low_bound  = q1_val - 1.5 * iqr_val
            high_bound = q3_val + 1.5 * iqr_val
            original   = frame[attribute].copy()
            frame[attribute] = np.clip(frame[attribute], low_bound, high_bound)
            num_capped = (original != frame[attribute]).sum()
            print(f"  {attribute}: bounds=[{low_bound:.1f}, {high_bound:.1f}]  rows capped: {num_capped}")

    features = frame.drop('target', axis=1)
    labels   = frame['target']

    cont_cols = [c for c in CONTINUOUS_COLS  if c in features.columns]
    cat_cols  = [c for c in CATEGORICAL_COLS if c in features.columns]
    rank_cols = [c for c in RANKED_COLS      if c in features.columns]

    cont_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler',  StandardScaler())
    ])

    cat_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot',  OneHotEncoder(
            handle_unknown='ignore',
            drop=None,
            sparse_output=False
        ))
    ])

    rank_pipe = Pipeline([
        ('imputer',  SimpleImputer(strategy='most_frequent')),
        ('ordinal',  OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
    ])

    transformer = ColumnTransformer([
        ('cont', cont_pipe, cont_cols),
        ('cat',  cat_pipe,  cat_cols),
        ('rank', rank_pipe, rank_cols),
    ])

    feats_train, feats_test, lbls_train, lbls_test = train_test_split(
        features, labels, test_size=0.30, random_state=42, stratify=labels
    )

    feats_train = transformer.fit_transform(feats_train)
    feats_test  = transformer.transform(feats_test)

    print(f"\nTraining samples: {feats_train.shape[0]}")
    print(f"Testing samples:  {feats_test.shape[0]}")
    print(f"Total features after encoding: {feats_train.shape[1]}")

    return feats_train, feats_test, lbls_train, lbls_test, transformer


def train_models(feats_train, lbls_train):

    print("\nTraining models...")

    tree_clf = DecisionTreeClassifier(random_state=42, max_depth=5)
    tree_clf.fit(feats_train, lbls_train)
    print("Decision Tree trained")

    bayes_clf = GaussianNB()
    bayes_clf.fit(convert_to_dense(feats_train), lbls_train)
    print("Naive Bayes trained")

    logit_clf = LogisticRegression(random_state=42, max_iter=1000)
    logit_clf.fit(feats_train, lbls_train)
    print("Logistic Regression trained")

    return tree_clf, bayes_clf, logit_clf


def evaluate_models(trained_models, feats_test, lbls_test, transformer):

    tree_clf, bayes_clf, logit_clf = trained_models

    clf_inputs = {
        "Decision Tree":       (tree_clf,  feats_test),
        "Naive Bayes":         (bayes_clf, convert_to_dense(feats_test)),
        "Logistic Regression": (logit_clf, feats_test)
    }

    print("\nModel Results (30% test set):")

    score_table  = {}
    pred_storage = {}

    for clf_name, (clf, X_in) in clf_inputs.items():
        y_hat = clf.predict(X_in)
        pred_storage[clf_name] = y_hat

        acc_val  = accuracy_score(lbls_test, y_hat)
        prec_val = precision_score(lbls_test, y_hat, average='macro', zero_division=0)
        rec_val  = recall_score(lbls_test, y_hat,    average='macro', zero_division=0)
        f1_val   = f1_score(lbls_test, y_hat,        average='macro', zero_division=0)

        score_table[clf_name] = {"Accuracy": acc_val, "Precision": prec_val, "Recall": rec_val, "F1-Score": f1_val}

        print(f"\n{clf_name}")
        print(f"  Accuracy  : {acc_val:.4f}")
        print(f"  Precision : {prec_val:.4f}")
        print(f"  Recall    : {rec_val:.4f}")
        print(f"  F1-Score  : {f1_val:.4f}")

    top_clf = max(score_table, key=lambda k: score_table[k]["Accuracy"])
    print("\nBest model:", top_clf, f"({score_table[top_clf]['Accuracy']*100:.2f}%)")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for idx, (clf_name, (clf, X_in)) in enumerate(clf_inputs.items()):
        cm_vals = confusion_matrix(lbls_test, pred_storage[clf_name])
        ConfusionMatrixDisplay(cm_vals, display_labels=["No Disease", "Disease"]).plot(
            ax=axes[idx], cmap='Blues', colorbar=False)
        axes[idx].set_title(clf_name)
    plt.tight_layout()
    plt.savefig("confusion_matrices.png", dpi=150)
    print("\nSaved confusion_matrices.png")

    metric_keys = ["Accuracy", "Precision", "Recall", "F1-Score"]
    positions, bar_w = np.arange(len(metric_keys)), 0.25
    palette = ['steelblue', 'tomato', 'mediumseagreen']

    fig2, chart_ax = plt.subplots(figsize=(10, 5))
    for idx, (clf_name, hue) in enumerate(zip(score_table, palette)):
        metric_vals = [score_table[clf_name][m] for m in metric_keys]
        bar_grp = chart_ax.bar(positions + idx * bar_w, metric_vals, bar_w, label=clf_name, color=hue)
        for bar, val in zip(bar_grp, metric_vals):
            chart_ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.01,
                    f"{val:.2f}", ha='center', fontsize=8)
    chart_ax.set_xticks(positions + bar_w)
    chart_ax.set_xticklabels(metric_keys)
    chart_ax.set_ylim(0, 1.15)
    chart_ax.set_title("Model Comparison")
    chart_ax.legend()
    chart_ax.grid(axis='y', linestyle='--', alpha=0.4)
    plt.tight_layout()
    plt.savefig("model_comparison.png", dpi=150)
    print("Saved model_comparison.png")

    col_labels = transformer.get_feature_names_out()
    tree_importance = pd.Series(tree_clf.feature_importances_, index=col_labels).sort_values(ascending=False)
    logit_importance = pd.Series(np.abs(logit_clf.coef_).max(axis=0), index=col_labels).sort_values(ascending=False)

    print("\nDecision Tree - Top 5 Features:")
    print(tree_importance.head(5).to_string())

    print("\nLogistic Regression - Top 5 Features:")
    print(logit_importance.head(5).to_string())

    fig3, (panel1, panel2) = plt.subplots(1, 2, figsize=(14, 5))
    tree_importance.head(10).plot(kind='barh', ax=panel1, color='steelblue')
    panel1.set_title("Decision Tree - Feature Importance")
    panel1.invert_yaxis()
    logit_importance.head(10).plot(kind='barh', ax=panel2, color='mediumseagreen')
    panel2.set_title("Logistic Regression - Feature Importance")
    panel2.invert_yaxis()
    plt.tight_layout()
    plt.savefig("feature_importances.png", dpi=150)
    print("Saved feature_importances.png")

    return score_table


INPUT_SCHEMA = [
    ("Age (years)",                                     'age',      int,   "e.g. 55"),
    ("Sex",                                             'sex',      int,   "1=Male 0=Female"),
    ("Chest Pain Type",                                 'cp',       int,   "0=typical 1=atypical 2=non-anginal 3=asymptomatic"),
    ("Resting Blood Pressure (mm Hg)",                  'trestbps', int,   "e.g. 130"),
    ("Serum Cholesterol (mg/dl)",                       'chol',     int,   "e.g. 250"),
    ("Fasting Blood Sugar > 120 mg/dl",                 'fbs',      int,   "1=Yes 0=No"),
    ("Resting ECG Results",                             'restecg',  int,   "0 / 1 / 2"),
    ("Maximum Heart Rate Achieved",                     'thalach',  int,   "e.g. 150"),
    ("Exercise Induced Angina",                         'exang',    int,   "1=Yes 0=No"),
    ("ST Depression (oldpeak)",                         'oldpeak',  float, "e.g. 1.5"),
    ("Slope of Peak Exercise ST Segment",               'slope',    int,   "0=upsloping 1=flat 2=downsloping"),
    ("Number of Major Vessels (fluoroscopy)",           'ca',       int,   "0 / 1 / 2 / 3 / 4"),
    ("Thalassemia",                                     'thal',     int,   "1=normal 2=fixed defect 3=reversable defect"),
]


def collect_patient_data():
    print("\nEnter patient details:")
    record = {}
    for prompt_label, field_key, data_type, hint_txt in INPUT_SCHEMA:
        while True:
            try:
                raw_input = input(f"  {prompt_label} [{hint_txt}]: ").strip()
                record[field_key] = data_type(raw_input)
                break
            except ValueError:
                print(f"  Invalid input. Please enter a valid {data_type.__name__}.")
    return record


def predict_new_patient(patient_record, trained_models, transformer):

    tree_clf, bayes_clf, logit_clf = trained_models
    input_frame = pd.DataFrame([patient_record])

    try:
        X_new = transformer.transform(input_frame)
    except Exception as err:
        print("Error during preprocessing:", err)
        return

    clf_inputs = {
        "Decision Tree":       (tree_clf,  X_new),
        "Naive Bayes":         (bayes_clf, convert_to_dense(X_new)),
        "Logistic Regression": (logit_clf, X_new)
    }

    print("\nPrediction Results:")

    ballot = []
    for clf_name, (clf, X_in) in clf_inputs.items():
        outcome   = clf.predict(X_in)[0]
        conf_vals = clf.predict_proba(X_in)[0]
        ballot.append(outcome)

        verdict = "Yes - Heart Disease" if outcome == 1 else "No - No Heart Disease"
        print(f"\n  {clf_name}")
        print(f"    Prediction  : {verdict}")
        print(f"    Confidence  : {conf_vals[outcome]*100:.2f}%")
        print(f"    P(Disease)  : {conf_vals[1]*100:.2f}%")

    if sum(ballot) >= 2:
        print("\nFinal Result: Heart Disease Detected")
    else:
        print("\nFinal Result: No Heart Disease Detected")
    print(f"({sum(ballot)} out of 3 models predicted disease)")


if __name__ == "__main__":

    pipeline_output = load_and_preprocess_data(DATA_SOURCE)
    if pipeline_output is None:
        exit()

    feats_train, feats_test, lbls_train, lbls_test, transformer = pipeline_output

    trained_models = train_models(feats_train, lbls_train)
    score_table    = evaluate_models(trained_models, feats_test, lbls_test, transformer)

    print("\n--- Patient Prediction ---")

    while True:
        patient_record = collect_patient_data()
        predict_new_patient(patient_record, trained_models, transformer)

        retry = input("\nPredict another patient? (y/n): ").strip().lower()
        if retry != 'y':
            break