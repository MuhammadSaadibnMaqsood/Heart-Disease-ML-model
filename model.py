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

FILE_PATH        = r"C:\Users\USER\Desktop\Cluster\ML\ML-MID\heart.csv"
NUMERIC_FEATURES = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']

NOMINAL_FEATURES = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'thal']

ORDINAL_FEATURES = ['slope', 'ca']


def to_dense(X):
    if hasattr(X, "toarray"):
        return X.toarray()
    return X


def load_and_preprocess_data(file_path):

    if not os.path.exists(file_path):
        print("File not found:", file_path)
        return None

    df = pd.read_csv(file_path)
    print("Dataset loaded successfully")
    print("Shape:", df.shape)

    # check missing values
    missing = df.isnull().sum()
    if missing.any():
        print("Missing values found:")
        print(missing[missing > 0])
    else:
        print("No missing values found")

    print("\nOutlier handling (IQR method):")
    for col in NUMERIC_FEATURES:
        if col in df.columns:
            Q1  = df[col].quantile(0.25)
            Q3  = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR
            before = df[col].copy()
            df[col] = np.clip(df[col], lower, upper)
            changed = (before != df[col]).sum()
            print(f"  {col}: bounds=[{lower:.1f}, {upper:.1f}]  rows capped: {changed}")

    X = df.drop('target', axis=1)
    y = df['target']

    # keep only columns that exist in the file
    num_feats     = [f for f in NUMERIC_FEATURES  if f in X.columns]
    nominal_feats = [f for f in NOMINAL_FEATURES  if f in X.columns]
    ordinal_feats = [f for f in ORDINAL_FEATURES  if f in X.columns]

    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler',  StandardScaler())
    ])

    nominal_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot',  OneHotEncoder(
            handle_unknown='ignore',
            drop=None,           # do NOT drop any column
            sparse_output=False
        ))
    ])

    ordinal_pipeline = Pipeline([
        ('imputer',  SimpleImputer(strategy='most_frequent')),
        ('ordinal',  OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
    ])

    preprocessor = ColumnTransformer([
        ('num',     num_pipeline,     num_feats),
        ('nominal', nominal_pipeline, nominal_feats),
        ('ordinal', ordinal_pipeline, ordinal_feats),
    ])

    # 70/30 split with stratify to keep class balance
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )

    # fit only on training data to avoid data leakage
    X_train = preprocessor.fit_transform(X_train)
    X_test  = preprocessor.transform(X_test)

    print(f"\nTraining samples: {X_train.shape[0]}")
    print(f"Testing samples:  {X_test.shape[0]}")
    print(f"Total features after encoding: {X_train.shape[1]}")

    return X_train, X_test, y_train, y_test, preprocessor


def train_models(X_train, y_train):

    print("\nTraining models...")

    dt = DecisionTreeClassifier(random_state=42, max_depth=5)
    dt.fit(X_train, y_train)
    print("Decision Tree trained")

    nb = GaussianNB()
    nb.fit(to_dense(X_train), y_train)
    print("Naive Bayes trained")

    lr = LogisticRegression(random_state=42, max_iter=1000)
    lr.fit(X_train, y_train)
    print("Logistic Regression trained")

    return dt, nb, lr


def evaluate_models(models, X_test, y_test, preprocessor):

    dt, nb, lr = models

    model_inputs = {
        "Decision Tree":       (dt, X_test),
        "Naive Bayes":         (nb, to_dense(X_test)),
        "Logistic Regression": (lr, X_test)
    }

    print("\nModel Results (30% test set):")

    results   = {}
    all_preds = {}

    for name, (model, X_input) in model_inputs.items():
        y_pred = model.predict(X_input)
        all_preds[name] = y_pred

        acc  = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='macro', zero_division=0)
        rec  = recall_score(y_test, y_pred,    average='macro', zero_division=0)
        f1   = f1_score(y_test, y_pred,        average='macro', zero_division=0)

        results[name] = {"Accuracy": acc, "Precision": prec, "Recall": rec, "F1-Score": f1}

        print(f"\n{name}")
        print(f"  Accuracy  : {acc:.4f}")
        print(f"  Precision : {prec:.4f}")
        print(f"  Recall    : {rec:.4f}")
        print(f"  F1-Score  : {f1:.4f}")

    best = max(results, key=lambda k: results[k]["Accuracy"])
    print("\nBest model:", best, f"({results[best]['Accuracy']*100:.2f}%)")

    # confusion matrices
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for i, (name, (model, X_input)) in enumerate(model_inputs.items()):
        cm = confusion_matrix(y_test, all_preds[name])
        ConfusionMatrixDisplay(cm, display_labels=["No Disease", "Disease"]).plot(
            ax=axes[i], cmap='Blues', colorbar=False)
        axes[i].set_title(name)
    plt.tight_layout()
    plt.savefig("confusion_matrices.png", dpi=150)
    print("\nSaved confusion_matrices.png")

    # bar chart
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]
    x, width = np.arange(len(metrics)), 0.25
    colors = ['steelblue', 'tomato', 'mediumseagreen']

    fig2, ax = plt.subplots(figsize=(10, 5))
    for i, (name, color) in enumerate(zip(results, colors)):
        vals = [results[name][m] for m in metrics]
        bars = ax.bar(x + i * width, vals, width, label=name, color=color)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2,
                    b.get_height() + 0.01,
                    f"{v:.2f}", ha='center', fontsize=8)
    ax.set_xticks(x + width)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1.15)
    ax.set_title("Model Comparison")
    ax.legend()
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    plt.tight_layout()
    plt.savefig("model_comparison.png", dpi=150)
    print("Saved model_comparison.png")

    # feature importance
    feat_names = preprocessor.get_feature_names_out()
    dt_imp = pd.Series(dt.feature_importances_, index=feat_names).sort_values(ascending=False)
    lr_imp = pd.Series(np.abs(lr.coef_).max(axis=0), index=feat_names).sort_values(ascending=False)

    print("\nDecision Tree - Top 5 Features:")
    print(dt_imp.head(5).to_string())

    print("\nLogistic Regression - Top 5 Features:")
    print(lr_imp.head(5).to_string())

    fig3, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    dt_imp.head(10).plot(kind='barh', ax=ax1, color='steelblue')
    ax1.set_title("Decision Tree - Feature Importance")
    ax1.invert_yaxis()
    lr_imp.head(10).plot(kind='barh', ax=ax2, color='mediumseagreen')
    ax2.set_title("Logistic Regression - Feature Importance")
    ax2.invert_yaxis()
    plt.tight_layout()
    plt.savefig("feature_importances.png", dpi=150)
    print("Saved feature_importances.png")

    return results


FIELDS = [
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


def get_patient_input():
    print("\nEnter patient details:")
    patient = {}
    for label, col, typ, hint in FIELDS:
        while True:
            try:
                val = input(f"  {label} [{hint}]: ").strip()
                patient[col] = typ(val)
                break
            except ValueError:
                print(f"  Invalid input. Please enter a valid {typ.__name__}.")
    return patient


def predict_new_patient(patient_data, models, preprocessor):

    dt, nb, lr = models
    df_patient = pd.DataFrame([patient_data])

    try:
        X = preprocessor.transform(df_patient)
    except Exception as e:
        print("Error during preprocessing:", e)
        return

    model_inputs = {
        "Decision Tree":       (dt, X),
        "Naive Bayes":         (nb, to_dense(X)),
        "Logistic Regression": (lr, X)
    }

    print("\nPrediction Results:")

    votes = []
    for name, (model, X_input) in model_inputs.items():
        pred  = model.predict(X_input)[0]
        proba = model.predict_proba(X_input)[0]
        votes.append(pred)

        result = "Yes - Heart Disease" if pred == 1 else "No - No Heart Disease"
        print(f"\n  {name}")
        print(f"    Prediction  : {result}")
        print(f"    Confidence  : {proba[pred]*100:.2f}%")
        print(f"    P(Disease)  : {proba[1]*100:.2f}%")

    if sum(votes) >= 2:
        print("\nFinal Result: Heart Disease Detected")
    else:
        print("\nFinal Result: No Heart Disease Detected")
    print(f"({sum(votes)} out of 3 models predicted disease)")


if __name__ == "__main__":

    data = load_and_preprocess_data(FILE_PATH)
    if data is None:
        exit()

    X_train, X_test, y_train, y_test, preprocessor = data

    models  = train_models(X_train, y_train)
    results = evaluate_models(models, X_test, y_test, preprocessor)

    print("\n--- Patient Prediction ---")

    while True:
        patient = get_patient_input()
        predict_new_patient(patient, models, preprocessor)

        again = input("\nPredict another patient? (y/n): ").strip().lower()
        if again != 'y':
            break