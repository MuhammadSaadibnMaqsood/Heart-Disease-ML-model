import os
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score, confusion_matrix)

# 1. Configuration based on your proposal [cite: 10, 11]
FILE_PATH = r"C:\Users\USER\Desktop\Cluster\ML\ML-MID\heart.csv"
NUMERIC_FEATURES = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
NOMINAL_FEATURES = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'thal']
ORDINAL_FEATURES = ['slope', 'ca']

def to_dense(X):
    return X.toarray() if hasattr(X, "toarray") else X

def load_and_preprocess_data(file_path):
    if not os.path.exists(file_path):
        print("File not found:", file_path)
        return None

    df = pd.read_csv(file_path)
    
    for col in NUMERIC_FEATURES:
        if col in df.columns:
            Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
            IQR = Q3 - Q1
            df[col] = np.clip(df[col], Q1 - 1.5 * IQR, Q3 + 1.5 * IQR)

    X = df.drop('target', axis=1)
    y = df['target']

    # Pipelines for different data types [cite: 38, 39]
    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    nominal_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    ordinal_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('ordinal', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
    ])

    preprocessor = ColumnTransformer([
        ('num', num_pipeline, [f for f in NUMERIC_FEATURES if f in X.columns]),
        ('nominal', nominal_pipeline, [f for f in NOMINAL_FEATURES if f in X.columns]),
        ('ordinal', ordinal_pipeline, [f for f in ORDINAL_FEATURES if f in X.columns]),
    ])

    # 70/30 Train-Test Split [cite: 21, 41]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )

    X_train = preprocessor.fit_transform(X_train)
    X_test = preprocessor.transform(X_test)

    return X_train, X_test, y_train, y_test

def run_project():
    # Load Data
    data = load_and_preprocess_data(FILE_PATH)
    if data is None: return
    X_train, X_test, y_train, y_test = data

    # Train 3 Models [cite: 11, 47]
    models = {
        "Decision Tree": DecisionTreeClassifier(random_state=42, max_depth=5),
        "Naive Bayes": GaussianNB(),
        "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000)
    }

    print("--- Model Performance (30% Test Set) ---")
    for name, model in models.items():
        # Training
        model.fit(to_dense(X_train), y_train)
        
        # Prediction & Metrics [cite: 22, 54, 55]
        y_pred = model.predict(to_dense(X_test))
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)

        print(f"\nModel: {name}")
        print(f"  Accuracy:  {acc:.2%}")
        print(f"  Precision: {prec:.4f}")
        print(f"  Recall:    {rec:.4f}")
        print(f"  Confusion Matrix:\n  {cm} (Healthy)\n  {cm[1]} (Sick)")

if __name__ == "__main__":
    run_project()