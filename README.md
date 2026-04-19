# Heart Disease Prediction ML Model

A complete machine learning pipeline built in Python to predict the presence of heart disease based on clinical patient data. The system trains and compares three distinct models, providing deep insights into feature importance, and includes an interactive command-line interface (CLI) to predict heart disease for new patients using an ensemble voting approach.

## 🌟 Features

*   **Robust Data Preprocessing:**
    *   **Missing Values Check:** Automatically checks and reports any missing values in the dataset.
    *   **Outlier Handling:** Caps outliers in continuous numerical features using the Interquartile Range (IQR) method.
    *   **Advanced Pipelines:** Uses `scikit-learn` Pipelines and `ColumnTransformer` to properly scale numerical data (`StandardScaler`), one-hot encode nominal data (`OneHotEncoder`), and encode ordinal data (`OrdinalEncoder`).
*   **Model Training & Evaluation:**
    *   Trains a **Decision Tree**, **Naive Bayes**, and **Logistic Regression** model using a 70/30 stratified train-test split.
    *   Outputs comprehensive performance metrics including Accuracy, Precision, Recall, and F1-Score.
*   **Automated Visualizations:**
    *   Generates side-by-side **Confusion Matrices** (`confusion_matrices.png`).
    *   Creates a detailed **Model Comparison Bar Chart** (`model_comparison.png`).
    *   Plots **Feature Importances** for the Decision Tree and Logistic Regression models (`feature_importances.png`).
*   **Interactive Patient Prediction CLI:**
    *   A built-in interactive prompt allows you to input a new patient's medical details.
    *   It applies the pre-fitted transformations and utilizes all three models to cast an **ensemble vote** (2 out of 3 models) to give a final diagnostic prediction along with confidence probabilities.

## 🛠️ Technologies Used

*   **Python**
*   **Pandas & NumPy:** For data manipulation, structural formatting, and mathematical operations.
*   **Scikit-Learn:** For preprocessing pipelines, model building, and evaluation metrics.
*   **Matplotlib:** For generating and exporting static visual charts.

## 🚀 How to Run

1.  **Install Dependencies:**
    Make sure you have the necessary libraries installed. You can install them via pip:
    ```bash
    pip install pandas numpy scikit-learn matplotlib
    ```

2.  **Dataset Setup:**
    Ensure you have the dataset named `heart.csv` located at the correct path. You can update the `FILE_PATH` constant at the top of `model.py` to match the location on your system.

3.  **Run the Script:**
    Execute the Python file in your terminal:
    ```bash
    python model.py
    ```

4.  **Interact with the CLI:**
    After the script outputs the training results and saves the visualizations, it will prompt you to enter details for a new patient. Follow the on-screen instructions to receive a real-time prediction!

## 📊 Visual Outputs
Running the script automatically generates the following visual assets in the same directory:
*   `model_comparison.png`
*   `confusion_matrices.png`
*   `feature_importances.png`

## 🤝 Contributing
Contributions, issues, and feature requests are welcome! Feel free to fork the repository and submit a pull request.
