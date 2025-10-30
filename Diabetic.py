# Install dependencies if not installed
# pip install kagglehub[pandas-datasets] matplotlib

import kagglehub
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score, recall_score, precision_score, f1_score, roc_auc_score, roc_curve

# --- 1. Data Loading ---
try:
    # Download the Pima Indians Diabetes dataset from Kaggle
    path = kagglehub.dataset_download("uciml/pima-indians-diabetes-database")
    file_path = path + "/diabetes.csv"
    df = pd.read_csv(file_path)
except Exception as e:
    print(f"Error loading dataset: {e}")
    # Fallback for systems where kagglehub download fails (optional, good practice)
    # You would need to manually place 'diabetes.csv' in the same directory.
    try:
        df = pd.read_csv("diabetes.csv")
    except FileNotFoundError:
        print("Please ensure 'diabetes.csv' is in the same folder or run the script on a system that supports kagglehub.")
        exit()


# --- 2. Data Cleaning and Preprocessing ---
cols_to_impute = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
for col in cols_to_impute:
    df[col] = df[col].replace(0, df[col].median())

# Separate X and y
X = df.drop('Outcome', axis=1)
y = df['Outcome']
feature_names = X.columns # Store feature names for later user input

# Splitting and Scaling Setup
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Initialize and Fit Scaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# --- 3. Model Training ---
lr_model = LogisticRegression(random_state=42)
lr_model.fit(X_train_scaled, y_train)

# Predictions for Evaluation
y_pred = lr_model.predict(X_test_scaled)
y_pred_proba = lr_model.predict_proba(X_test_scaled)[:, 1]


# --- 4. Evaluation and Interpretation (Original Output) ---
print("\n" + "="*50)
print("📊 LOGISTIC REGRESSION MODEL EVALUATION")
print("="*50)

# 4.1 Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix (Actual vs. Predicted):")
print(cm)

# 4.2 Performance Metrics
accuracy = accuracy_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_pred_proba)

print("\n--- Key Performance Metrics ---")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Recall (Sensitivity): {recall:.4f}")
print(f"F1-Score:  {f1:.4f}")
print(f"ROC-AUC:   {roc_auc:.4f}")


# 4.3 Interpret Coefficients
coefficients = lr_model.coef_[0]
coef_df = pd.DataFrame({
    'Feature': feature_names,
    'Coefficient': coefficients
}).sort_values(by='Coefficient', ascending=False)
print("\n--- Feature Importance (Model Coefficients) ---")
print(coef_df)


# --- 5. New Addition: Plot ROC Curve ---

def plot_roc_curve(y_true, y_scores, title='ROC Curve'):
    """Plots the Receiver Operating Characteristic (ROC) curve."""
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate (Recall)')
    plt.title(title)
    plt.legend(loc="lower right")
    plt.show()

# Execute the plot function
print("\nDisplaying ROC Curve for visual evaluation...")
plot_roc_curve(y_test, y_pred_proba, 'Logistic Regression ROC Curve for Diabetes Prediction')


# --- 6. New Addition: Interactive Prediction ---

def interactive_prediction(model, scaler, feature_names):
    """Prompts user for input and predicts the outcome."""
    print("\n" + "="*50)
    print("🔮 INTERACTIVE DIABETES PREDICTION")
    print("Please enter the following 8 medical measurements:")
    print("="*50)

    input_data = {}
    for feature in feature_names:
        while True:
            try:
                # Use a dummy input for demonstration, but prompt user
                value = float(input(f"Enter value for {feature}: "))
                if feature not in ['Pregnancies', 'Age'] and value < 0:
                    print("Value cannot be negative. Please re-enter.")
                    continue
                input_data[feature] = value
                break
            except ValueError:
                print("Invalid input. Please enter a number.")
    
    # Convert input dictionary to DataFrame
    input_df = pd.DataFrame([input_data])
    
    # NOTE: The missing value imputation logic handled in Step 2 cannot be reliably applied
    # to single user inputs without the training data context. However, the StandardScaler
    # is crucial and MUST be used.

    # 1. Scale the user input data using the scaler FIT on the training data
    input_scaled = scaler.transform(input_df)

    # 2. Predict probability and class
    prob_diabetic = model.predict_proba(input_scaled)[:, 1][0]
    final_class = model.predict(input_scaled)[0]
    
    # 3. Output result
    print("\n--- Prediction Result ---")
    print(f"Probability of Diabetes: {prob_diabetic:.4f}")
    if final_class == 1:
        print(f"The model predicts: \033[91mDiabetic (1)\033[0m")
    else:
        print(f"The model predicts: \033[92mNon-Diabetic (0)\033[0m")
    print("-------------------------\n")

# Run the interactive prediction function
interactive_prediction(lr_model, scaler, feature_names)