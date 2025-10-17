# src/train_model.py

import pandas as pd
import os
import joblib
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score
import mlflow
import mlflow.sklearn

# Paths
PROCESSED_DATA_FOLDER = r"C:\Users\POOJITHA\Desktop\ProjectPP\mlOps-churn\data\processed"
MODELS_FOLDER = r"C:\Users\POOJITHA\Desktop\ProjectPP\mlOps-churn\models"

os.makedirs(MODELS_FOLDER, exist_ok=True)

# Load processed data
X_train = pd.read_csv(os.path.join(PROCESSED_DATA_FOLDER, "X_train.csv"))
X_test = pd.read_csv(os.path.join(PROCESSED_DATA_FOLDER, "X_test.csv"))
y_train = pd.read_csv(os.path.join(PROCESSED_DATA_FOLDER, "y_train.csv")).values.ravel()
y_test = pd.read_csv(os.path.join(PROCESSED_DATA_FOLDER, "y_test.csv")).values.ravel()

# Define models
models = {
    "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42),
    "NeuralNet": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42)
}

# Start MLflow experiment
mlflow.set_experiment("Customer_Churn_Prediction")

best_model_name = None
best_model = None
best_score = 0

for name, model in models.items():
    with mlflow.start_run(run_name=name):
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        print(f"{name} Accuracy: {acc:.4f}, F1-Score: {f1:.4f}")

        # Log params and metrics
        mlflow.log_param("model_name", name)
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1_score", f1)

        # Log model
        mlflow.sklearn.log_model(model, artifact_path="model")

        # Check if this is the best model
        if f1 > best_score:
            best_score = f1
            best_model_name = name
            best_model = model

# Save best model locally
best_model_path = os.path.join(MODELS_FOLDER, f"best_model_{best_model_name}.pkl")
joblib.dump(best_model, best_model_path)
print(f"\nBest model: {best_model_name} with F1-score: {best_score:.4f}")
print(f"Saved best model to {best_model_path}")
