import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
from src.utils import get_logger

logger = get_logger(__name__)

class MachineLearning:
    """Class responsible for building and evaluating ML models."""

    def __init__(self, attendance_df: pd.DataFrame, output_dir: str):
        self.df = attendance_df
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self.results = []
        self.best_model = None
        self.best_model_name = ""

    def prepare_data(self):
        """Prepares features and target for ML models."""
        session_cols = [f"S{i}" for i in range(1, 41)]
        X = self.df[session_cols]
        # Target: Certified = 1, Not Certified = 0
        y = self.df['Certification_Status'].map({'Certified': 1, 'Not Certified': 0})

        return train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

    def evaluate_model(self, model, X_test, y_test, model_name: str) -> dict:
        """Evaluates a model and returns a dictionary of metrics."""
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred

        metrics = {
            "Model": model_name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, zero_division=0),
            "Recall": recall_score(y_test, y_pred, zero_division=0),
            "F1 Score": f1_score(y_test, y_pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, y_prob) if len(np.unique(y_test)) > 1 else 0
        }

        # Log metrics
        logger.info(f"Model: {model_name}")
        logger.info(f"Accuracy: {metrics['Accuracy']:.4f}")

        # Save Confusion Matrix
        plt.figure(figsize=(6, 5))
        sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues')
        plt.title(f'Confusion Matrix - {model_name}')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.savefig(os.path.join(self.output_dir, f'confusion_matrix_{model_name.lower().replace(" ", "_")}.png'))
        plt.close()

        return metrics

    def run_training(self):
        """Runs the entire training and evaluation pipeline."""
        X_train, X_test, y_train, y_test = self.prepare_data()

        # 1. Decision Tree
        dt_model = DecisionTreeClassifier(random_state=42)
        dt_model.fit(X_train, y_train)
        dt_metrics = self.evaluate_model(dt_model, X_test, y_test, "Decision Tree")
        self.results.append(dt_metrics)

        # 2. Random Forest
        rf_model = RandomForestClassifier(random_state=42)
        rf_model.fit(X_train, y_train)
        rf_metrics = self.evaluate_model(rf_model, X_test, y_test, "Random Forest")
        self.results.append(rf_metrics)

        # Determine Best Model
        self.results_df = pd.DataFrame(self.results)
        best_row = self.results_df.loc[self.results_df['Accuracy'].idxmax()]
        self.best_model_name = best_row['Model']
        self.best_model = rf_model if self.best_model_name == "Random Forest" else dt_model

        # Feature Importance for Random Forest
        self.plot_feature_importance(rf_model, X_train.columns)

        return self.results_df

    def plot_feature_importance(self, model, feature_names):
        """Plots feature importance for a given model."""
        importances = model.feature_importances_
        indices = np.argsort(importances)[-10:]  # Top 10

        plt.figure(figsize=(10, 6))
        plt.title('Top 10 Important Sessions (Random Forest)')
        plt.barh(range(len(indices)), importances[indices], color='b', align='center')
        plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
        plt.xlabel('Relative Importance')
        plt.savefig(os.path.join(self.output_dir, 'feature_importance_rf.png'))
        plt.close()

    def save_comparison(self, output_path: str):
        """Saves model comparison to an Excel file."""
        self.results_df.to_excel(output_path, index=False)
        logger.info(f"Model comparison saved to {output_path}")
