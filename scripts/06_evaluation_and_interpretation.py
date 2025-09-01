import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, 
    confusion_matrix, 
    ConfusionMatrixDisplay, 
    average_precision_score, 
    precision_recall_curve, 
    PrecisionRecallDisplay
)

def main():
    """
    Main function to run the evaluation and interpretation pipeline.
    """
    print("Starting Phase 5: Comprehensive Evaluation & Interpretation...")

    # --- Load Data and Champion Model ---
    print("Loading data, scaler, and champion model...")
    train_df = pd.read_feather('ML_Pipeline_v3/data/train_processed.feather')
    scaler = joblib.load('ML_Pipeline_v3/models/scaler.joblib')
    champion_model = joblib.load('ML_Pipeline_v3/models/stacking_model.joblib')
    print("Artifacts loaded successfully.")

    # --- Prepare Data (Consistent Splitting and Scaling) ---
    X = train_df.drop(columns=['TARGET', 'SK_ID_CURR'])
    y = train_df['TARGET']
    
    # Handle potential inf values and fill NaNs
    X.replace([np.inf, -np.inf], np.nan, inplace=True)
    X.fillna(X.median(), inplace=True)
    
    # Ensure column names are consistent for the model
    X.columns = ["".join (c if c.isalnum() else "_" for c in str(x)) for x in X.columns]

    # Use the same train-test split as in previous steps for consistency
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Scale data
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Convert scaled arrays back to DataFrames for SHAP
    X_test_scaled_df = pd.DataFrame(X_test_scaled, columns=X_test.columns)

    print("Data preparation complete.")

    # --- Model Evaluation ---
    print("\n--- Model Evaluation ---")
    y_pred = champion_model.predict(X_test_scaled)
    y_pred_proba = champion_model.predict_proba(X_test_scaled)[:, 1]

    # Classification Report
    print("Classification Report:")
    print(classification_report(y_test, y_pred))

    # AUPRC Score
    auprc = average_precision_score(y_test, y_pred_proba)
    print(f"\nArea Under PR Curve (AUPRC): {auprc:.4f}")

    # Confusion Matrix
    print("\nGenerating Confusion Matrix...")
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap=plt.cm.Blues)
    plt.title('Confusion Matrix for Tuned XGBoost')
    plt.savefig('ML_Pipeline_v3/results/confusion_matrix.png')
    plt.close()
    print("Confusion Matrix saved to ML_Pipeline_v3/results/confusion_matrix.png")

    # Precision-Recall Curve
    print("Generating Precision-Recall Curve...")
    precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
    disp = PrecisionRecallDisplay(precision=precision, recall=recall)
    disp.plot()
    plt.title('Precision-Recall Curve for v3 Stacking Model')
    plt.savefig('ML_Pipeline_v3/results/precision_recall_curve.png')
    plt.close()
    print("Precision-Recall Curve saved to ML_Pipeline_v3/results/precision_recall_curve.png")
    
    # --- SHAP Analysis ---
    # NOTE: SHAP's TreeExplainer doesn't directly support StackingClassifier.
    # We will explain the most important base model (CatBoost) to understand the ensemble's drivers.
    print("\n--- Generating SHAP Analysis for the CatBoost Base Model ---")
    
    # Load the specific base model for SHAP analysis
    base_model_for_shap = joblib.load('ML_Pipeline_v3/models/tuned_CatBoostClassifier.joblib')
    
    # Convert scaled data back to DataFrame to preserve feature names for SHAP
    X_test_scaled_df = pd.DataFrame(X_test_scaled, columns=X_test.columns)
    
    explainer = shap.TreeExplainer(base_model_for_shap)
    X_test_sample = shap.sample(X_test_scaled_df, 1000, random_state=42)
    shap_values = explainer.shap_values(X_test_sample)

    print("Generating SHAP summary plot...")
    plt.figure()
    shap.summary_plot(shap_values, X_test_sample, show=False)
    plt.title('SHAP Feature Importance Summary')
    plt.tight_layout()
    plt.savefig('ML_Pipeline_v3/results/shap_summary_plot.png', bbox_inches='tight')
    plt.close()
    print("SHAP summary plot saved to ML_Pipeline_v3/results/shap_summary_plot.png")

    # SHAP Dependence Plots for top 3 features
    print("\nGenerating SHAP dependence plots for top 3 features...")
    # Get feature names sorted by SHAP value importance
    feature_names = X_test_sample.columns
    abs_shap_values = np.abs(shap_values)
    feature_importance = np.mean(abs_shap_values, axis=0)
    sorted_feature_indices = np.argsort(feature_importance)[::-1]
    
    for i in range(3):
        feature_index = sorted_feature_indices[i]
        feature_name = feature_names[feature_index]
        shap.dependence_plot(feature_name, shap_values, X_test_sample, show=False)
        plt.tight_layout()
        plt.savefig(f'ML_Pipeline_v3/results/shap_dependence_{feature_name}.png')
        plt.close()
    print("SHAP dependence plots saved to the 'results' directory.")

    # --- New: Generate Comparison PR Curve ---
    print("\n--- Generating v2 vs v3 Precision-Recall Curve Comparison ---")
    
    # Load the v2 model
    model_v2 = joblib.load('ML_Pipeline_v2/models/tuned_CatBoostClassifier.joblib')
    y_pred_proba_v2 = model_v2.predict_proba(X_test_scaled)[:, 1]
    
    # Calculate PR values for v2
    precision_v2, recall_v2, _ = precision_recall_curve(y_test, y_pred_proba_v2)
    auprc_v2 = average_precision_score(y_test, y_pred_proba_v2)

    # Calculate PR values for v3 (already calculated as y_pred_proba)
    precision_v3, recall_v3, _ = precision_recall_curve(y_test, y_pred_proba)
    auprc_v3 = average_precision_score(y_test, y_pred_proba)

    # Plot both curves
    plt.figure(figsize=(10, 7))
    plt.plot(recall_v2, precision_v2, label=f'v2 Model (Profit-Tuned) - AUPRC: {auprc_v2:.4f}')
    plt.plot(recall_v3, precision_v3, label=f'v3 Model (Cost-Sensitive) - AUPRC: {auprc_v3:.4f}', linewidth=2)
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve Comparison: v2 vs. v3 Models')
    plt.legend()
    plt.grid(True)
    
    # Save the comparison plot
    comparison_plot_path = 'ML_Pipeline_v3/results/comparison_pr_curves.png'
    plt.savefig(comparison_plot_path)
    plt.close()
    print(f"Comparison PR curve saved to {comparison_plot_path}")

    print("\nPhase 5 complete.")


if __name__ == "__main__":
    main()
