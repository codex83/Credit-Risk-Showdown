import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
import warnings

warnings.filterwarnings('ignore')

def calculate_profit(y_true, y_pred, loan_amounts, interest_rate=0.42):
    """Calculates profit based on per-loan business logic."""
    results_df = pd.DataFrame({'y_true': y_true, 'y_pred': y_pred, 'loan_amount': loan_amounts})
    tn_profit = (results_df[(results_df['y_true'] == 0) & (results_df['y_pred'] == 0)]['loan_amount'] * interest_rate).sum()
    fp_loss = (results_df[(results_df['y_true'] == 0) & (results_df['y_pred'] == 1)]['loan_amount'] * interest_rate).sum()
    fn_loss = results_df[(results_df['y_true'] == 1) & (results_df['y_pred'] == 0)]['loan_amount'].sum()
    total_profit = tn_profit - fp_loss - fn_loss
    
    # Handle cases where a class is not present in y_pred
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    
    return total_profit, tp, fp, fn, tn

def run_analysis(champion_model, X_test_scaled, y_test, loan_amounts_test):
    """Runs the threshold analysis for a given model."""
    y_pred_proba = champion_model.predict_proba(X_test_scaled)[:, 1]
    thresholds = np.arange(0.05, 0.51, 0.01)
    results = []
    for thresh in thresholds:
        y_pred_tuned = (y_pred_proba >= thresh).astype(int)
        profit, _, _, fn, _ = calculate_profit(y_test, y_pred_tuned, loan_amounts_test)
        results.append({'threshold': thresh, 'profit': profit, 'fn': fn})
    return pd.DataFrame(results)

def main():
    """Generates and saves the side-by-side comparison plot."""
    print("Loading data and models for v2 vs v3 comparison...")
    # Adjust paths to be relative to the project root where the script is run
    train_df = pd.read_feather('ML_Pipeline_v3/data/train_processed.feather')
    scaler = joblib.load('ML_Pipeline_v3/models/scaler.joblib')
    
    # Load v2 and v3 models using their full paths from project root
    model_v2 = joblib.load('ML_Pipeline_v2/models/tuned_CatBoostClassifier.joblib')
    model_v3 = joblib.load('ML_Pipeline_v3/models/stacking_model.joblib')

    X = train_df.drop(columns=['TARGET', 'SK_ID_CURR'])
    y = train_df['TARGET']
    loan_amounts = train_df['AMT_CREDIT']
    
    _, X_test, _, y_test, _, loan_amounts_test = train_test_split(
        X, y, loan_amounts, test_size=0.2, random_state=42, stratify=y)
    
    X_test_scaled = scaler.transform(X_test)

    print("Running analysis for v2 and v3 models...")
    results_v2 = run_analysis(model_v2, X_test_scaled, y_test, loan_amounts_test.values)
    results_v3 = run_analysis(model_v3, X_test_scaled, y_test, loan_amounts_test.values)

    best_v2 = results_v2.loc[results_v2['profit'].idxmax()]
    best_v3 = results_v3.loc[results_v3['profit'].idxmax()]

    print("Generating comparison plot...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7), sharey=True)
    
    # Plot v2
    ax1.plot(results_v2['threshold'], results_v2['profit'], 'g-')
    ax1.set_title('v2 Model (Profit-Tuned)', fontsize=16)
    ax1.set_xlabel('Threshold')
    ax1.set_ylabel('Total Profit ($)', color='g')
    ax1.tick_params('y', colors='g', labelsize=12)
    ax1.axvline(x=best_v2['threshold'], color='purple', linestyle='--')
    ax1.annotate(f"Max Profit\nFalse Negatives: {int(best_v2['fn'])}",
                 xy=(best_v2['threshold'], best_v2['profit']),
                 xytext=(best_v2['threshold'] + 0.05, best_v2['profit'] * 0.95),
                 arrowprops=dict(facecolor='black', shrink=0.05),
                 bbox=dict(boxstyle="round,pad=0.3", fc="yellow", ec="black", lw=1, alpha=0.8),
                 fontsize=12)

    # Plot v3
    ax2.plot(results_v3['threshold'], results_v3['profit'], 'g-')
    ax2.set_title('v3 Model (Cost-Sensitive)', fontsize=16)
    ax2.set_xlabel('Threshold')
    ax2.axvline(x=best_v3['threshold'], color='purple', linestyle='--')
    fn_diff = int(best_v2['fn'] - best_v3['fn'])
    ax2.annotate(f"Slightly Lower Profit\nFalse Negatives: {int(best_v3['fn'])} (-{fn_diff})",
                 xy=(best_v3['threshold'], best_v3['profit']),
                 xytext=(best_v3['threshold'] - 0.2, best_v3['profit'] * 0.95),
                 arrowprops=dict(facecolor='black', shrink=0.05),
                 bbox=dict(boxstyle="round,pad=0.3", fc="yellow", ec="black", lw=1, alpha=0.8),
                 fontsize=12)

    fig.suptitle('Profit Curve Comparison: The Value of Cost-Sensitive Training', fontsize=20)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    output_path = 'ML_Pipeline_v3/results/comparison_profit_curves.png'
    plt.savefig(output_path)
    print(f"Comparison plot saved to {output_path}")

if __name__ == "__main__":
    main()
