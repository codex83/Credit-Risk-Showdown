import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score
import warnings
import joblib

# Import all models
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.neural_network import MLPClassifier

warnings.filterwarnings('ignore')

def main():
    # Load the processed data
    print("Loading data...")
    train_df = pd.read_feather('data/train_processed.feather')
    print("Data loaded.")

    # Prepare data for modeling
    X = train_df.drop(columns=['TARGET', 'SK_ID_CURR'])
    y = train_df['TARGET']

    # Handle infinity values
    X.replace([np.inf, -np.inf], np.nan, inplace=True)
    X.fillna(X.median(), inplace=True)
    
    # Stratified split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Scale numerical features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Save the scaler
    print("Saving the scaler...")
    joblib.dump(scaler, 'models/scaler.joblib')
    print("Scaler saved.")

    # --- Model Showdown ---
    models = {
        'LogisticRegression': LogisticRegression(random_state=42, solver='liblinear'),
        'GaussianNB': GaussianNB(),
        'LDA': LinearDiscriminantAnalysis(),
        'QDA': QuadraticDiscriminantAnalysis(),
        'KNeighborsClassifier': KNeighborsClassifier(),
        'SVC': SVC(probability=True, random_state=42),
        'DecisionTreeClassifier': DecisionTreeClassifier(random_state=42),
        'RandomForestClassifier': RandomForestClassifier(random_state=42, n_jobs=-1),
        'AdaBoostClassifier': AdaBoostClassifier(random_state=42),
        'XGBClassifier': XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='logloss'),
        'LGBMClassifier': LGBMClassifier(random_state=42, n_jobs=-1),
        'CatBoostClassifier': CatBoostClassifier(random_state=42, verbose=0),
        'MLPClassifier': MLPClassifier(random_state=42, max_iter=500)
    }

    results = []
    for name, model in models.items():
        print(f"Training {name}...")
        try:
            if name == 'SVC':
                # Subsample for SVC to manage computation time
                sample_size = 20000
                train_indices, _, _, _ = train_test_split(
                    range(len(X_train_scaled)), y_train, train_size=sample_size, random_state=42, stratify=y_train
                )
                X_train_scaled_sample = X_train_scaled[train_indices]
                y_train_sample = y_train.iloc[train_indices]
                model.fit(X_train_scaled_sample, y_train_sample)
            else:
                model.fit(X_train_scaled, y_train)

            y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
            auc = roc_auc_score(y_test, y_pred_proba)
            auprc = average_precision_score(y_test, y_pred_proba)
            results.append({'Model': name, 'AUC': auc, 'AUPRC': auprc})
            print(f"{name} AUC: {auc:.4f}, AUPRC: {auprc:.4f}")
        except Exception as e:
            print(f"Could not train {name}. Error: {e}")
            results.append({'Model': name, 'AUC': np.nan, 'AUPRC': np.nan})


    # --- Save Results ---
    results_df = pd.DataFrame(results).sort_values(by='AUC', ascending=False)
    print("\n--- Baseline Model Results ---")
    print(results_df)

    # Ensure results directory exists
    print("\nSaving results to CSV...")
    results_df.to_csv('results/baseline_model_results.csv', index=False)
    print("Results saved to results/baseline_model_results.csv")

if __name__ == "__main__":
    main()
