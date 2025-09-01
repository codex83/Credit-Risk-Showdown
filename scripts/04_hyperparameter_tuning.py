import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
import joblib
import warnings
import time

# Import selected models
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

warnings.filterwarnings('ignore')

def main():
    # Load data and scaler
    print("Loading data and scaler...")
    train_df = pd.read_feather('data/train_processed.feather')
    scaler = joblib.load('models/scaler.joblib')
    print("Data and scaler loaded.")

    # Prepare data
    X = train_df.drop(columns=['TARGET', 'SK_ID_CURR'])
    y = train_df['TARGET']
    X.replace([np.inf, -np.inf], np.nan, inplace=True)
    X.fillna(X.median(), inplace=True)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # --- Define Models and Hyperparameter Grids ---
    models_to_tune = {
        'LogisticRegression': {
            'model': LogisticRegression(random_state=42, solver='liblinear'),
            'params': {
                'C': [0.001, 0.01, 0.1, 1, 10, 100],
                'penalty': ['l1', 'l2'],
                'class_weight': [None, 'balanced']
            }
        },
        'LGBMClassifier': {
            'model': LGBMClassifier(random_state=42),
            'params': {
                'n_estimators': [100, 200, 500],
                'max_depth': [3, 5, 7],
                'learning_rate': [0.01, 0.05, 0.1],
                'num_leaves': [20, 31, 40],
                'subsample': [0.7, 0.8, 0.9],
                'scale_pos_weight': [10, 11.4, 12]
            }
        },
        'CatBoostClassifier': {
            'model': CatBoostClassifier(random_state=42, verbose=0),
            'params': {
                'iterations': [200, 500],
                'depth': [4, 6, 8],
                'learning_rate': [0.03, 0.05, 0.1],
                'l2_leaf_reg': [3, 5, 7],
                'scale_pos_weight': [10, 11.4, 12]
            }
        }
    }

    results = {}
    
    # --- OPTIMIZATION: Create a subsample for faster tuning ---
    sample_size = 50000
    if X_train.shape[0] > sample_size:
        train_indices, _, _, _ = train_test_split(
            range(len(X_train)), y_train, train_size=sample_size, random_state=42, stratify=y_train
        )
        X_train_sample = X_train.iloc[train_indices]
        y_train_sample = y_train.iloc[train_indices]
    else:
        X_train_sample, y_train_sample = X_train, y_train
    print(f"Using a subsample of {len(X_train_sample)} rows for hyperparameter search.")

    # Scale all data splits
    X_train = scaler.transform(X_train)
    X_test = scaler.transform(X_test)
    X_train_sample = scaler.transform(X_train_sample)

    print("Starting hyperparameter tuning...")
    for name, config in models_to_tune.items():
        start_time = time.time()
        print(f"Tuning {name}...")
        random_search = RandomizedSearchCV(
            config['model'], 
            param_distributions=config['params'], 
            n_iter=10, 
            cv=3, 
            scoring='roc_auc', 
            n_jobs=-1, 
            random_state=42,
            verbose=2
        )
        random_search.fit(X_train_sample, y_train_sample)
        
        best_model = random_search.best_estimator_
        
        print(f"Training best {name} on full training data...")
        best_model.fit(X_train, y_train)

        y_pred_proba = best_model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_pred_proba)
        results[name] = auc
        
        end_time = time.time()
        elapsed_time = end_time - start_time
        
        print(f"Best AUC for {name}: {auc:.4f}")
        print(f"Best params for {name}: {random_search.best_params_}")
        print(f"Tuning time for {name}: {elapsed_time:.2f} seconds")
        
        # Save the best model
        joblib.dump(best_model, f'models/tuned_{name}.joblib')
        print(f"Saved tuned {name} to models/tuned_{name}.joblib")

        # Save the detailed tuning results
        cv_results_df = pd.DataFrame(random_search.cv_results_)
        cv_results_df.to_csv(f'results/tuning_details_{name}.csv', index=False)
        print(f"Saved tuning details for {name} to results/tuning_details_{name}.csv")

    # Save final results
    print("\n--- Tuned Model Results ---")
    results_df = pd.DataFrame.from_dict(results, orient='index', columns=['AUC'])
    results_df.to_csv('results/tuned_model_results.csv')
    print("Tuned results saved to results/tuned_model_results.csv")

if __name__ == "__main__":
    main()
