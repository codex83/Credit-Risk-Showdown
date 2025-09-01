import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
import joblib
import warnings

warnings.filterwarnings('ignore')

def main():
    # Load data, scaler, and tuned models
    print("Loading data, scaler, and tuned models...")
    train_df = pd.read_feather('data/train_processed.feather')
    scaler = joblib.load('models/scaler.joblib')
    
    tuned_lr = joblib.load('models/tuned_LogisticRegression.joblib')
    tuned_lgbm = joblib.load('models/tuned_LGBMClassifier.joblib')
    tuned_cat = joblib.load('models/tuned_CatBoostClassifier.joblib')
    print("All artifacts loaded.")

    # Prepare data
    X = train_df.drop(columns=['TARGET', 'SK_ID_CURR'])
    y = train_df['TARGET']
    X.replace([np.inf, -np.inf], np.nan, inplace=True)
    X.fillna(X.median(), inplace=True)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Scale data
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Define the base models
    base_models = [
        ('logistic_regression', tuned_lr),
        ('lightgbm', tuned_lgbm),
        ('catboost', tuned_cat)
    ]

    # Define the meta-model (final estimator)
    meta_model = LogisticRegression()

    # Create the stacking classifier
    # Note: Tree models don't need scaled data, but LR does.
    # StackingCV handles this well, but for simplicity here we use unscaled for trees.
    # A more advanced setup might use ColumnTransformer.
    # For now, we will fit the final estimator on scaled data.
    
    print("Defining and training the Stacking Classifier...")
    # The final estimator will use predictions from base models.
    # We use 'passthrough=True' so the final estimator also gets the original (scaled) data.
    stacking_model = StackingClassifier(
        estimators=base_models, 
        final_estimator=meta_model, 
        cv=3,
        passthrough=True, # Pass original data to final estimator
        n_jobs=-1
    )

    # Train the stacking model
    # It's better to train the final logistic regression on scaled data.
    # The base tree models inside the stack don't strictly need it, but the meta-model does.
    stacking_model.fit(X_train_scaled, y_train)

    # Evaluate the model
    y_pred_proba = stacking_model.predict_proba(X_test_scaled)[:, 1]
    auc = roc_auc_score(y_test, y_pred_proba)
    auprc = average_precision_score(y_test, y_pred_proba)
    print(f"Stacking Classifier Test AUC: {auc:.4f}")
    print(f"Stacking Classifier Test AUPRC: {auprc:.4f}")

    # Save the final stacking model
    print("Saving the stacking model...")
    joblib.dump(stacking_model, 'models/stacking_model.joblib')
    print("Stacking model saved to models/stacking_model.joblib")

if __name__ == "__main__":
    main()
