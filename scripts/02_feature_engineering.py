import pandas as pd
import numpy as np
import warnings

warnings.filterwarnings('ignore')

def main():
    # Load the datasets
    print("Loading data...")
    df_train = pd.read_csv('data/application_train.csv')
    df_test = pd.read_csv('data/application_test.csv')
    print("Data loaded.")

    # Store target variable and drop it from training data
    train_labels = df_train['TARGET']
    train_ids = df_train['SK_ID_CURR']
    test_ids = df_test['SK_ID_CURR']
    
    # Align the dataframes and handle the TARGET column
    df_train = df_train.drop(columns=['TARGET'])

    # Combine train and test data for consistent processing
    df = pd.concat([df_train, df_test], axis=0)
    
    # Feature Engineering
    print("Starting feature engineering...")
    df = create_domain_features(df)
    df = process_bureau_data(df)
    df = process_previous_applications(df)
    df = process_pos_cash(df)
    df = process_installments(df)
    df = process_credit_card(df)
    
    print(f"Data shape after feature engineering: {df.shape}")
    
    # Preprocessing
    df = preprocess_data(df)
    print(f"Data shape after preprocessing: {df.shape}")

    # Separate train and test data
    train_df = df[df['SK_ID_CURR'].isin(train_ids)]
    test_df = df[df['SK_ID_CURR'].isin(test_ids)]
    
    # Add target back to train_df
    train_df['TARGET'] = train_labels

    # Save processed data
    print("Saving processed data...")
    train_df.to_feather('data/train_processed.feather')
    test_df.to_feather('data/test_processed.feather')
    print("Processed data saved.")

def create_domain_features(df):
    """
    Creates new features based on domain knowledge.
    """
    # Fix the DAYS_EMPLOYED anomaly before using it
    df['DAYS_EMPLOYED'].replace({365243: np.nan}, inplace=True)

    df['CREDIT_INCOME_PERCENT'] = df['AMT_CREDIT'] / df['AMT_INCOME_TOTAL']
    df['ANNUITY_INCOME_PERCENT'] = df['AMT_ANNUITY'] / df['AMT_INCOME_TOTAL']
    df['DAYS_EMPLOYED_PERCENT'] = df['DAYS_EMPLOYED'] / df['DAYS_BIRTH']
    
    return df

def process_bureau_data(df):
    """
    Processes bureau.csv and bureau_balance.csv to create aggregated features.
    """
    print("Processing bureau data...")
    bureau = pd.read_csv('data/bureau.csv')
    bureau_balance = pd.read_csv('data/bureau_balance.csv')

    # Aggregate bureau_balance data
    bb_agg = bureau_balance.groupby('SK_ID_BUREAU').agg({
        'MONTHS_BALANCE': ['min', 'max', 'count'],
        'STATUS': ['nunique']
    }).reset_index()
    bb_agg.columns = ['SK_ID_BUREAU', 'BB_MONTHS_MIN', 'BB_MONTHS_MAX', 'BB_MONTHS_COUNT', 'BB_STATUS_COUNT']

    # Merge with bureau data
    bureau = pd.merge(bureau, bb_agg, on='SK_ID_BUREAU', how='left')

    # Aggregate bureau data
    bureau_agg = bureau.groupby('SK_ID_CURR').agg({
        'SK_ID_BUREAU': 'count',
        'CREDIT_ACTIVE': 'nunique',
        'AMT_CREDIT_SUM': ['sum', 'mean', 'max'],
        'AMT_CREDIT_SUM_DEBT': ['sum', 'mean'],
        'DAYS_CREDIT': ['min', 'max', 'mean'],
        'CREDIT_DAY_OVERDUE': 'mean',
        'BB_MONTHS_COUNT': 'mean',
        'BB_STATUS_COUNT': 'mean'
    }).reset_index()

    # Flatten the multi-level columns
    bureau_agg.columns = ['_'.join(col).strip() for col in bureau_agg.columns.values]
    bureau_agg.rename(columns={'SK_ID_CURR_': 'SK_ID_CURR'}, inplace=True)

    # Merge with main dataframe
    df = pd.merge(df, bureau_agg, on='SK_ID_CURR', how='left')
    return df

def process_previous_applications(df):
    """
    Processes previous_application.csv to create aggregated features.
    """
    print("Processing previous application data...")
    prev_app = pd.read_csv('data/previous_application.csv')

    # Aggregate previous application data
    prev_agg = prev_app.groupby('SK_ID_CURR').agg({
        'SK_ID_PREV': 'count',
        'AMT_ANNUITY': ['sum', 'mean'],
        'AMT_CREDIT': ['sum', 'mean'],
        'AMT_GOODS_PRICE': ['sum', 'mean'],
        'NAME_CONTRACT_STATUS': lambda x: x.value_counts().get('Refused', 0),
        'DAYS_DECISION': ['min', 'max', 'mean'],
        'CNT_PAYMENT': ['mean', 'sum'],
    }).reset_index()
    
    # Clean up column names
    prev_agg.columns = ['_'.join(col).strip() for col in prev_agg.columns.values]
    prev_agg.rename(columns={'SK_ID_CURR_': 'SK_ID_CURR', 'NAME_CONTRACT_STATUS_<lambda>': 'REFUSED_COUNT'}, inplace=True)

    # Merge with main dataframe
    df = pd.merge(df, prev_agg, on='SK_ID_CURR', how='left')
    return df

def process_pos_cash(df):
    """
    Processes POS_CASH_balance.csv to create aggregated features.
    """
    print("Processing POS_CASH_balance data...")
    pos = pd.read_csv('data/POS_CASH_balance.csv')
    pos_agg = pos.groupby('SK_ID_CURR').agg({
        'SK_ID_PREV': 'nunique',
        'MONTHS_BALANCE': ['max', 'mean', 'size'],
        'SK_DPD': ['max', 'mean'],
        'SK_DPD_DEF': ['max', 'mean']
    }).reset_index()
    pos_agg.columns = ['_'.join(col).strip() for col in pos_agg.columns.values]
    pos_agg.rename(columns={'SK_ID_CURR_': 'SK_ID_CURR'}, inplace=True)
    df = pd.merge(df, pos_agg, on='SK_ID_CURR', how='left')
    return df

def process_installments(df):
    """
    Processes installments_payments.csv to create aggregated features.
    """
    print("Processing installments payments data...")
    ins = pd.read_csv('data/installments_payments.csv')
    ins['PAYMENT_PERC'] = ins['AMT_PAYMENT'] / ins['AMT_INSTALMENT']
    ins['PAYMENT_DIFF'] = ins['AMT_INSTALMENT'] - ins['AMT_PAYMENT']
    ins['DPD'] = ins['DAYS_ENTRY_PAYMENT'] - ins['DAYS_INSTALMENT']
    ins['DBD'] = ins['DAYS_INSTALMENT'] - ins['DAYS_ENTRY_PAYMENT']
    ins['DPD'] = ins['DPD'].apply(lambda x: x if x > 0 else 0)
    ins['DBD'] = ins['DBD'].apply(lambda x: x if x > 0 else 0)
    
    ins_agg = ins.groupby('SK_ID_CURR').agg({
        'SK_ID_PREV': 'nunique',
        'PAYMENT_PERC': ['max', 'mean', 'sum', 'var'],
        'PAYMENT_DIFF': ['max', 'mean', 'sum', 'var'],
        'DPD': ['max', 'mean', 'sum'],
        'DBD': ['max', 'mean', 'sum'],
        'AMT_INSTALMENT': ['max', 'mean', 'sum'],
        'AMT_PAYMENT': ['min', 'max', 'mean', 'sum'],
        'DAYS_ENTRY_PAYMENT': ['max', 'mean', 'sum']
    }).reset_index()
    ins_agg.columns = ['_'.join(col).strip() for col in ins_agg.columns.values]
    ins_agg.rename(columns={'SK_ID_CURR_': 'SK_ID_CURR'}, inplace=True)
    df = pd.merge(df, ins_agg, on='SK_ID_CURR', how='left')
    return df

def process_credit_card(df):
    """
    Processes credit_card_balance.csv to create aggregated features.
    """
    print("Processing credit card balance data...")
    cc = pd.read_csv('data/credit_card_balance.csv')
    cc_agg = cc.groupby('SK_ID_CURR').agg({
        'SK_ID_PREV': 'nunique',
        'MONTHS_BALANCE': ['min', 'max', 'mean', 'size'],
        'AMT_BALANCE': ['max', 'mean', 'sum'],
        'AMT_CREDIT_LIMIT_ACTUAL': ['max', 'mean'],
        'AMT_DRAWINGS_ATM_CURRENT': ['max', 'sum'],
        'AMT_DRAWINGS_CURRENT': ['max', 'sum'],
        'AMT_DRAWINGS_POS_CURRENT': ['max', 'sum'],
        'AMT_INST_MIN_REGULARITY': ['max', 'mean'],
        'AMT_PAYMENT_TOTAL_CURRENT': ['max', 'mean', 'sum'],
        'CNT_DRAWINGS_ATM_CURRENT': ['max', 'mean', 'sum'],
        'CNT_DRAWINGS_CURRENT': ['max', 'mean', 'sum'],
        'CNT_DRAWINGS_POS_CURRENT': ['mean', 'sum'],
        'SK_DPD': ['max', 'mean'],
        'SK_DPD_DEF': ['max', 'mean']
    }).reset_index()
    cc_agg.columns = ['_'.join(col).strip() for col in cc_agg.columns.values]
    cc_agg.rename(columns={'SK_ID_CURR_': 'SK_ID_CURR'}, inplace=True)
    df = pd.merge(df, cc_agg, on='SK_ID_CURR', how='left')
    return df

def preprocess_data(df):
    """
    Performs preprocessing on the combined dataframe.
    """
    print("Starting preprocessing...")
    # One-hot encode categorical features
    df = pd.get_dummies(df, dummy_na=True)

    # Median imputation for numerical features
    num_cols = df.select_dtypes(include=np.number).columns
    for col in num_cols:
        if df[col].isnull().any():
            df[col].fillna(df[col].median(), inplace=True)
            
    # Final data preparation
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(df.median(), inplace=True)

    # Sanitize column names
    df.columns = ["".join (c if c.isalnum() else "_" for c in str(x)) for x in df.columns]

    return df

if __name__ == "__main__":
    main()
