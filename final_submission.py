import pandas as pd
import numpy as np
import re
import os
import gc
import optuna
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import KFold
from sklearn.preprocessing import LabelEncoder
from scipy.sparse import hstack
import lightgbm as lgb


# --- INSERT NEW FEATURE FUNCTIONS HERE ---
def find_watts(text):
    match = re.search(r'(\d+)\s*W(?:atts)?', text, re.IGNORECASE)
    if match:
        return int(match.group(1))
    return 0

def find_word_count(text):
    # ... your function logic ...
# --- Load Data and Full Image Features ---
print("Loading data and full image features...")
train_df = pd.read_csv('dataset/train.csv')
test_df = pd.read_csv('dataset/test.csv')
y_train = np.log1p(train_df['price'])

# Load the image features you created overnight
train_image_features = np.load('train_image_features_all.npy')
test_image_features = np.load('test_image_features_all.npy')

# --- Base Feature Engineering ---
# (Your existing functions for IPQ, find_brand, TF-IDF creation, etc., go here)

# --- Hyperparameter Tuning with Optuna ---
def objective(trial):
    # Define the search space for parameters
    params = {
        'objective': 'regression_l1',
        'metric': 'rmse',
        'n_estimators': 2000,
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.05),
        'num_leaves': trial.suggest_int('num_leaves', 20, 60),
        'feature_fraction': trial.suggest_float('feature_fraction', 0.6, 0.9),
        'bagging_fraction': trial.suggest_float('bagging_fraction', 0.6, 0.9),
        'lambda_l1': trial.suggest_float('lambda_l1', 0.1, 9.0),
        'lambda_l2': trial.suggest_float('lambda_l2', 0.1, 9.0),
        'seed': 42,
        'n_jobs': -1,
        'verbose': -1,
    }

    # --- K-Fold Training with Advanced Features ---
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = np.zeros(train_df.shape[0])

    for fold, (train_idx, val_idx) in enumerate(kf.split(train_df)):
        X_train, X_val = train_df.iloc[train_idx], train_df.iloc[val_idx]
        y_train_fold, y_val_fold = y_train.iloc[train_idx], y_train.iloc[val_idx]

        # --- Target Encoding (Brand Intelligence) ---
        # Calculate average price per brand ONLY on the training part of the fold
        brand_map = X_train.groupby('brand')['price'].mean()
        X_train['brand_mean_price'] = X_train['brand'].map(brand_map)
        X_val['brand_mean_price'] = X_val['brand'].map(brand_map)
        # Fill brands not seen in training with the overall average price
        X_val['brand_mean_price'].fillna(train_df['price'].mean(), inplace=True)

        # ... (Combine X_train with TF-IDF and image features for this fold) ...
        # ... (Combine X_val with TF-IDF and image features for this fold) ...

        model = lgb.LGBMRegressor(**params)
        model.fit(X_train_combined, y_train_fold,
                  eval_set=[(X_val_combined, y_val_fold)],
                  callbacks=[lgb.early_stopping(50, verbose=False)])

        oof_preds[val_idx] = model.predict(X_val_combined)

    rmse = np.sqrt(np.mean((y_train - oof_preds)**2))
    return rmse

# --- Run the Tuning ---
print("Starting hyperparameter tuning...")
study = optuna.create_study(direction='minimize')
study.optimize(objective, n_trials=50) # Run 50 different trials

print("Best trial parameters: ", study.best_params)

# --- Final Training ---
# Now, retrain your model on the full dataset using the best parameters found by Optuna
# and create your final submission file.