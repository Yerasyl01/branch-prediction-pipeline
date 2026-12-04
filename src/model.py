"""
Model training, loading, and inference for vacancy response prediction.
"""

import os
import json
import warnings
from datetime import datetime
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb
import lightgbm as lgb

from config.settings import settings
from src.features import (
    FEATURE_COLUMNS, CAT_COLUMNS, NUM_COLUMNS,
    engineer_features, prepare_features_for_inference
)

warnings.filterwarnings('ignore')
logger = None  # Will be set by caller


def set_logger(log):
    global logger
    logger = log


def log_info(msg: str):
    if logger:
        logger.info(msg)
    else:
        print(msg)


def prepare_training_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, Dict]:
    """Prepare features and target for training."""
    log_info("Preparing features for modeling...")

    # Filter existing columns
    available_cols = [c for c in FEATURE_COLUMNS if c in df.columns]
    log_info(f"  Using {len(available_cols)} features")

    X = df[available_cols].copy()
    y = df['target'].copy()

    # Identify categorical and numeric columns
    cat_cols = X.select_dtypes(include=['object']).columns.tolist()
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()

    log_info(f"  Categorical features: {cat_cols}")
    log_info(f"  Numeric features: {len(num_cols)}")

    # Handle missing values
    for col in num_cols:
        X[col] = X[col].fillna(X[col].median())

    for col in cat_cols:
        X[col] = X[col].fillna('unknown').astype(str)

    # Store preprocessing info
    preprocessor_info = {
        'feature_cols': available_cols,
        'cat_cols': cat_cols,
        'num_cols': num_cols,
        'cat_encoders': {},
        'num_scaler': None
    }

    # Encode categorical features
    for col in cat_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        preprocessor_info['cat_encoders'][col] = le

    # Scale numeric features
    scaler = StandardScaler()
    X[num_cols] = scaler.fit_transform(X[num_cols])
    preprocessor_info['num_scaler'] = scaler

    return X, y, preprocessor_info


def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
    """Evaluate model predictions."""
    y_pred = np.maximum(y_pred, 0)  # Ensure non-negative

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    rmsle = np.sqrt(mean_squared_error(np.log1p(y_true), np.log1p(y_pred)))

    return {
        'mae': float(mae),
        'rmse': float(rmse),
        'rmsle': float(rmsle)
    }


def train_models(X: pd.DataFrame, y: pd.Series, preprocessor_info: Dict) -> Dict:
    """Train multiple models and return the best one."""
    log_info("Training models...")

    # Stratified split on target bins
    y_bins = pd.qcut(y, q=5, labels=False, duplicates='drop')
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y_bins
    )

    log_info(f"  Train size: {len(X_train)}, Test size: {len(X_test)}")

    # Transform target (log1p for skewed distribution)
    y_train_log = np.log1p(y_train)
    y_test_log = np.log1p(y_test)

    models = {}
    results = {}

    # 1. DummyRegressor (baseline)
    log_info("  Training DummyRegressor (median)...")
    dummy = DummyRegressor(strategy='median')
    dummy.fit(X_train, y_train_log)
    models['dummy'] = dummy

    pred_log = dummy.predict(X_test)
    pred = np.expm1(pred_log)
    results['dummy'] = evaluate_model(y_test, pred)
    log_info(f"    MAE: {results['dummy']['mae']:.2f}, RMSE: {results['dummy']['rmse']:.2f}, RMSLE: {results['dummy']['rmsle']:.4f}")

    # 2. RandomForest
    log_info("  Training RandomForest...")
    rf = RandomForestRegressor(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=1
    )
    rf.fit(X_train, y_train_log)
    models['random_forest'] = rf

    pred_log = rf.predict(X_test)
    pred = np.expm1(pred_log)
    results['random_forest'] = evaluate_model(y_test, pred)
    log_info(f"    MAE: {results['random_forest']['mae']:.2f}, RMSE: {results['random_forest']['rmse']:.2f}, RMSLE: {results['random_forest']['rmsle']:.4f}")

    # 3. XGBoost
    log_info("  Training XGBoost...")
    xgb_model = xgb.XGBRegressor(
        n_estimators=500,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=1,
        tree_method='hist',
        eval_metric='rmse',
        early_stopping_rounds=50
    )
    xgb_model.fit(
        X_train, y_train_log,
        eval_set=[(X_test, y_test_log)],
        verbose=False
    )
    models['xgboost'] = xgb_model

    pred_log = xgb_model.predict(X_test)
    pred = np.expm1(pred_log)
    results['xgboost'] = evaluate_model(y_test, pred)
    log_info(f"    MAE: {results['xgboost']['mae']:.2f}, RMSE: {results['xgboost']['rmse']:.2f}, RMSLE: {results['xgboost']['rmsle']:.4f}")

    # 4. LightGBM
    log_info("  Training LightGBM...")
    lgb_model = lgb.LGBMRegressor(
        n_estimators=500,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=1,
        verbosity=-1
    )
    lgb_model.fit(
        X_train, y_train_log,
        eval_set=[(X_test, y_test_log)],
        eval_metric='rmse',
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)]
    )
    models['lightgbm'] = lgb_model

    pred_log = lgb_model.predict(X_test)
    pred = np.expm1(pred_log)
    results['lightgbm'] = evaluate_model(y_test, pred)
    log_info(f"    MAE: {results['lightgbm']['mae']:.2f}, RMSE: {results['lightgbm']['rmse']:.2f}, RMSLE: {results['lightgbm']['rmsle']:.4f}")

    # Select best model based on RMSLE
    best_model_name = min(results, key=lambda k: results[k]['rmsle'])
    log_info(f"\n  Best model: {best_model_name} (RMSLE: {results[best_model_name]['rmsle']:.4f})")

    return {
        'models': models,
        'results': results,
        'best_model_name': best_model_name,
        'best_model': models[best_model_name],
        'X_test': X_test,
        'y_test': y_test
    }


def save_model(model_data: Dict, preprocessor_info: Dict):
    """Save model and preprocessor."""
    log_info("Saving model and preprocessor...")

    os.makedirs(settings.MODEL_DIR, exist_ok=True)

    # Save model bundle
    model_bundle = {
        'model': model_data['best_model'],
        'model_name': model_data['best_model_name'],
        'preprocessor': preprocessor_info,
        'results': model_data['results'],
        'feature_cols': preprocessor_info['feature_cols'],
        'trained_at': datetime.now().isoformat()
    }

    joblib.dump(model_bundle, settings.MODEL_PATH)
    log_info(f"  Model saved to {settings.MODEL_PATH}")

    # Save metadata
    metadata = {
        'model_name': model_data['best_model_name'],
        'trained_at': model_bundle['trained_at'],
        'results': model_data['results'],
        'feature_count': len(preprocessor_info['feature_cols']),
        'features': preprocessor_info['feature_cols']
    }

    metadata_path = settings.MODELS_DIR / 'model_metadata.json'
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    log_info(f"  Metadata saved to {metadata_path}")


def load_model(model_path: str = None):
    """Load trained model and preprocessor."""
    path = model_path or settings.MODEL_PATH
    log_info(f"Loading model from {path}")
    return joblib.load(path)


def run_inference(model_bundle: Dict, df: pd.DataFrame) -> np.ndarray:
    """Run model inference on engineered features."""
    model = model_bundle['model']
    preprocessor_info = model_bundle['preprocessor']
    model_name = model_bundle['model_name']

    log_info(f"Running inference with {model_name}...")

    # Prepare features
    X = prepare_features_for_inference(df, preprocessor_info)

    # Predict
    pred_log = model.predict(X)
    predictions = np.expm1(pred_log)
    predictions = np.maximum(predictions, 0)  # Ensure non-negative

    return predictions


def create_prediction_documents(df: pd.DataFrame, predictions: np.ndarray, model_bundle: Dict) -> List[Dict]:
    """Create prediction documents for database storage."""
    model_name = model_bundle['model_name']
    prediction_time = datetime.now()

    prediction_docs = []
    for idx, (_, row) in enumerate(df.iterrows()):
        doc = {
            'vacancy_id': int(row['vacancyId']),
            'vacancy_name': row.get('name', ''),
            'company_id': int(row['company_id']) if row.get('company_id', 0) > 0 else None,
            'prediction': float(predictions[idx]),
            'prediction_timestamp': prediction_time,
            'model_version': model_name,
            'model_trained_at': model_bundle.get('trained_at', ''),
            'features_used': list(df.columns),  # Will be filtered to feature_cols
            'vacancy_age_days': float(row.get('vacancy_age_days', 0)) if not pd.isna(row.get('vacancy_age_days', 0)) else None,
            'actual_responses': int(row.get('responsesCount', 0)) if not pd.isna(row.get('responsesCount', 0)) else None
        }
        prediction_docs.append(doc)

    return prediction_docs