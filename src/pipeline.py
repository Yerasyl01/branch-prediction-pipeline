"""
Main pipeline orchestration for batch prediction.
"""

import logging
from typing import List, Dict
import pandas as pd

from config.settings import settings
from src.database import db_manager
from src.features import engineer_features
from src.model import (
    load_model, run_inference, create_prediction_documents,
    train_models, prepare_training_data, save_model
)

logger = logging.getLogger(__name__)


def setup_logging():
    """Configure logging."""
    logging.basicConfig(
        level=getattr(logging, settings.LOG_LEVEL),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(settings.LOGS_DIR / settings.LOG_FILE),
            logging.StreamHandler()
        ]
    )


def run_training_pipeline():
    """Execute the full training pipeline."""
    logger.info("=" * 60)
    logger.info("VACANCY RESPONSE COUNT PREDICTION - TRAINING")
    logger.info("=" * 60)

    # Load data from MongoDB
    logger.info("Loading data from MongoDB...")
    vacancies_data = list(db_manager.vacancies.find())
    industries_data = list(db_manager.industries.find())

    vacancies_df = pd.DataFrame(vacancies_data)
    industries_df = pd.DataFrame(industries_data)

    logger.info(f"  Loaded {len(vacancies_df)} vacancies")
    logger.info(f"  Loaded {len(industries_df)} industry records")

    # Feature engineering
    logger.info("Engineering features...")
    df = engineer_features(vacancies_df, industries_df)

    # Create target
    df['target'] = df['responsesCount'].fillna(0).astype(float)

    # Prepare training data
    X, y, preprocessor_info = prepare_training_data(df)

    # Train models
    model_data = train_models(X, y, preprocessor_info)

    # Save best model
    save_model(model_data, preprocessor_info)

    # Print final results
    logger.info("\n" + "=" * 60)
    logger.info("FINAL RESULTS")
    logger.info("=" * 60)
    for name, metrics in model_data['results'].items():
        marker = " <-- BEST" if name == model_data['best_model_name'] else ""
        logger.info(f"  {name}: MAE={metrics['mae']:.2f}, RMSE={metrics['rmse']:.2f}, RMSLE={metrics['rmsle']:.4f}{marker}")

    logger.info(f"\nBest model ({model_data['best_model_name']}) saved successfully!")
    logger.info(f"Model path: {settings.MODEL_PATH}")


def run_batch_prediction():
    """Execute batch prediction on new vacancies."""
    logger.info("=" * 60)
    logger.info("BATCH PREDICTION PIPELINE - VACANCY RESPONSE COUNT")
    logger.info("=" * 60)

    # Load model
    model_bundle = load_model()

    # Load industries once
    industries_data = list(db_manager.industries.find())
    industries_df = pd.DataFrame(industries_data)

    # Get unpredcted vacancies
    vacancies_data = db_manager.get_unpredicted_vacancies(settings.BATCH_SIZE)

    if not vacancies_data:
        logger.info("No new vacancies to predict")
        return 0

    vacancies_df = pd.DataFrame(vacancies_data)
    logger.info(f"Fetched {len(vacancies_df)} new vacancies for prediction")

    # Feature engineering
    logger.info("Engineering features...")
    df = engineer_features(vacancies_df, industries_df)

    # Run inference
    predictions = run_inference(model_bundle, df)

    # Create prediction documents
    prediction_docs = create_prediction_documents(df, predictions, model_bundle)

    # Save to database
    logger.info(f"Inserting {len(prediction_docs)} predictions...")
    num_saved = db_manager.save_predictions(prediction_docs)

    logger.info(f"Batch prediction complete. Processed {num_saved} vacancies.")
    return num_saved


def main():
    """Main entry point - runs training if model doesn't exist, then batch prediction."""
    setup_logging()

    import os
    if not os.path.exists(settings.MODEL_PATH):
        logger.info("Model not found, running training first...")
        run_training_pipeline()

    run_batch_prediction()


if __name__ == '__main__':
    main()