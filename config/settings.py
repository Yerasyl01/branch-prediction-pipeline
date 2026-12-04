"""
Configuration settings for the batch prediction pipeline.
Loads from .env file with sensible defaults.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env file
env_path = Path(__file__).parent.parent / '.env'
load_dotenv(env_path)


class Settings:
    """Application settings loaded from environment variables."""

    # MongoDB
    MONGO_URI: str = os.getenv('MONGO_URI', 'mongodb://localhost:27017/')
    DB_NAME: str = os.getenv('DB_NAME', 'hh_etl')

    # Collections (mapped to task requirements)
    # Task requires: input_data, predictions tables
    # We use MongoDB collections:
    VACANCIES_COLLECTION: str = os.getenv('VACANCIES_COLLECTION', 'hh_raw_vacancies')
    INDUSTRIES_COLLECTION: str = os.getenv('INDUSTRIES_COLLECTION', 'hh_employer_industries')
    PREDICTIONS_COLLECTION: str = os.getenv('PREDICTIONS_COLLECTION', 'hh_response_predictions')

    # Model
    MODEL_PATH: str = os.getenv('MODEL_PATH', 'models/response_model.joblib')
    MODEL_DIR: str = os.getenv('MODEL_DIR', 'models')

    # Batch Processing
    BATCH_SIZE: int = int(os.getenv('BATCH_SIZE', '1000'))

    # Scheduler
    SCHEDULE_INTERVAL_MINUTES: int = int(os.getenv('SCHEDULE_INTERVAL_MINUTES', '5'))

    # Logging
    LOG_LEVEL: str = os.getenv('LOG_LEVEL', 'INFO')
    LOG_FILE: str = os.getenv('LOG_FILE', 'scheduler.log')

    # Paths
    BASE_DIR: Path = Path(__file__).parent.parent
    DATA_DIR: Path = BASE_DIR / 'data'
    MODELS_DIR: Path = BASE_DIR / 'models'
    NOTEBOOKS_DIR: Path = BASE_DIR / 'notebooks'
    SRC_DIR: Path = BASE_DIR / 'src'
    LOGS_DIR: Path = BASE_DIR / 'logs'

    @classmethod
    def ensure_dirs(cls):
        """Create necessary directories."""
        for dir_path in [cls.MODELS_DIR, cls.DATA_DIR, cls.NOTEBOOKS_DIR, cls.LOGS_DIR]:
            dir_path.mkdir(parents=True, exist_ok=True)


# Global settings instance
settings = Settings()
settings.ensure_dirs()