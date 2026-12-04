"""
Database connection and operations for the batch prediction pipeline.
"""

from pymongo import MongoClient
from pymongo.database import Database
from pymongo.collection import Collection
from typing import List, Dict, Any, Optional
import logging

from config.settings import settings

logger = logging.getLogger(__name__)


class MongoDBManager:
    """Manages MongoDB connections and operations."""

    def __init__(self, uri: str = None, db_name: str = None):
        self.uri = uri or settings.MONGO_URI
        self.db_name = db_name or settings.DB_NAME
        self._client: Optional[MongoClient] = None
        self._db: Optional[Database] = None

    @property
    def client(self) -> MongoClient:
        if self._client is None:
            self._client = MongoClient(self.uri)
        return self._client

    @property
    def db(self) -> Database:
        if self._db is None:
            self._db = self.client[self.db_name]
        return self._db

    def get_collection(self, name: str) -> Collection:
        """Get a collection by name."""
        return self.db[name]

    def close(self):
        """Close the MongoDB connection."""
        if self._client:
            self._client.close()
            self._client = None
            self._db = None

    # Collection accessors (mapped to task requirements)
    @property
    def vacancies(self) -> Collection:
        """Source vacancies - maps to 'input_data' in task requirements."""
        return self.get_collection(settings.VACANCIES_COLLECTION)

    @property
    def industries(self) -> Collection:
        """Employer industries for feature enrichment."""
        return self.get_collection(settings.INDUSTRIES_COLLECTION)

    @property
    def predictions(self) -> Collection:
        """Model predictions - maps to 'predictions' in task requirements."""
        return self.get_collection(settings.PREDICTIONS_COLLECTION)

    # Data operations
    def get_unpredicted_vacancies(self, batch_size: int = None) -> List[Dict]:
        """
        Get vacancies that haven't been predicted yet.
        Implements anti-join between vacancies and predictions.
        """
        batch_size = batch_size or settings.BATCH_SIZE

        # Get IDs already predicted
        predicted_ids = set(self.predictions.distinct("vacancy_id"))
        logger.info(f"Already predicted: {len(predicted_ids)} vacancies")

        # Query for unpredcted vacancies
        query = {"vacancyId": {"$nin": list(predicted_ids)}} if predicted_ids else {}

        projection = {
            'vacancyId': 1, 'name': 1, 'company.id': 1, 'company.name': 1,
            'compensation': 1, 'area': 1, 'workExperience': 1,
            'employment': 1, 'employmentForm': 1,
            'workFormats': 1, 'workScheduleByDays': 1, 'workingHours': 1,
            'creationTime': 1, 'publicationTime': 1, 'scrapedAt': 1,
            'responsesCount': 1, 'totalResponsesCount': 1,
            'professionalRoleIds': 1, 'vacancyProperties': 1,
            'address': 1
        }

        cursor = self.vacancies.find(query, projection).limit(batch_size)
        return list(cursor)

    def save_predictions(self, predictions: List[Dict]) -> int:
        """Bulk insert predictions."""
        if not predictions:
            return 0

        result = self.predictions.insert_many(predictions)
        logger.info(f"Inserted {len(result.inserted_ids)} predictions")
        return len(result.inserted_ids)

    def get_prediction_stats(self) -> Dict[str, Any]:
        """Get statistics about predictions."""
        stats = {}
        stats['total_predictions'] = self.predictions.count_documents({})
        stats['total_vacancies'] = self.vacancies.count_documents({})
        stats['total_industries'] = self.industries.count_documents({})

        # Prediction value stats
        pipeline = [
            {"$group": {
                "_id": None,
                "avg_pred": {"$avg": "$prediction"},
                "min_pred": {"$min": "$prediction"},
                "max_pred": {"$max": "$prediction"}
            }}
        ]
        pred_stats = list(self.predictions.aggregate(pipeline))
        if pred_stats:
            stats.update(pred_stats[0])

        return stats


# Global instance
db_manager = MongoDBManager()