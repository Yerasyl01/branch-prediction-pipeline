# Batch Prediction Pipeline - Vacancy Response Count Prediction

A production-ready batch prediction pipeline for predicting the number of responses a job vacancy will receive on HeadHunter Kazakhstan (hh.kz).

## 📋 Task Requirements Mapping

This implementation satisfies the practical task requirements:

| Task Requirement | Implementation |
|------------------|----------------|
| **Data Storage** - `input_data` table with `id` + `features` columns | MongoDB collection `hh_raw_vacancies` (source) → engineered features in `src/features.py` |
| **Data Storage** - `predictions` table with `id`, `prediction`, `prediction_timestamp` | MongoDB collection `hh_response_predictions` |
| **Batch Prediction Script** - connects to DB, reads input, loads model, generates predictions, writes results | `src/pipeline.py` → `predict.py` CLI |
| **Scheduling** - runs periodically (every 5 min) using Python scheduler | `scheduler.py` with APScheduler |

> **Schema Note**: The task specifies generic `input_data` and `predictions` tables. We implement this using MongoDB collections:
> - `input_data` → `hh_raw_vacancies` (source vacancies) + `hh_employer_industries` (enrichment)
> - `predictions` → `hh_response_predictions` (model outputs with metadata)

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- MongoDB running on `localhost:27017`
- Virtual environment (recommended)

### 1. Clone & Setup
```bash
cd batch-prediction-pipeline

# Create virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1  # Windows PowerShell
# source .venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

### 2. Import Data to MongoDB
```bash
# Import the provided JSON data files
# (Srouce: https://github.com/Yerasyl01/HeadHunter-ETL-parser bronze pipeline;
#  area: 40 (Kazakhstan) with 28407 vacancies extracted)

# (Replace with your actual MongoDB import commands. Use version 8.3.4 if it does not import correctly)

# Vacancies collection (input_data)
unzip ./data/hh_etl.hh_raw_vacancies.zip -d ./data/

mongoimport --uri="mongodb://localhost:27017" --db=hh_etl --collection=hh_raw_vacancies --file=data/hh_etl.hh_raw_vacancies.json --jsonArray

# Employer industries (enrichment data)
mongoimport --uri="mongodb://localhost:27017" --db=hh_etl --collection=hh_employer_industries --file=data/hh_etl.hh_employer_industries.json --jsonArray

# Optional: Pre-computed predictions for verification
mongoimport --uri="mongodb://localhost:27017" --db=hh_etl --collection=hh_response_predictions --file=data/hh_etl.hh_response_predictions.json --jsonArray
```

### 3. Configure Environment
```bash
# Copy and edit .env if needed
cp .env.example .env
# Edit MONGO_URI if different from localhost:27017
```

### 4. Run Training
```bash
# Train model (one-time, or re-run to retrain)
python train.py

# Or run full pipeline (trains if model missing, then predicts)
python predict.py
```

### 5. Start Production Scheduler
```bash
# Runs every 5 minutes automatically
python scheduler.py
```

---

## 📁 Project Structure

```
batch-prediction-pipeline/
├── .env                          # Environment configuration
├── .env.example                  # Template for .env
├── requirements.txt              # Python dependencies
├── README.md                     # This file
├── train.py                      # CLI: Train model
├── predict.py                    # CLI: Run batch prediction
├── scheduler.py                  # CLI: Start scheduled predictions
│
├── config/
│   └── settings.py               # Centralized configuration
│
├── src/                          # Main package
│   ├── __init__.py
│   ├── database.py               # MongoDB operations
│   ├── features.py               # Feature engineering
│   ├── model.py                  # Model training & inference
│   └── pipeline.py               # Orchestration
│
├── models/                       # Trained model artifacts
│   ├── response_model.joblib     # Model + preprocessor bundle
│   └── model_metadata.json       # Training metadata
│
├── data/                         # Data files (gitignored)
│   ├── hh_etl.hh_raw_vacancies.json
│   ├── hh_etl.hh_employer_industries.json
│   └── hh_etl.hh_response_predictions.json
│
├── notebooks/                    # Analysis notebooks (for humans)
│   ├── 01_data_exploration.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_model_training.ipynb
│   └── 04_pipeline_monitoring.ipynb
│
├── logs/                         # Runtime logs
    └── scheduler.log
```

---

## 🔧 Configuration

### `.env` File
```ini
# MongoDB
MONGO_URI=mongodb://localhost:27017/
DB_NAME=hh_etl

# Collections
VACANCIES_COLLECTION=hh_raw_vacancies
INDUSTRIES_COLLECTION=hh_employer_industries
PREDICTIONS_COLLECTION=hh_response_predictions

# Model
MODEL_PATH=models/response_model.joblib

# Processing
BATCH_SIZE=1000
SCHEDULE_INTERVAL_MINUTES=5

# Logging
LOG_LEVEL=INFO
LOG_FILE=scheduler.log
```

---

## 🤖 Model Details

### Features (41 total)
| Category | Features |
|----------|----------|
| **Geography** | `area_id`, `area_name` |
| **Industry** | `industry_primary`, `num_industries` |
| **Professional Role** | `primary_role_id`, `num_roles` |
| **Employment** | `employment_type`, `employment_form`, `work_experience_encoded` |
| **Compensation** | `salary_from`, `salary_to`, `currency`, `gross`, `mode`, `frequency`, `has_salary` |
| **Work Format** | `is_remote`, `is_on_site`, `is_field_work` |
| **Schedule** | `primary_schedule` |
| **Hours** | `min_hours`, `max_hours`, `has_flexible` |
| **Vacancy Properties** | `is_premium`, `has_ai_assistant`, `has_neuro_*`, `has_search_*`, `has_auto_renewal`, `is_standard*`, `num_properties` |
| **Company** | `company_trusted`, `company_category`, `company_country_id`, `company_accredited_it`, `company_org_form_id` |
| **Time** | `vacancy_age_days` (critical) |

### Model Comparison
| Model | MAE | RMSE | RMSLE |
|-------|-----|------|-------|
| DummyRegressor (median) | 68.02 | 135.91 | 1.5657 |
| RandomForest | 58.48 | 120.17 | 1.2756 |
| **XGBoost** ⭐ | **55.72** | **113.70** | **1.2205** |
| LightGBM | 56.72 | 116.64 | 1.2345 |

**Production Metrics** (on 4,000+ predictions with actuals):
- MAE: 51.98
- RMSE: 150.09
- RMSLE: 1.0497

---

## 📊 Analysis Notebooks

For interactive exploration and understanding:

| Notebook | Purpose |
|----------|---------|
| `01_data_exploration.ipynb` | Raw data structure, distributions, correlations |
| `02_feature_engineering.ipynb` | Feature creation, transformations, importance |
| `03_model_training.ipynb` | Model comparison, hyperparameters, evaluation |
| `04_pipeline_monitoring.ipynb` | Production monitoring, drift detection, accuracy |

Run with Jupyter:
```bash
pip install jupyter
jupyter lab notebooks/
```

---

## 🔄 Pipeline Flow

```
┌─────────────────┐
│  MongoDB        │
│  hh_raw_        │
│  vacancies      │
└────────┬────────┘
         │
         ▼
┌─────────────────┐     ┌──────────────────┐
│  Feature        │────▶│  Engineer 41     │
│  Engineering    │     │  Features        │
└────────┬────────┘     └────────┬─────────┘
         │                       │
         ▼                       ▼
┌─────────────────┐     ┌──────────────────┐
│  MongoDB        │     │  Model           │
│  hh_employer_   │     │  Inference       │
│  industries     │     │  (XGBoost)       │
└────────┬────────┘     └────────┬─────────┘
         │                       │
         └───────────┬───────────┘
                     ▼
         ┌─────────────────────┐
         │  MongoDB            │
         │  hh_response_       │
         │  predictions        │
         └─────────────────────┘
                     │
                     ▼
         ┌─────────────────────┐
         │  APScheduler        │
         │  (every 5 min)      │
         └─────────────────────┘
```

---

## 🛠️ Development

### Run Tests
```bash
# Verify pipeline end-to-end
python -m pytest tests/ -v  # (if tests added)
```

### Retrain Model
```bash
# Force retrain
rm models/response_model.joblib
python train.py
```

### Monitor Predictions
```bash
# Quick stats
python -c "
from src.database import db_manager
stats = db_manager.get_prediction_stats()
for k, v in stats.items():
    print(f'{k}: {v}')
"
```

---

## 📦 Deployment

### Windows Service (NSSM)
```cmd
nssm install "BatchPredictionPipeline" "C:\path\.venv\Scripts\python.exe" "C:\path\scheduler.py"
nssm set "BatchPredictionPipeline" AppDirectory "C:\path\batch-prediction-pipeline"
nssm start "BatchPredictionPipeline"
```

### Linux systemd
```ini
# /etc/systemd/system/batch-prediction.service
[Unit]
Description=Batch Prediction Pipeline
After=network.target mongod.service

[Service]
Type=simple
User=ubuntu
WorkingDirectory=/path/to/batch-prediction-pipeline
ExecStart=/path/to/.venv/bin/python scheduler.py
Restart=always
Environment=PATH=/path/to/.venv/bin

[Install]
WantedBy=multi-user.target
```

```bash
systemctl daemon-reload
systemctl enable batch-prediction
systemctl start batch-prediction
```

### Docker Deployment

We provide a production-ready `Dockerfile` and `docker-compose.yml` for easy deployment with MongoDB.

#### Files
- `Dockerfile` - Multi-stage build with non-root user
- `docker-compose.yml` - Orchestrates pipeline + MongoDB (+ optional Jupyter)
- `.dockerignore` - Optimizes build context

#### Quick Start with Docker Compose
```bash
# 1. Configure environment
cp .env.example .env
# Edit .env if needed (MONGO_URI will be mongodb://mongodb:27017/ in compose)

# 2. Place your JSON data files in ./data/
#    (hh_etl.hh_raw_vacancies.json, hh_etl.hh_employer_industries.json)
unzip ./data/hh_etl.hh_raw_vacancies.zip -d ./data/

# 3. Start MongoDB only
docker-compose up -d mongodb

# 4. Import data into MongoDB (run once)
# Files are mounted at /import inside the MongoDB container
docker-compose exec mongodb mongoimport \
  --db=hh_etl \
  --collection=hh_raw_vacancies \
  --file=/import/hh_etl.hh_raw_vacancies.json \
  --jsonArray

docker-compose exec mongodb mongoimport \
  --db=hh_etl \
  --collection=hh_employer_industries \
  --file=/import/hh_etl.hh_employer_industries.json \
  --jsonArray

# 5. Build and start pipeline (with MongoDB)
docker-compose up -d --build

# 6. Check logs
docker-compose logs -f batch-prediction

# 7. Stop
docker-compose down

# 8. Optional: Clean up imported JSON files from host ./data/ after successful import
#    (Data is now in MongoDB, source JSON files no longer needed)
rm ./data/hh_etl.hh_raw_vacancies.json ./data/hh_etl.hh_employer_industries.json
```

#### Access Jupyter Lab (for analysis)
```bash
# Start with analysis profile
docker-compose --profile analysis up -d

# Access at http://localhost:8888
```

#### Production Deployment
```bash
# Build image
docker build -t batch-prediction-pipeline .

# Run with external MongoDB
docker run -d --name batch-prediction \
  -v $(pwd)/models:/app/models \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/logs:/app/logs \
  --env-file .env \
  batch-prediction-pipeline
```

#### Docker Compose Services
| Service | Profile | Port | Description |
|---------|---------|------|-------------|
| `mongodb` | always | 27017 | MongoDB database |
| `batch-prediction` | always | - | Main pipeline scheduler |
| `jupyter` | `analysis` | 8888 | Jupyter Lab for notebooks |
