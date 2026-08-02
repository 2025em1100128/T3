# Mini Production ML System - Employee Attrition Risk Scoring

Predicts which employees are at risk of leaving (binary classification), built
as a small but complete production ML system: batch ingestion, a shared
feature module (train/serve parity), a training pipeline with a promotion
gate, a FastAPI serving endpoint, and monitoring/retraining logic.

Dataset: IBM HR Analytics Employee Attrition (reused from an earlier course
project, `Apex2_Final_Submission/`).

See `artifacts/Design_Doc.pdf` for the full write-up (problem framing, feature
design, model comparison, serving pattern, monitoring plan, incident scenario,
trade-offs). `demo/architecture_diagram.png` and `demo/screenshot_*.png` are
referenced there.

## Setup

```
pip install -r requirements.txt
```

## Run the pipeline end to end

```
# 1. Ingest the historical + simulated new-batch data into the training table
python src/ingest.py

# 2. Train baseline (Logistic Regression) vs candidate (XGBoost), apply the
#    promotion gate, save the promoted model + eval report
python src/train.py

# 3. Serve the promoted model (run from src/ so its relative imports resolve)
cd src && uvicorn api:app --reload --port 8000
# in another terminal, from the project root:
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @<record>.json

# 4. Latency benchmark against the running API
python src/benchmark_latency.py --n 100

# 5. Data quality / drift check on the newest incoming batch
python monitoring/drift_check.py

# 6. Retraining trigger logic (example scenarios)
python monitoring/retrain_trigger.py
```

## Tests

```
python -m pytest tests/ -v
```

## Project layout

```
data/               historical + incoming batch CSVs, training table, ingest log
src/                features.py (shared train/serve module), ingest.py, train.py,
                    api.py, benchmark_latency.py, config.py, diagram/screenshot generators
models/             saved baseline + candidate + promoted model artifacts
artifacts/eval/     eval_report.json, training run log
artifacts/          Design_Doc.pdf
monitoring/         drift_check.py, retrain_trigger.py
tests/              pytest suite for features, API, retrain trigger
demo/               architecture diagram + screenshot artifacts
```
