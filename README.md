# ML Model Deployment with FastAPI and Docker

REST API service serving an Iris classification model (`RandomForestClassifier`) built with FastAPI and containerized with Docker.

## Project Structure
- `train.py` — trains the classification model and saves `model.joblib`
- `main.py` — FastAPI application with `GET /` and `POST /predict`
- `model.joblib` — serialized model artifact
- `requirements.txt` — Python dependencies
- `Dockerfile` — container build instructions

## Run Locally
```bash
pip install -r requirements.txt
python train.py
uvicorn main:app --reload
## Batch Prediction Pipeline (Practical Task 7)

Reads rows from the SQLite table `input_data`, predicts with `model.joblib`, and writes results to `predictions` (id, prediction, prediction_timestamp). Runs every 5 minutes (`INTERVAL_MINUTES`).

```bash
python batch_predict.py --once   # single run
python batch_predict.py          # scheduler loop
docker build -f Dockerfile.batch -t batch-predict .
docker run -v batch_data:/data batch-predict
```
