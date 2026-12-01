# AAVAIL Revenue Forecasting Service

End-to-end AI workflow and Flask API for forecasting AAVAIL revenue for a single country or all countries combined, including automated ingestion, baseline vs. model comparison, performance monitoring, logging, isolated unit tests, and Docker support.

## Run Tests
```bash
./run_tests.sh
python app.py
docker build -t aavail-forecasting:latest .
docker run --rm aavail-forecasting:latest ./run_tests.sh
docker run --rm -p 5000:5000 aavail-forecasting:latest
```