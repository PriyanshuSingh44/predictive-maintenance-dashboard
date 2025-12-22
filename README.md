# Predictive Maintenance Dashboard

An industry-grade predictive maintenance system using
Support Vector Regression (SVR) trained on NASA CMAPSS
turbofan engine degradation data.

## Features
- Remaining Useful Life (RUL) prediction
- Sensor-based input
- Maintenance alert thresholds
- Cycle vs RUL visualization
- Clean frontend / backend separation

## Tech Stack
- Python
- Scikit-learn
- Streamlit
- NASA CMAPSS Dataset

## How to Run
1. Train model using notebook:
   notebooks/cmapss_svr_training.ipynb

2. Run dashboard:
   streamlit run frontend/app.py