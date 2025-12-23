# 🛠️ Predictive Maintenance Dashboard (SVR)

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Framework-red?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?logo=scikitlearn&logoColor=white)


An industry-aligned machine learning project that predicts the **Remaining Useful Life (RUL)** of a **turbofan aircraft engine** using sensor data.  
The project demonstrates a clean separation between **model training**, **backend inference**, and **frontend visualization**, making it suitable for both learning and real-world deployment.

---

## 📌 Overview

This project focuses on **predictive maintenance**, a critical application of machine learning in industrial and aviation systems.  
Using the **NASA CMAPSS turbofan engine dataset**, the system estimates how many operational cycles remain before an engine requires maintenance.

The project is designed to be:
- Educational
- Explainable
- Industry-oriented

---

## ✅ Key Features

🔍 **Sensor-Based Health Monitoring** – Learn from multi-sensor engine data  
📈 **Model Training** – Train a Support Vector Regression (SVR) model  
🔮 **RUL Prediction** – Estimate remaining operational cycles  
📊 **Visualization Dashboard** – Interactive Streamlit UI with RUL trends  
🚨 **Maintenance Alerts** – Warning & critical thresholds based on RUL  
🏗️ **Clean Architecture** – Separated frontend, backend, and ML notebooks  

---

## 🧾 Dataset

The project uses the **NASA CMAPSS (Commercial Modular Aero-Propulsion System Simulation) dataset**, a benchmark dataset for predictive maintenance research.

**Dataset Characteristics:**
- Multivariate time-series sensor data
- Multiple simulated turbofan engines
- Each engine degrades over operational cycles
- No explicit failure label (RUL must be computed)

🎯 **Goal:**  
Predict the **Remaining Useful Life (RUL)** of an engine in **operational cycles**.

---

## 🧠 Model Used

We use **Support Vector Regression (SVR)** from scikit-learn.

**Why SVR?**
- Handles non-linear relationships well
- Performs effectively on high-dimensional sensor data
- Commonly used in predictive maintenance research

The model is trained using:
- StandardScaler (feature normalization)
- RBF kernel SVR
- Mean Absolute Error (MAE) and R² score for evaluation

---

## 🏗️ Project Architecture

The project follows an **industry-standard structure**:

```text
predictive-maintenance-dashboard/
│
├── frontend/
│   ├── app.py                  # Streamlit frontend (UI + visualization)
│   └── assets/
│       └── style.css            # Custom dashboard styling
│
├── backend/
│   ├── __init__.py
│   ├── inference.py             # Model loading & RUL prediction logic
│   └── config.py                # Thresholds & configuration
│
├── models/
│   └── svr_cmapss.pkl            # Trained SVR model
│
├── notebooks/
│   └── cmapss_svr_training.ipynb # Model training & evaluation
│
├── data/
│   └── cmapss 
|       └── train_FD001.txt    # used for the model training        
│
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

Follow the steps below to run the project locally.

### 🔧 Prerequisites
- Python 3.9+
- pip package manager

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## 🧠 Train the Model (Optional)

```bash
jupyter notebook notebooks/cmapss_svr_training.ipynb
```
This will generate:
```bash
models/svr_cmapss.pkl
```

---

## ▶️ Run the Dashboard

```bash
streamlit run frontend/app.py
```

---

## 📦 Docker Support

This project is fully containerized using Docker, allowing it to run consistently across different environments without manual dependency setup.

---

### 🔧 Prerequisites

- Docker installed on your system  
  👉 https://www.docker.com/products/docker-desktop/

---

### ▶️ Run Using Docker (Recommended)

Pull the pre-built Docker image from Docker Hub:

```bash
docker pull priyanshu3303/pm-dashboard
```
Run this container:
```bash
docker run -p 8501:8501 priyanshu3303/pm-dashboard
```
Open your browser and visit:
```text
http://localhost:8501
```
The streamlit dashboard will start automatically.

---

## 🛑 Stop the Container

To stop the running container, press:
```text
Ctrl+C
```
Or stop it from another terminal:
```bash
docker stop <container_id>
```

---

## Why Docker?

- Eliminates environment setup issues
- Ensures consistent runtime behavior across systems
- Simplifies application sharing and deployment

---

## 
📊 What the Dashboard Shows

- Predicted Remaining Useful Life (RUL)
- Engine health status (Normal / Warning / Critical)
- Degradation curve (Cycle vs RUL)
- User-friendly numeric input fields with valid ranges

---

## 👨‍💻 Author

**Priyanshu Singh**
  📧 Email: priyanshu3303@gmail.com