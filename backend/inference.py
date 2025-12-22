import pickle
import numpy as np

MODEL_PATH = "models/svr_cmapss.pkl"

# Load trained model
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# Mean feature values from CMAPSS training data
SENSOR_MEANS = np.array([
    0.0, 0.0, 0.0,        # op_1, op_2, op_3
    518.67, 641.82, 1589.70, 1400.60, 14.62,
    21.61, 554.36, 2388.06, 9046.19,
    1.30, 47.47, 521.66, 2388.02,
    8138.62, 8.42, 0.03, 392, 2388, 100, 0.03, 0.01
])

def predict_rul_simple(engine_age, temperature, vibration, load):
    """
    Industry-style RUL prediction with degradation penalties
    """

    # ---- Base prediction from ML model ----
    features = SENSOR_MEANS.copy()
    features[0] = load
    features[1] = load * 0.8
    features[4] = temperature
    features[5] = temperature
    features[9] = vibration
    features[13] = vibration

    base_rul = float(model.predict(features.reshape(1, -1))[0])

    # ---- Degradation penalties ----
    age_penalty = engine_age * 0.15
    temp_penalty = max(0, temperature - 600) * 0.08
    vibration_penalty = vibration * 0.6
    load_penalty = load * 30

    adjusted_rul = base_rul - (
        age_penalty +
        temp_penalty +
        vibration_penalty +
        load_penalty
    )

    return max(adjusted_rul, 0)