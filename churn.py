
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
import os

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from fastapi import FastAPI
import uvicorn

# --------------------------------------------------
# STEP 1: CREATE NEW DATA (Telecom Churn)
# --------------------------------------------------
data = {
    "tenure": [1, 5, 10, 24, 36, 2, 8, 48, 60, 3],
    "monthly_charges": [70, 80, 65, 90, 100, 75, 85, 60, 55, 95],
    "total_charges": [70, 400, 650, 2100, 3600, 150, 680, 3000, 3300, 285],
    "churn": [1, 1, 0, 0, 0, 1, 1, 0, 0, 1]
}

df = pd.DataFrame(data)

X = df[["tenure", "monthly_charges", "total_charges"]]
y = df["churn"]

# --------------------------------------------------
# STEP 2: TRAIN MODEL + TRACK WITH MLFLOW
# --------------------------------------------------
mlflow.set_experiment("telecom_churn_prediction")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

with mlflow.start_run():
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)

    mlflow.log_param("model", "LogisticRegression")
    mlflow.log_metric("accuracy", acc)

    mlflow.sklearn.log_model(
        model,
        artifact_path="model",
        registered_model_name="ChurnModel"
    )

    print("Training completed")
    print("Accuracy:", acc)

# --------------------------------------------------
# STEP 3: LOAD LATEST MODEL (NO RUN_ID)
# --------------------------------------------------
model = mlflow.sklearn.load_model(
    "models:/ChurnModel/Latest"
)

# --------------------------------------------------
# STEP 4: FASTAPI FOR PREDICTION
# --------------------------------------------------
app = FastAPI(title="Telecom Churn Prediction API")

@app.post("/predict")
def predict(tenure: int, monthly_charges: float, total_charges: float):
    data = np.array([[tenure, monthly_charges, total_charges]])
    prediction = model.predict(data)
    return {
        "churn_prediction": int(prediction[0])
    }

# --------------------------------------------------
# STEP 5: RUN SERVER (DISABLED IN CI)
# --------------------------------------------------
if __name__ == "__main__":
    if os.environ.get("CI") != "true":
        uvicorn.run(
            "mlops_churn_end_to_end:app",
            host="127.0.0.1",
            port=8000,
            reload=True
        )