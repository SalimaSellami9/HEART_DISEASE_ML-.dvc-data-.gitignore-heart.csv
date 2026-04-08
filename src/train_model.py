# src/train_model.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib
import mlflow
import mlflow.sklearn
import os

# 1️⃣ Charger les données
df = pd.read_csv("data/heart.csv")

X = df.drop("target", axis=1)
y = df["target"]

# 2️⃣ Split train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3️⃣ Créer et entraîner le modèle
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=5,
    min_samples_split=2,
    random_state=42
)
model.fit(X_train, y_train)

# 4️⃣ Sauvegarder le modèle dans models/
if not os.path.exists("models"):
    os.makedirs("models")

joblib.dump(model, "models/heart_model.pkl")
print("Modèle sauvegardé avec joblib dans models/heart_model.pkl ✅")

# 5️⃣ Enregistrer avec MLflow
mlflow.set_experiment("HeartDisease_Classification")
with mlflow.start_run():
    mlflow.sklearn.log_model(model, "heart_model")
    mlflow.log_metric("accuracy", model.score(X_test, y_test))
print("Modèle et métriques enregistrés avec MLflow ✅")