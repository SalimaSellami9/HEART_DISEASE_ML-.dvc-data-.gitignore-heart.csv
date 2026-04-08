from prometheus_client import start_http_server, Gauge
import time
import pandas as pd
import pickle
from sklearn.metrics import f1_score, roc_auc_score

# Charger modèle
with open("models/heart_model.pkl", "rb") as f:
    model = pickle.load(f)

# Définir les métriques Prometheus
f1_metric = Gauge("heart_model_f1_score", "F1 Score of Heart Disease Model")
auc_metric = Gauge("heart_model_auc_score", "AUC-ROC of Heart Disease Model")

# Lancer le serveur sur le port 8000
start_http_server(8000)
print("Prometheus metrics server running on port 8000")

while True:
    # Charger nouvelles données simulées
    df_new = pd.read_csv("data/heart_new.csv")
    X_new = df_new.drop("target", axis=1)
    y_new = df_new["target"]

    y_pred = model.predict(X_new)
    y_proba = model.predict_proba(X_new)[:,1]

    # Calculer métriques
    f1 = f1_score(y_new, y_pred)
    auc = roc_auc_score(y_new, y_proba)

    # Mettre à jour Prometheus
    f1_metric.set(f1)
    auc_metric.set(auc)

    print(f"Updated metrics -> F1: {f1:.3f}, AUC: {auc:.3f}")

    # Attendre 30s avant la prochaine mise à jour
    time.sleep(30)