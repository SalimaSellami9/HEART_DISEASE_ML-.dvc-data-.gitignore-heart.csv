from src.data_preprocessing import load_data, clean_data, preprocess_data
from src.train_model import train
from src.evaluate_model import evaluate

# 1 Charger les données
df = load_data("data/heart.csv")

# 2 Nettoyer les données
df = clean_data(df)

# 3 Préparation des données
X_train, X_test, y_train, y_test = preprocess_data(df)

# 4 Entraîner le modèle
model = train(X_train, y_train)

# 5 Évaluation
evaluate(model, X_test, y_test)
from src.data_preprocessing import load_data, clean_data, preprocess_data
from src.train_model import train
from src.evaluate_model import evaluate

df = load_data("data/heart.csv")
df = clean_data(df)
X_train, X_test, y_train, y_test = preprocess_data(df)

model = train(X_train, y_train)
evaluate(model, X_test, y_test)

