import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_data(path):
    """
    Charger le dataset
    """
    df = pd.read_csv(path)

    print("Shape du dataset :", df.shape)
    print(df.head())

    return df

def clean_data(df):
    """
    Nettoyage des données
    """

    # Vérifier les valeurs manquantes
    print("\nValeurs manquantes :")
    print(df.isnull().sum())

    # Supprimer les doublons
    df = df.drop_duplicates()

    return df

def preprocess_data(df):

    # Séparer X et y
    X = df.drop("target", axis=1)
    y = df["target"]

    # Normalisation
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled,
        y,
        test_size=0.2,
        random_state=42
    )

    return X_train, X_test, y_train, y_test