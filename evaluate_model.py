# src/evaluate_model.py

import joblib
from sklearn.metrics import classification_report, confusion_matrix
from preprocess import load_and_prepare
from feature_extraction import load_vectorizer
from pathlib import Path

def models_dir():
    return Path(__file__).resolve().parents[1] / "models"

def evaluate(path=None):
    df = load_and_prepare(path)
    vect = load_vectorizer()
    model = joblib.load(models_dir() / "sentiment_model.pkl")

    X = vect.transform(df["cleaned"])
    preds = model.predict(X)

    print(classification_report(df["sentiment"], preds))
    print("Confusion matrix:")
    print(confusion_matrix(df["sentiment"], preds))

if __name__ == "__main__":
    evaluate()
