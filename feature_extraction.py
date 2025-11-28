# src/feature_extraction.py

from pathlib import Path
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer

def project_root():
    return Path(__file__).resolve().parents[1]

def models_dir():
    d = project_root() / "models"
    d.mkdir(exist_ok=True)
    return d

def extract_features(text_series, max_features=5000):
    vectorizer = TfidfVectorizer(stop_words="english", max_features=max_features)
    X = vectorizer.fit_transform(text_series)
    return X, vectorizer

def save_vectorizer(vectorizer):
    joblib.dump(vectorizer, models_dir() / "tfidf_vectorizer.pkl")

def load_vectorizer():
    return joblib.load(models_dir() / "tfidf_vectorizer.pkl")
