# src/train_model.py

import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from preprocess import load_and_prepare
from feature_extraction import extract_features, save_vectorizer, models_dir

def train_and_save(path=None):
    print("Loading and preparing dataset...")
    df = load_and_prepare(path)
    print("Rows:", len(df))

    X, vectorizer = extract_features(df["cleaned"])
    y = df["sentiment"]

    save_vectorizer(vectorizer)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Training model...")
    model = LogisticRegression(max_iter=500)
    model.fit(X_train, y_train)

    joblib.dump(model, models_dir() / "sentiment_model.pkl")

    preds = model.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, preds))
    print(classification_report(y_test, preds))

if __name__ == "__main__":
    train_and_save()
