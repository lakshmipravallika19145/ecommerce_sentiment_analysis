import pandas as pd
import os
import joblib
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
try:
    from src.preprocess import clean_text
except Exception:
    from preprocess import clean_text

CSV = "data/test.csv"

print("📌 Loading dataset...")
df = pd.read_csv(CSV, header=None, names=["rating","summary","review"], dtype=str, low_memory=True)

# Convert rating to numeric safely
df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
df = df.dropna(subset=["rating"])

# Clean text
df["text"] = (df["summary"].fillna("") + " " + df["review"].fillna(""))
df["clean"] = df["text"].apply(clean_text)

# Convert ratings to sentiment classes
df["label"] = df["rating"].apply(lambda r: 0 if r <= 2 else (1 if r == 3 else 2))

print("📌 Balancing dataset...")

# Sample ~3000 per class
NEG = df[df["label"] == 0].sample(3000, replace=True, random_state=42)
NEU = df[df["label"] == 1].sample(3000, replace=True, random_state=42)
POS = df[df["label"] == 2].sample(3000, replace=True, random_state=42)

df_bal = pd.concat([NEG, NEU, POS]).sample(frac=1).reset_index(drop=True)

print(df_bal["label"].value_counts())

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    df_bal["clean"], df_bal["label"],
    test_size=0.2, random_state=42, stratify=df_bal["label"]
)

print("📌 Vectorizing...")
vectorizer = TfidfVectorizer(max_features=6000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

print("📌 Training SVM...")
model = LinearSVC()
model.fit(X_train_vec, y_train)

print("📌 Evaluating...")
pred = model.predict(X_test_vec)
accuracy = accuracy_score(y_test, pred)
report = classification_report(y_test, pred)
conf_matrix = confusion_matrix(y_test, pred)

print("🎉 Accuracy:", accuracy)

# Save model & vectorizer
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/sentiment_model.pkl")
joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")

# Save confusion matrix image
os.makedirs("static/images", exist_ok=True)
plt.figure(figsize=(6, 5))
sns.heatmap(conf_matrix, annot=True, cmap="Blues", fmt="d",
            xticklabels=["Negative","Neutral","Positive"],
            yticklabels=["Negative","Neutral","Positive"])
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("static/images/confusion_matrix.png")
plt.close()

# Save text reports
with open("static/images/accuracy.txt", "w") as f:
    f.write(str(accuracy))

with open("static/images/classification_report.txt", "w") as f:
    f.write(report)

print("📁 Saved evaluation files in static/images/")
