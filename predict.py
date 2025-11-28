# src/predict.py
import joblib
import json
import re
import os

# local import for clean_text (if you have preprocess.py in src)
try:
    from src.preprocess import clean_text
except Exception:
    from preprocess import clean_text

# ----------------------------
# CONFIG - paths (adjust if needed)
MODEL_PATH = os.path.join("models", "sentiment_model.pkl")
VECT_PATH = os.path.join("models", "tfidf_vectorizer.pkl")
SUGGESTIONS_JSON = os.path.join("data", "suggestions_from_test.json")
# ----------------------------

# Load model & vectorizer
model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECT_PATH)

# Load data-driven suggestions
if os.path.exists(SUGGESTIONS_JSON):
    with open(SUGGESTIONS_JSON, "r", encoding="utf-8") as f:
        suggestions_map = json.load(f)
else:
    suggestions_map = {}

# Build a flat keyword->category map (from suggestions_map evidence and default keywords)
# This helps map a review to categories quickly.
category_keywords = {}
for cat, info in suggestions_map.items():
    kws = set()
    # add evidence phrases and split into words
    for ph in info.get("evidence_phrases", []):
        # include whole phrase and its words
        kws.add(ph.lower())
        for token in ph.lower().split():
            if len(token) > 2:
                kws.add(token)
    # fallback: add category name itself
    kws.add(cat)
    category_keywords[cat] = list(kws)

# Neutral detection lists (expandable)
NEUTRAL_KEYWORDS = set([
    "ok","okay","fine","average","moderate","decent","acceptable","fair","so-so","soso",
    "not bad","not great","neither","nothing special","nothing much","just okay","just fine",
    "works fine","works okay","fair enough","meets expectations","meets basic needs",
    "nothing to complain","nothing to complain about","nothing to write home about",
    "satisfactory","adequate","serviceable","passable","functional","not impressive"
])
# compile for fast search
neutral_regex = re.compile("|".join(re.escape(k) for k in sorted(NEUTRAL_KEYWORDS, key=len, reverse=True)), re.IGNORECASE)

# helper: check neutral by keywords/phrases
def is_neutral_by_pattern(text):
    if neutral_regex.search(text):
        return True
    # also simple heuristics: "it's ok", "its ok", "it is ok"
    if re.search(r"\b(i[’']?m not impressed|it is ok|it's ok|it\'s fine|it is fine|just ok)\b", text, re.I):
        return True
    return False

# helper: map review to categories using evidence phrases or keywords
def find_aspects(text):
    text_l = text.lower()
    hits = {}
    for cat, kws in category_keywords.items():
        score = 0
        for kw in kws:
            if len(kw) < 3:
                continue
            if kw in text_l:
                score += 1
        if score > 0:
            hits[cat] = score
    # sort by score desc
    return sorted(hits.items(), key=lambda x: x[1], reverse=True)

# produce suggestions for a review: combine suggestions from matched categories
def produce_suggestions(sentiment, text):
    aspects = find_aspects(text)
    suggestions = []
    details = []
    if sentiment in ("negative","neutral"):
        # for each detected aspect, add data-driven suggestions
        for cat, score in aspects:
            info = suggestions_map.get(cat, {})
            sug_list = info.get("suggestions", [])
            # prefix suggestions with aspect for clarity
            for s in sug_list:
                suggestions.append(f"[{cat}] {s}")
            # add a couple of evidence phrases as 'why' if available
            ev = info.get("evidence_phrases", [])[:3]
            if ev:
                details.append(f"[{cat}] sample customer lines: {ev[:3]}")
        # If no aspects found, fallback to generic suggestions
        if not suggestions:
            suggestions = [
                "Improve product quality and durability.",
                "Improve packaging and delivery experience.",
                "Enhance customer support response time."
            ]
    else:
        suggestions = ["Great review! Thank you. No improvements needed."]
    return suggestions, details

# Main predict function
def predict_sentiment(text):
    cleaned = clean_text(text)
    # quick neutral override
    if is_neutral_by_pattern(cleaned):
        sentiment = "neutral"
        suggestions, details = produce_suggestions("neutral", cleaned)
        return sentiment, suggestions, details

    # ML prediction (assumes labels were encoded as: 2 -> positive, 1 -> negative, 0/other -> negative)
    x = vectorizer.transform([cleaned])
    pred = model.predict(x)[0]
    # adapt to your label scheme:
    # If your model was trained with 3 labels (0,1,2), adjust accordingly.
    if str(pred).lower() in ("2","positive","pos"):
        sentiment = "positive"
    elif str(pred).lower() in ("1","negative","neg"):
        sentiment = "negative"
    else:
        # default mapping
        sentiment = "negative" if int(pred) == 1 else "positive"

    suggestions, details = produce_suggestions(sentiment, cleaned)
    return sentiment, suggestions, details

# When run directly
if __name__ == "__main__":
    review = input("Enter a review: ")
    s, suggestions, details = predict_sentiment(review)
    print("\nSentiment:", s)
    print("Suggestions:")
    for sug in suggestions:
        print(" -", sug)
    if details:
        print("\nContext / evidence:")
        for d in details:
            print(" *", d)
