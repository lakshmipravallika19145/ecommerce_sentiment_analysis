from flask import Flask, render_template, request
from src.predict import predict_sentiment

app = Flask(__name__)


@app.route("/", methods=["GET", "POST"])
def home():
    sentiment = None
    suggestions = []
    details = []

    if request.method == "POST":
        review = request.form.get("review_text", "")
        sentiment, suggestions, details = predict_sentiment(review)

    return render_template("index.html",
                           sentiment=sentiment,
                           suggestions=suggestions,
                           details=details)


if __name__ == "__main__":
    app.run(debug=True)
