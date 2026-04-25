from flask import Flask, render_template, request
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# Load dataset
data = pd.read_csv("products.csv")

# Combine text for ML
data["combined"] = data["name"] + " " + data["category"] + " " + data["description"]

# Convert text to vectors
vectorizer = TfidfVectorizer()
matrix = vectorizer.fit_transform(data["combined"])

# Similarity matrix
similarity = cosine_similarity(matrix)

# Improved recommendation function
def recommend(product):
    if product not in data["name"].values:
        return []

    index = data[data["name"] == product].index[0]
    category = data.iloc[index]["category"]

    # Step 1: Same category products
    same_category = data[data["category"] == category]
    same_category = same_category[same_category["name"] != product]

    # Step 2: If enough products, return random 3
    if len(same_category) >= 3:
        return same_category.sample(3).to_dict(orient="records")

    # Step 3: Otherwise use similarity
    scores = list(enumerate(similarity[index]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    results = []
    for i in scores[1:6]:
        results.append(data.iloc[i[0]])

    return results[:3]

# Home page
@app.route("/")
def home():
    return render_template("index.html", products=data["name"].tolist())

# Recommendation page
@app.route("/recommend", methods=["POST"])
def get_recommendation():
    product = request.form["product"]
    results = recommend(product)
    return render_template("result.html", product=product, results=results)

# Run app
if __name__ == "__main__":
    app.run(debug=True)