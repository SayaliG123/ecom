from flask import Flask, render_template, request, session, redirect, url_for
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)
app.secret_key = "secret123"  # needed for cart (session)

# Load data
data = pd.read_csv("products.csv")

# Combine text
data["combined"] = data["name"] + " " + data["category"] + " " + data["description"]

# ML
vectorizer = TfidfVectorizer()
matrix = vectorizer.fit_transform(data["combined"])
similarity = cosine_similarity(matrix)

def recommend(product):
    if product not in data["name"].values:
        return []

    index = data[data["name"] == product].index[0]
    category = data.iloc[index]["category"]

    same_category = data[(data["category"] == category) & (data["name"] != product)]
    same_category = same_category.drop_duplicates(subset="name")

    if len(same_category) >= 3:
        return same_category.sample(3).to_dict(orient="records")

    scores = list(enumerate(similarity[index]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    results = []
    for i in scores[1:6]:
        results.append(data.iloc[i[0]])

    return results[:3]

# Routes
@app.route("/")
def home():
    return render_template("index.html", products=data["name"].tolist())

@app.route("/recommend", methods=["POST"])
def get_recommendation():
    product = request.form["product"]
    results = recommend(product)
    return render_template("result.html", product=product, results=results)

# 🔍 Search feature
@app.route("/search", methods=["POST"])
def search():
    query = request.form["query"].lower()
    results = data[data["name"].str.lower().str.contains(query)]
    return render_template("result.html", product=query, results=results.to_dict(orient="records"))

# 🛒 Add to cart
@app.route("/add_to_cart/<name>")
def add_to_cart(name):
    cart = session.get("cart", [])
    cart.append(name)
    session["cart"] = cart
    return redirect(url_for("view_cart"))

# 🛒 View cart
@app.route("/cart")
def view_cart():
    cart = session.get("cart", [])
    items = data[data["name"].isin(cart)]
    return render_template("cart.html", items=items.to_dict(orient="records"))

if __name__ == "__main__":
    app.run(debug=True)