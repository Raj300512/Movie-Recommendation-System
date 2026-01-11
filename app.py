from flask import Flask, render_template, request
from recommender import recommend
import pandas as pd

app = Flask(__name__)

movies = pd.read_csv("movies.csv")
movie_titles = movies["title"].tolist()

@app.route("/", methods=["GET", "POST"])
def home():
    recommendations = []
    movie = ""

    if request.method == "POST":
        movie = request.form.get("movie")
        recommendations = recommend(movie)
        print("FROM FLASK:", recommendations)

    return render_template(
        "index.html",
        recommendations=recommendations,
        movie=movie,
        movie_titles=movie_titles
    )

if __name__ == "__main__":
    app.run(debug=True)
