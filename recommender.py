import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

# Load data
movies = pd.read_csv("movies.csv")
ratings = pd.read_csv("ratings.csv")

# Clean genres
movies["genres"] = movies["genres"].str.replace("|", " ", regex=False)

# ---------- CONTENT-BASED SETUP ----------
tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(movies["genres"])


def recommend(movie_name, n=5):
    # Find movie
    matches = movies[movies["title"].str.contains(movie_name, case=False, na=False)]

    if matches.empty:
        return movies["title"].head(n).tolist()

    movie = matches.iloc[0]
    movie_id = movie["movieId"]

    # ---------- COLLABORATIVE FILTERING ----------
    users = ratings[ratings["movieId"] == movie_id]["userId"]

    if not users.empty:
        candidate_movies = ratings[
            (ratings["userId"].isin(users)) &
            (ratings["movieId"] != movie_id)
        ]

        if not candidate_movies.empty:
            top_movies = (
                candidate_movies
                .groupby("movieId")["rating"]
                .mean()
                .sort_values(ascending=False)
                .head(n)
                .index
            )

            results = movies[movies["movieId"].isin(top_movies)]["title"].tolist()
            if results:
                return results

    # ---------- CONTENT-BASED ----------
    idx = movie.name
    cosine_sim = linear_kernel(
        tfidf_matrix[idx:idx + 1],
        tfidf_matrix
    ).flatten()

    scores = sorted(
        list(enumerate(cosine_sim)),
        key=lambda x: x[1],
        reverse=True
    )[1:n + 1]

    results = [movies.iloc[i[0]]["title"] for i in scores if i[1] > 0]

    if results:
        return results

    # ---------- FINAL FALLBACK (POPULAR MOVIES) ----------
    return movies["title"].head(n).tolist()
