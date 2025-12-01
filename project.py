import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

df = pd.read_csv("movies_dataset_500.csv")

df['title'] = df['title'].fillna('')
df['genre'] = df['genre'].fillna('')
df['description'] = df['description'].fillna('')

df['combined'] = df['title'] + " " + df['genre'] + " " + df['description']

vectorizer = TfidfVectorizer(stop_words='english')
tfidf_matrix = vectorizer.fit_transform(df['combined'])
similarity = cosine_similarity(tfidf_matrix)

def recommend_by_movie(name):
    name = name.lower()
    matches = df[df['title'].str.lower().str.contains(name)]
    if matches.empty:
        print("Movie not found.")
        return
    index = matches.index[0]
    scores = list(enumerate(similarity[index]))
    sorted_scores = sorted(scores, key=lambda x: x[1], reverse=True)
    count = 0
    for i, s in sorted_scores:
        if i != index:
            print(df.loc[i, 'title'])
            count += 1
        if count == 10:
            break

def recommend_by_genre(genre):
    genre = genre.lower()
    results = df[df['genre'].str.lower().str.contains(genre)]
    if results.empty:
        print("Genre not found.")
        return
    titles = results['title'].head(10)
    for t in titles:
        print(t)

print("Movie Recommendation System Ready")

while True:
    q = input("Enter movie or genre (or 'exit'): ")
    if q.lower() == "exit":
        break
    if df['title'].str.lower().str.contains(q.lower()).any():
        recommend_by_movie(q)
    elif df['genre'].str.lower().str.contains(q.lower()).any():
        recommend_by_genre(q)
    else:
        print("No matching movie or genre found.")