import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os

DATA = os.path.join("recommender", "data", "netflix_titles.csv")
df = pd.read_csv(DATA)
df['cast'] = df['cast'].fillna('')
df['director'] = df['director'].fillna('')
df['country'] = df['country'].fillna('')
df['listed_in'] = df['listed_in'].fillna('')
df['description'] = df['description'].fillna('')
df['content'] = df['title'] + " " + df['cast'] + " " + df['director'] + " " + df['listed_in'] + " " + df['description']
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(df['content'])
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
df = df.reset_index()
def recommend(title, top_n=5):
    if title not in df['title'].values:
        return ["Movie not found in dataset."]
    
    idx = df[df['title'] == title].index[0]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1: top_n+1]
    movie_indices = [i[0] for i in sim_scores]
    
    return df['title'].iloc[movie_indices].tolist()
