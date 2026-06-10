#contentfilteringtechnique

import pandas as pd
movies = pd.read_csv("movies_metadata.csv")
print(movies.head())


from sklearn.feature_extraction.text import TfidfVectorizer
tfidf = TfidfVectorizer(stop_words = "english")

movies["overview"] = movies["overview"].fillna("")

tfidfmatrix = tfidf.fit_transform(movies['overview'])
print(tfidfmatrix.shape)

print(tfidf.get_feature_names_out()[39000:39005])

from sklearn.metrics.pairwise import linear_kernel
cosinessimilarity = linear_kernel(tfidfmatrix, tfidfmatrix)