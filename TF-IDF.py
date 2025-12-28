from sklearn.feature_extraction.text import CountVectorizer

documents = [
    "I love NLP",
    "I love machine learning"
]

vectorizer = CountVectorizer()
bow_matrix = vectorizer.fit_transform(documents)

print(vectorizer.get_feature_names_out())
print(bow_matrix.toarray())
