from gensim.models import Word2Vec

sentences = [
    ["i", "love", "nlp"],
    ["nlp", "is", "amazing"],
    ["i", "love", "machine", "learning"],
    ["machine", "learning", "is", "powerful"]
]

model = Word2Vec(sentences, vector_size=50, window=5, min_count=1, workers=4)

print(model.wv["nlp"])
