from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

texts = [
    "I love this product",
    "This is an amazing experience",
    "I am very happy",
    "I hate this product",
    "This is a bad experience",
    "I am very disappointed"
]

labels = [1, 1, 1, 0, 0, 0]

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(texts)

model = LogisticRegression()
model.fit(X, labels)

test_text = ["This product is awesome"]
test_vector = vectorizer.transform(test_text)

prediction = model.predict(test_vector)

print("Positive" if prediction[0] == 1 else "Negative")
