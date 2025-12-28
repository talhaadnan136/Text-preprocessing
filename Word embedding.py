import re
import string
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

nltk.download('punkt')
nltk.download('stopwords')

text = "I LOVE NLP!!! It is amazing in 2025 😊 Visit https://example.com"

text = text.lower()
text = re.sub(r'http\S+|www\S+', '', text)
text = text.translate(str.maketrans('', '', string.punctuation))
text = re.sub(r'\d+', '', text)

tokens = word_tokenize(text)

stop_words = set(stopwords.words('english'))
tokens = [word for word in tokens if word not in stop_words]

stemmer = PorterStemmer()
tokens = [stemmer.stem(word) for word in tokens]

print(tokens)
