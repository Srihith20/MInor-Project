import os
import pandas as pd
import nltk
import string

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# Download stopwords (run once)
nltk.download('stopwords')

# -------- TRAINING PHASE -------- #

# Load training data
train_df = pd.read_csv("train_emails.csv")

stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = text.split()
    tokens = [stemmer.stem(word) for word in tokens if word not in stop_words]
    return " ".join(tokens)

train_df['clean_text'] = train_df['text'].apply(preprocess_text)

X = train_df['clean_text']
y = train_df['category']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

vectorizer = TfidfVectorizer()
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

# Evaluate
y_pred = model.predict(X_test_tfidf)
print("Model Accuracy:", accuracy_score(y_test, y_pred))

# -------- PREDICTION PHASE -------- #

# Folder containing new email files
EMAIL_FOLDER = "new_emails"

emails = []
filenames = []

for file in os.listdir(EMAIL_FOLDER):
    if file.endswith(".txt"):
        with open(os.path.join(EMAIL_FOLDER, file), "r", encoding="utf-8") as f:
            emails.append(f.read())
            filenames.append(file)

# Convert to DataFrame
new_df = pd.DataFrame({
    "filename": filenames,
    "text": emails
})

# Preprocess & predict
new_df['clean_text'] = new_df['text'].apply(preprocess_text)
vectors = vectorizer.transform(new_df['clean_text'])
new_df['predicted_category'] = model.predict(vectors)

print("\nPredicted Categories for New Emails:")
print(new_df[['filename', 'predicted_category']])
