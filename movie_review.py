# Movie Review Sentiment Analysis - Improved Version
# By Bhavani Rampelli

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

reviews = [
    "I loved this movie, amazing acting",
    "Best movie ever, must watch",
    "Superb story and great songs",
    "I enjoyed every minute",
    "Fantastic film, loved it",
    "This movie is good, I liked it",
    "Great movie, awesome experience",
    "Good story, good acting",
    "Awesome movie, very entertaining",
    "Excellent movie, wonderful",
    "I hated this movie, waste of time",
    "Worst movie ever, boring",
    "Bad acting and poor story",
    "I did not like this film",
    "Very boring, I slept",
    "This movie is bad, I hated it",
    "Poor movie, not good",
    "Terrible film, waste of money",
    "Boring movie, very bad",
    "Disappointing movie, not worth watching"
]
labels = [1,1,1,1,1,1,1,1,1,1, 0,0,0,0,0,0,0,0,0,0]

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(reviews)
model = MultinomialNB()
model.fit(X, labels)

print("--- Movie Review Checker ---")
text = input("Enter your movie review: ")
result = model.predict(vectorizer.transform([text]))

if result[0] == 1:
    print("Result: Positive - Audience Loved It!")
else:
    print("Result: Negative - Audience Did Not Like It!")
