import csv
import sys
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report


def load_data(filename):
    texts = []
    labels = []

    with open(filename, encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            texts.append(row["text"])
            labels.append(row["label"])

    return texts, labels


# Choose the training and evaluation files
train_file = sys.argv[1] if len(sys.argv) > 1 else "train.csv"
eval_file = sys.argv[2] if len(sys.argv) > 2 else "validation.csv"

train_texts, train_labels = load_data(train_file)
eval_texts, eval_labels = load_data(eval_file)

if set(train_texts) & set(eval_texts):
    raise ValueError("Training and evaluation texts overlap.")

print("Training samples:", len(train_texts))
print("Evaluation samples:", len(eval_texts))


def evaluate(name, vectorizer, model):
    # Convert text to numbers
    X_train = vectorizer.fit_transform(train_texts)
    X_eval = vectorizer.transform(eval_texts)

    # Train the model
    model.fit(X_train, train_labels)

    # Make predictions
    train_predictions = model.predict(X_train)
    predictions = model.predict(X_eval)

    # Calculate the results
    print("\nModel:", name)
    print("Training accuracy:", round(accuracy_score(train_labels, train_predictions) * 100, 2), "%")
    print("Evaluation accuracy:", round(accuracy_score(eval_labels, predictions) * 100, 2), "%")
    print("Macro-F1:", round(f1_score(eval_labels, predictions, average="macro"), 3))
    missed_sensitive = 0
    false_alarms = 0

    for expected, predicted in zip(eval_labels, predictions):
        if expected != "SAFE" and predicted == "SAFE":
            missed_sensitive += 1
        elif expected == "SAFE" and predicted != "SAFE":
            false_alarms += 1

    print("Missed sensitive texts:", missed_sensitive)
    print("False alarms:", false_alarms)
    print(classification_report(eval_labels, predictions, zero_division=0))

    return model


# Compare the three methods
evaluate("CountVectorizer + Naive Bayes", CountVectorizer(), MultinomialNB())
evaluate("TF-IDF + Naive Bayes", TfidfVectorizer(), MultinomialNB())

vectorizer = TfidfVectorizer()
model = evaluate("TF-IDF + Logistic Regression", vectorizer,
                 LogisticRegression(max_iter=1000, random_state=42))

# Optional: classify a new sentence
if len(sys.argv) > 3:
    text = sys.argv[3]
    prediction = model.predict(vectorizer.transform([text]))
    print("Logistic Regression prediction:", prediction[0])
