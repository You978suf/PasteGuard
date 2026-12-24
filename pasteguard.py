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

# Investigate the wrong predictions when requested
if len(sys.argv) > 3 and sys.argv[3] in ["--errors", "--words"]:
    X_eval = vectorizer.transform(eval_texts)
    predictions = model.predict(X_eval)
    probabilities = model.predict_proba(X_eval)
    words = vectorizer.get_feature_names_out()
    classes = list(model.classes_)

    print("\nLogistic Regression mistakes:")
    for i in range(len(eval_texts)):
        if eval_labels[i] != predictions[i]:
            print("\nSample:", i + 1)
            print("Expected:", eval_labels[i])
            print("Predicted:", predictions[i])
            print("Model score:", round(max(probabilities[i]), 3))
            if sys.argv[3] == "--errors":
                print("Text:", eval_texts[i])
            else:
                expected = classes.index(eval_labels[i])
                predicted = classes.index(predictions[i])
                word_scores = []

                # Compare the word weights for the two categories
                for j in X_eval[i].indices:
                    weight = model.coef_[predicted, j] - model.coef_[expected, j]
                    score = float(X_eval[i, j] * weight)
                    word_scores.append((score, words[j]))

                word_scores.sort(reverse=True)
                predicted_words = [word for score, word in word_scores if score > 0]
                expected_words = [word for score, word in reversed(word_scores) if score < 0]

                print("Words supporting prediction:", predicted_words[:5])
                print("Words supporting expected label:", expected_words[:5])

# Optional: classify a new sentence
elif len(sys.argv) > 3:
    text = sys.argv[3]
    prediction = model.predict(vectorizer.transform([text]))
    print("Logistic Regression prediction:", prediction[0])
