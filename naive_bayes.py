import csv
import sys
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, f1_score, classification_report


def load_data(filename):
    texts = []
    labels = []

    with open(filename, encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            texts.append(row["text"])
            labels.append(row["label"])

    return texts, labels


train_file = sys.argv[1] if len(sys.argv) > 1 else "train.csv"

train_texts, train_labels = load_data(train_file)
validation_texts, validation_labels = load_data("validation.csv")

# Convert text into word counts
vectorizer = CountVectorizer()
X_train = vectorizer.fit_transform(train_texts)
X_validation = vectorizer.transform(validation_texts)

# Train the model
model = MultinomialNB()
model.fit(X_train, train_labels)

# Evaluate the model
predictions = model.predict(X_validation)

for text, expected, predicted in zip(
    validation_texts, validation_labels, predictions
):
    if expected != predicted:
        print("Text:", text)
        print("Expected:", expected)
        print("Predicted:", predicted)
        print()

accuracy = accuracy_score(validation_labels, predictions)
macro_f1 = f1_score(validation_labels, predictions, average="macro")

print("Accuracy:", round(accuracy * 100, 2), "%")
print("Macro-F1:", round(macro_f1, 3))
print()
print(classification_report(validation_labels, predictions, zero_division=0))
