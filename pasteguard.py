import csv
import sys
import re
from sklearn.feature_extraction.text import TfidfVectorizer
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


def has_credential(text):
    # Look for credential fields followed by a value
    fields = r'password|new[\s_-]*password|password[\s_-]*hash|api[\s_-]*key|reset[\s_-]*token|access[\s_-]*token|client[\s_-]*secret'
    pattern = rf'''\b(?:{fields})\b["']?\s*(?:[:=]\s*["']?|["'])([^\s"',;}}\]]+)'''

    for value in re.findall(pattern, text, re.IGNORECASE):
        # Ignore common placeholders
        if value.startswith(("<", "[", "{")):
            continue
        if value.lower().startswith(("your_", "your-", "example", "placeholder", "redacted", "replace_me")):
            continue

        # Require a value with letters and digits or symbols
        has_letter = any(char.isalpha() for char in value)
        has_number_or_symbol = any(char.isdigit() or char in "@#$%^&*_-+=/" for char in value)

        if len(value) >= 8 and has_letter and has_number_or_symbol:
            return True

    return False


def apply_rule(text, prediction):
    # Give SECRET priority only when the model predicts PII
    if prediction == "PII" and has_credential(text):
        return "SECRET"
    return prediction


# Choose the training and evaluation files
train_file = sys.argv[1] if len(sys.argv) > 1 else "train.csv"
eval_file = sys.argv[2] if len(sys.argv) > 2 else "validation.csv"

train_texts, train_labels = load_data(train_file)
eval_texts, eval_labels = load_data(eval_file)

if set(train_texts) & set(eval_texts):
    raise ValueError("Training and evaluation texts overlap.")

print("Training samples:", len(train_texts))
print("Evaluation samples:", len(eval_texts))

# Convert text to numbers and train the model
vectorizer = TfidfVectorizer()
X_train = vectorizer.fit_transform(train_texts)
X_eval = vectorizer.transform(eval_texts)

model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train, train_labels)

# Apply the rule to the model predictions
train_predictions = [
    apply_rule(text, prediction)
    for text, prediction in zip(train_texts, model.predict(X_train))
]

model_predictions = model.predict(X_eval)
predictions = [
    apply_rule(text, prediction)
    for text, prediction in zip(eval_texts, model_predictions)
]

missed_sensitive = 0
false_alarms = 0
rule_changes = 0
fixed_mistakes = 0
new_mistakes = 0

for expected, before, after in zip(eval_labels, model_predictions, predictions):
    if expected != "SAFE" and after == "SAFE":
        missed_sensitive += 1
    elif expected == "SAFE" and after != "SAFE":
        false_alarms += 1

    if before != after:
        rule_changes += 1
        if before != expected and after == expected:
            fixed_mistakes += 1
        elif before == expected and after != expected:
            new_mistakes += 1

print("\nModel: TF-IDF + Logistic Regression + Credential Rule")
print("Training accuracy:", round(accuracy_score(train_labels, train_predictions) * 100, 2), "%")
print("Evaluation accuracy:", round(accuracy_score(eval_labels, predictions) * 100, 2), "%")
print("Macro-F1:", round(f1_score(eval_labels, predictions, average="macro"), 3))
print("Missed sensitive texts:", missed_sensitive)
print("False alarms:", false_alarms)
print("Rule changes:", rule_changes)
print("Mistakes fixed by rule:", fixed_mistakes)
print("New mistakes caused by rule:", new_mistakes)
print(classification_report(eval_labels, predictions, zero_division=0))

# Optional: investigate incorrect predictions
if len(sys.argv) > 3 and sys.argv[3] in ["--errors", "--words"]:
    words = vectorizer.get_feature_names_out()
    classes = list(model.classes_)

    print("\nHybrid mistakes:")
    for i in range(len(eval_texts)):
        if eval_labels[i] != predictions[i]:
            print("\nSample:", i + 1)
            print("Expected:", eval_labels[i])
            print("ML prediction:", model_predictions[i])
            print("Final prediction:", predictions[i])

            if sys.argv[3] == "--errors":
                print("Text:", eval_texts[i])
            elif model_predictions[i] == eval_labels[i]:
                print("The rule changed a correct ML prediction.")
            else:
                expected = classes.index(eval_labels[i])
                predicted = classes.index(model_predictions[i])
                word_scores = []

                for j in X_eval[i].indices:
                    weight = model.coef_[predicted, j] - model.coef_[expected, j]
                    score = float(X_eval[i, j] * weight)
                    word_scores.append((score, words[j]))

                word_scores.sort(reverse=True)
                predicted_words = [word for score, word in word_scores if score > 0]
                expected_words = [word for score, word in reversed(word_scores) if score < 0]

                print("Words supporting ML prediction:", predicted_words[:5])
                print("Words supporting expected label:", expected_words[:5])

# Optional: classify a new sentence
elif len(sys.argv) > 3:
    text = sys.argv[3]
    prediction = model.predict(vectorizer.transform([text]))[0]
    print("ML prediction:", prediction)
    print("Final prediction:", apply_rule(text, prediction))
