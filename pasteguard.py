import csv
import re
from pathlib import Path
from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics import classification_report, confusion_matrix


def main():
    # 1. Read the sentences and their correct answers.
    train_texts, train_labels = load_data("train_large.csv")
    test_texts, test_labels = load_data("test_large_review.csv")

    # 2. Make sure the same text is not in both files.
    training_examples = set(train_texts)

    for text in test_texts:
        if text in training_examples:
            raise ValueError("Training and evaluation texts overlap.")

    # 3. Clean the texts. Keep the originals for the email and password rules.
    clean_train = []
    for text in train_texts:
        clean_text = preprocess(text)
        clean_train.append(clean_text)

    clean_test = []
    for text in test_texts:
        clean_text = preprocess(text)
        clean_test.append(clean_text)

    # Two messages can become the same when we replace their email addresses.
    check_clean_texts(clean_train, clean_test)

    # 4. Turn the words into numbers. We already made the text lowercase.
    vectorizer = TfidfVectorizer(lowercase=False)

    # Learn the words and their weights from the training file.
    train_features = vectorizer.fit_transform(clean_train)

    # Use those same words and weights for the test file.
    test_features = vectorizer.transform(clean_test)

    # 5. Teach the model which label goes with each training example.
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(train_features, train_labels)

    # 6. Ask the model to predict a label for each text.
    train_predictions = model.predict(train_features)
    test_predictions = model.predict(test_features)

    # 7. Check each prediction using the original text.
    final_train = apply_rules(train_texts, train_predictions)
    final_test = apply_rules(test_texts, test_predictions)

    # 8. Compare the final predictions with the correct answers.
    show_results(train_labels, final_train, test_labels, final_test)

    # 9. Check which mistakes the rules fixed or caused.
    show_errors(test_labels, test_predictions, final_test)

    # 10. Optional. Put a sentence between the quotes to try it.
    sentence = ""

    if sentence != "":
        clean_sentence = preprocess(sentence)

        # The model expects a list, even for one sentence.
        features = vectorizer.transform([clean_sentence])
        predictions = model.predict(features)
        model_label = predictions[0]

        final_label = check_one_text(sentence, model_label)
        print("ML prediction:", model_label)
        print("Final prediction:", final_label)


def load_data(filename):
    texts = []
    labels = []

    # Look for the CSV file in the same folder as this Python file.
    folder = Path(__file__).resolve().parent
    file_path = folder / filename

    with open(file_path, encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file)

        for row in rows:
            text = row["text"]
            label = row["label"]

            texts.append(text)
            labels.append(label)

    print("Loaded", filename, "-", len(texts), "samples")
    return texts, labels


# Both the cleaning step and the email rule use this pattern.
EMAIL_PATTERN = r"[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}"


def preprocess(text):
    text = re.sub(EMAIL_PATTERN, " email_token ", text)
    text = text.lower()

    return text


def check_clean_texts(clean_train, clean_test):
    # A set keeps one copy of each text.
    training_examples = set(clean_train)
    test_examples = set(clean_test)
    shared_count = 0

    for text in test_examples:
        if text in training_examples:
            shared_count += 1

    if shared_count > 0:
        print("Shared texts after preprocessing:", shared_count)


def apply_rules(texts, predictions):
    final_predictions = []

    # The text and its prediction have the same position in both lists.
    for i in range(len(texts)):
        text = texts[i]
        model_label = predictions[i]

        final_label = check_one_text(text, model_label)
        final_predictions.append(final_label)

    return final_predictions


def check_one_text(text, model_label):
    # Rule 1. A message with personal details may also contain a password.
    if model_label == "PII":
        if has_credential(text):
            return "SECRET"

    # Rule 2. The model may have missed an email address.
    if model_label == "SAFE":
        email = re.search(EMAIL_PATTERN, text)
        if email is not None:
            return "PII"

    # If neither rule applies, keep the model's answer.
    return model_label


def has_credential(text):
    # This pattern has three parts. It finds a field name, a separator
    # and a value. Only the value is returned for us to check.
    pattern = r"""
        # 1. Field name. The words can have spaces, underscores or hyphens.
        \b(?:
            password
          | new[\s_-]*password
          | password[\s_-]*hash
          | api[\s_-]*key
          | reset[\s_-]*token
          | access[\s_-]*token
          | client[\s_-]*secret
        )\b

        # 2. A colon, an equals sign or a quote before the value.
        ["']?\s*
        (?:[:=]\s*["']?|["'])

        # 3. The value itself.
        ([^\s"',;}\]]+)
    """

    # IGNORECASE accepts both 'Password' and 'password'.
    # VERBOSE lets us write the pattern on several lines with comments.
    values = re.findall(pattern, text, re.IGNORECASE | re.VERBOSE)

    for value in values:
        if looks_like_credential(value):
            return True

    return False


def looks_like_credential(value):
    if len(value) < 8:
        return False

    # Skip placeholders such as your_password.
    placeholders = [
        "<", "[", "{", "your_", "your-", "example",
        "placeholder", "redacted", "replace_me"
    ]

    lower_value = value.lower()
    for start in placeholders:
        if lower_value.startswith(start):
            return False

    # Look for a letter and at least one digit or accepted symbol.
    has_letter = False
    has_digit_or_symbol = False

    for character in value:
        if character.isalpha():
            has_letter = True

        if character.isdigit():
            has_digit_or_symbol = True

        if character in "@#$%^&*_-+=/":
            has_digit_or_symbol = True

    if has_letter and has_digit_or_symbol:
        return True

    return False


def show_results(train_labels, final_train, test_labels, final_test):
    train_accuracy = accuracy_score(train_labels, final_train)
    test_accuracy = accuracy_score(test_labels, final_test)
    macro_f1 = f1_score(test_labels, final_test, average="macro")

    train_percent = round(train_accuracy * 100, 2)
    test_percent = round(test_accuracy * 100, 2)

    print("Training accuracy:", train_percent, "%")
    print("Evaluation accuracy:", test_percent, "%")
    print("Macro-F1:", round(macro_f1, 3))

    report = classification_report(test_labels, final_test, zero_division=0)
    print(report)

    labels = ["SAFE", "PII", "SECRET", "CONFIDENTIAL"]
    matrix = confusion_matrix(test_labels, final_test, labels=labels)

    print("Confusion matrix (rows = actual, columns = predicted):", labels)
    print(matrix)


def show_errors(test_labels, model_predictions, final_predictions):
    total_mistakes = 0
    missed_sensitive = 0
    false_alarms = 0
    fixed_by_rules = 0
    caused_by_rules = 0

    # Counter starts the count for each type of mistake at zero.
    mistakes = Counter()
    examples = {}

    for i in range(len(test_labels)):
        correct_label = test_labels[i]
        model_label = model_predictions[i]
        final_label = final_predictions[i]

        # Did a rule fix a wrong answer or change a correct one?
        if model_label != correct_label and final_label == correct_label:
            fixed_by_rules += 1

        if model_label == correct_label and final_label != correct_label:
            caused_by_rules += 1

        # A miss means a sensitive text was marked SAFE.
        if correct_label != "SAFE" and final_label == "SAFE":
            missed_sensitive += 1

        # A false alarm means a safe text was marked sensitive.
        if correct_label == "SAFE" and final_label != "SAFE":
            false_alarms += 1

        if final_label != correct_label:
            total_mistakes += 1
            mistake = correct_label + " -> " + final_label
            mistakes[mistake] += 1

            # Save one example number. Do not print the private text.
            if mistake not in examples:
                sample_number = i + 1
                examples[mistake] = f"sample {sample_number}, model predicted {model_label}"

    print("\nTotal mistakes:", total_mistakes)
    print("Missed sensitive texts:", missed_sensitive)
    print("False alarms:", false_alarms)
    print("Mistakes fixed by rules:", fixed_by_rules)
    print("New mistakes caused by rules:", caused_by_rules)

    # Show the most frequent mistakes first.
    for mistake, count in mistakes.most_common():
        example = examples[mistake]
        print(f"{mistake}: {count} ({example})")


# Start the program here.
if __name__ == "__main__":
    main()
