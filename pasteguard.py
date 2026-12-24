import csv


def classify(text):
    text = text.lower()

    secret_words = ["password", "api key", "token", "pin"]

    confidential_words = [
        "internal", "confidential", "budget",
        "workforce", "unreleased"
    ]

    pii_words = [
        "name", "email", "phone number",
        "address", "date of birth"
    ]

    for word in secret_words:
        if word in text:
            return "SECRET"

    for word in confidential_words:
        if word in text:
            return "CONFIDENTIAL"

    for word in pii_words:
        if word in text:
            return "PII"

    return "SAFE"


# Evaluate the classifier
correct = 0
total = 0

with open("validation.csv", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    for row in reader:
        prediction = classify(row["text"])
        total += 1

        if prediction == row["label"]:
            correct += 1
        else:
            print("Text:", row["text"])
            print("Expected:", row["label"])
            print("Predicted:", prediction)
            print()

accuracy = correct / total

print("Correct:", correct)
print("Total:", total)
print("Accuracy:", round(accuracy * 100, 2), "%")
