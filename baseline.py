import csv
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

LABELS = ["SAFE", "PII", "SECRET", "CONFIDENTIAL"]


# The original keyword classifier from Experiment 1.
# Only the evaluation code has been updated to use the new held-out data.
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


def read_data(filename):
    with open(filename, encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    text = "".join(c for c in text if unicodedata.category(c) != "Cf")
    return " ".join(re.findall(r"\w+", text))


def trigrams(key):
    words = key.split()
    return set(zip(words, words[1:], words[2:]))


def check_overlap(final_rows):
    # Check the final set against the data already used in the project.
    # Do not print the actual personal or credential values.
    for filename in ["train_large.csv", "test_large_review.csv"]:
        if not Path(filename).is_file():
            raise FileNotFoundError("Run inside PasteGuard. Missing: " + filename)

    keys = [normalize(row["text"]) for row in final_rows]
    if not all(keys) or len(set(keys)) != len(keys):
        raise ValueError("Empty or duplicate text in the final dataset.")

    grams = [trigrams(key) for key in keys]
    key_index = {key: i for i, key in enumerate(keys)}
    gram_index = defaultdict(set)
    for i, group in enumerate(grams):
        for gram in group:
            gram_index[gram].add(i)

    def overlapping_indices(text):
        key = normalize(text)
        matched = set()
        if key in key_index:
            matched.add(key_index[key])

        current = trigrams(key)
        hits = Counter()
        for gram in current:
            hits.update(gram_index.get(gram, ()))

        for index, shared in hits.items():
            other = grams[index]
            union = len(current) + len(other) - shared
            smaller = min(len(current), len(other))
            if union and shared / union >= 0.8:
                matched.add(index)
            elif smaller >= 10 and shared / smaller >= 0.9:
                matched.add(index)
        return matched

    # Check for near duplicates within the final set as well.
    overlaps = []
    for i, row in enumerate(final_rows):
        for j in overlapping_indices(row["text"]):
            if j > i:
                overlaps.append(("final_test.csv", final_rows[i]["source_id"],
                                 final_rows[j]["source_id"]))

    for filename in [
        "train.csv", "train_v2.csv", "train_large.csv",
        "validation.csv", "test.csv", "test_v2.csv", "test_v2_review.csv",
        "test_large.csv", "test_large_review.csv"
    ]:
        if not Path(filename).is_file():
            continue

        for row in read_data(filename):
            for i in overlapping_indices(row["text"]):
                overlaps.append((filename, final_rows[i]["source_id"]))

        print("Checked:", filename)

    if overlaps:
        print("\nPotential overlap found. Review the IDs before evaluating:")
        for item in overlaps[:30]:
            print(*item)
        raise ValueError("Overlap check failed. No evaluation performed.")

    print("No exact or near-duplicate overlap found by these checks.")


def main():
    check_only = "--check-only" in sys.argv[1:]
    filenames = [arg for arg in sys.argv[1:] if arg != "--check-only"]
    filename = filenames[0] if filenames else "final_test.csv"

    rows = read_data(filename)
    counts = Counter(row["label"] for row in rows)
    if set(counts) != set(LABELS) or len(set(counts.values())) != 1:
        raise ValueError("Unexpected label balance.")

    print("Final samples:", len(rows))
    print("Labels:", dict(counts))
    pending = sum(row.get("review_status") == "pending" for row in rows)
    print("Labels marked pending:", pending)

    check_overlap(rows)

    if check_only:
        print("Check complete. Model predictions were not run.")
        return

    actual = [row["label"] for row in rows]
    predicted = [classify(row["text"]) for row in rows]
    missed = sum(a != "SAFE" and p == "SAFE" for a, p in zip(actual, predicted))
    false_alarms = sum(a == "SAFE" and p != "SAFE" for a, p in zip(actual, predicted))

    print("\nModel: Original keyword baseline")
    print("Accuracy:", round(accuracy_score(actual, predicted) * 100, 2), "%")
    print("Macro-F1:", round(f1_score(actual, predicted, average="macro"), 3))
    print("Missed sensitive texts:", missed)
    print("False alarms:", false_alarms)
    print(classification_report(actual, predicted, zero_division=0))
    print("Confusion matrix:", LABELS)
    print(confusion_matrix(actual, predicted, labels=LABELS))


if __name__ == "__main__":
    main()
