import csv
import hashlib
import re
from collections import Counter
from pathlib import Path

from prepare_data import clean, get_gretel_label, looks_safe, LABELS

TARGET = 50
SEED = 99

GRETEL = "gretelai/gretel-pii-masking-en-v1"
OASST = "OpenAssistant/oasst1"
BUSINESS = "Rohit-D/synthetic-confidential-information-injected-business-excerpts"


def read_csv(filename):
    with open(filename, encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def word_groups(text):
    # Groups of three words help find nearly identical texts.
    words = re.findall(r"\w+", text.lower())

    if len(words) < 3:
        return set(words)

    return set(zip(words, words[1:], words[2:]))


def is_similar(groups, existing_groups):
    for other in existing_groups:
        union = groups | other
        if union and len(groups & other) / len(union) >= 0.8:
            return True

    return False


def load_held_out(name, split, revision):
    from datasets import load_dataset

    data = load_dataset(name, split=split, revision=revision)
    return data.shuffle(seed=SEED)


def main():
    if Path("test.csv").exists():
        raise FileExistsError("test.csv already exists. Keep it unchanged.")

    train_v2 = read_csv("train_v2.csv")
    previous = read_csv("train.csv") + train_v2 + read_csv("validation.csv")

    # Reuse the exact dataset revisions used for training.
    revisions = {}
    for row in train_v2:
        source = row["source"]
        revision = row["revision"]
        if source in revisions and revisions[source] != revision:
            raise ValueError("Multiple revisions found for " + source)
        revisions[source] = revision

    seen = {clean(row["text"]).casefold() for row in previous}
    existing_groups = [word_groups(row["text"]) for row in previous]
    rows = []
    counts = Counter()

    def add(text, label, source, split, source_id):
        text = clean(text)
        key = text.casefold()

        if not text or key in seen or counts[label] >= TARGET:
            return

        groups = word_groups(text)
        if is_similar(groups, existing_groups):
            return

        rows.append({
            "text": text,
            "label": label,
            "source": source,
            "split": split,
            "revision": revisions[source],
            "source_id": source_id,
        })

        seen.add(key)
        existing_groups.append(groups)
        counts[label] += 1

    # PII and SECRET: only the official Gretel test split.
    print("Loading Gretel test split...")
    data = load_held_out(GRETEL, "test", revisions[GRETEL])

    for row in data:
        text = clean(row["text"])
        if not 20 <= len(text) <= 700:
            continue

        label = get_gretel_label(text, row["entities"])
        if label:
            add(text, label, GRETEL, "test", str(row["uid"]))

        if counts["PII"] == TARGET and counts["SECRET"] == TARGET:
            break

    print("PII:", counts["PII"], "| SECRET:", counts["SECRET"])

    # SAFE candidates: OpenAssistant has a validation split, not a test split.
    print("Loading OpenAssistant validation split...")
    data = load_held_out(OASST, "validation", revisions[OASST])

    for row in data:
        if row["lang"] != "en" or row["role"] != "prompter":
            continue

        if row.get("deleted") or row.get("synthetic"):
            continue

        text = clean(row["text"])
        if 20 <= len(text) <= 700 and looks_safe(text):
            add(text, "SAFE", OASST, "validation", str(row["message_id"]))

        if counts["SAFE"] == TARGET:
            break

    print("SAFE:", counts["SAFE"])

    # CONFIDENTIAL: only the official business excerpts test split.
    print("Loading business excerpts test split...")
    data = load_held_out(BUSINESS, "test", revisions[BUSINESS])

    for row in data:
        text = clean(row["Excerpt"])
        if 20 <= len(text) <= 1000:
            source_id = hashlib.sha256(text.encode("utf-8")).hexdigest()
            add(text, "CONFIDENTIAL", BUSINESS, "test", source_id)

        if counts["CONFIDENTIAL"] == TARGET:
            break

    print("CONFIDENTIAL:", counts["CONFIDENTIAL"])

    if any(counts[label] != TARGET for label in LABELS):
        raise RuntimeError("Target not reached. Counts: " + str(dict(counts)))

    with open("test.csv", "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=[
                "text", "label", "source", "split", "revision", "source_id"
            ]
        )
        writer.writeheader()
        writer.writerows(rows)

    print("\nCreated test.csv")
    print("Total:", len(rows))
    for label in LABELS:
        print(label, counts[label])

    print("Review labels before evaluating. Never train on test.csv.")


if __name__ == "__main__":
    main()
