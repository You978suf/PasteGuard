import ast
import csv
import hashlib
import re
from collections import Counter

# Sources:
# Gretel: https://huggingface.co/datasets/gretelai/gretel-pii-masking-en-v1
# Apache 2.0
# OpenAssistant: https://huggingface.co/datasets/OpenAssistant/oasst1
# Apache 2.0
# Rohit-D: https://huggingface.co/datasets/Rohit-D/synthetic-confidential-information-injected-business-excerpts
# MIT

TARGET = 100
SEED = 42
LABELS = ["SAFE", "PII", "SECRET", "CONFIDENTIAL"]

PII_TYPES = {
    "name", "first_name", "last_name", "email", "phone_number",
    "street_address", "address", "date_of_birth", "ssn",
    "national_id", "credit_card_number", "account_number", "user_name"
}

SECRET_TYPES = {"password", "api_key", "pin"}


def clean(text):
    return " ".join(text.split())


def load_source(name):
    from datasets import load_dataset
    from huggingface_hub import HfApi

    revision = HfApi().dataset_info(name).sha
    if not revision:
        raise RuntimeError("Could not identify dataset revision: " + name)

    data = load_dataset(name, split="train", revision=revision)
    data = data.shuffle(seed=SEED)
    return data, revision


def get_gretel_label(text, entities):
    if isinstance(entities, str):
        try:
            entities = ast.literal_eval(entities)
        except (ValueError, SyntaxError):
            return None

    if not isinstance(entities, list):
        return None

    found_types = set()

    for item in entities:
        if not isinstance(item, dict):
            continue

        value = clean(str(item.get("entity", "")))
        types = item.get("types", [])

        if isinstance(types, str):
            types = [types]

        # Only count an annotation if its value occurs in the text.
        if value and value.casefold() in text.casefold():
            found_types.update(types)

    # A credential is more sensitive than personal information.
    if found_types & SECRET_TYPES:
        return "SECRET"

    if found_types & PII_TYPES:
        return "PII"

    return None


def looks_safe(text):
    # This is only a first screening step, not a proof of safety.
    pattern = (
        r"@|https?://|www\.|\b\d{6,}\b|"
        r"\b(?:\d[\s().-]*){7,}|"
        r"\b(password|passwd|secret|token|api[ _-]?key|"
        r"confidential|private|ssn|passport|phone|address|"
        r"my name|my email|date of birth|birthday)\b"
    )
    return not re.search(pattern, text, re.IGNORECASE)


def main():
    rows = []
    counts = Counter()
    seen = set()

    # Do not use validation examples for training.
    with open("validation.csv", encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            seen.add(clean(row["text"]).casefold())

    def add(text, label, source, revision, source_id):
        text = clean(text)
        key = text.casefold()

        if not text or key in seen or counts[label] >= TARGET:
            return

        rows.append({
            "text": text,
            "label": label,
            "source": source,
            "revision": revision,
            "source_id": source_id,
        })

        seen.add(key)
        counts[label] += 1

    # Keep our original 20 training examples.
    with open("train.csv", encoding="utf-8-sig", newline="") as file:
        for i, row in enumerate(csv.DictReader(file)):
            add(row["text"], row["label"], "initial_synthetic", "v1", str(i))

    # Gretel: synthetic personal information and credentials.
    name = "gretelai/gretel-pii-masking-en-v1"
    print("Loading Gretel...")
    data, revision = load_source(name)

    for row in data:
        text = clean(row["text"])
        if not 20 <= len(text) <= 700:
            continue

        label = get_gretel_label(text, row["entities"])
        if label:
            add(text, label, name, revision, str(row["uid"]))

        if counts["PII"] == TARGET and counts["SECRET"] == TARGET:
            break

    print("PII:", counts["PII"], "| SECRET:", counts["SECRET"])

    # OpenAssistant: human-written English prompts.
    name = "OpenAssistant/oasst1"
    print("Loading OpenAssistant...")
    data, revision = load_source(name)

    for row in data:
        if row["lang"] != "en" or row["role"] != "prompter":
            continue

        if row.get("deleted") or row.get("synthetic"):
            continue

        text = clean(row["text"])
        if 20 <= len(text) <= 700 and looks_safe(text):
            add(text, "SAFE", name, revision, str(row["message_id"]))

        if counts["SAFE"] == TARGET:
            break

    print("SAFE:", counts["SAFE"])

    # Synthetic business excerpts that contain confidential information.
    name = "Rohit-D/synthetic-confidential-information-injected-business-excerpts"
    print("Loading confidential business excerpts...")
    data, revision = load_source(name)

    for row in data:
        text = clean(row["Excerpt"])
        if 20 <= len(text) <= 700:
            source_id = hashlib.sha256(text.encode("utf-8")).hexdigest()
            add(text, "CONFIDENTIAL", name, revision, source_id)

        if counts["CONFIDENTIAL"] == TARGET:
            break

    print("CONFIDENTIAL:", counts["CONFIDENTIAL"])

    # Stop instead of silently saving an incomplete or unbalanced dataset.
    if any(counts[label] != TARGET for label in LABELS):
        raise RuntimeError("Target not reached. Counts: " + str(dict(counts)))

    with open("train_v2.csv", "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=["text", "label", "source", "revision", "source_id"]
        )
        writer.writeheader()
        writer.writerows(rows)

    print("\nCreated train_v2.csv")
    print("Total:", len(rows))
    for label in LABELS:
        print(label, counts[label])

    print("Review the added examples before committing the dataset.")


if __name__ == "__main__":
    main()
