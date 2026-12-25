import ast
import csv
import hashlib
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from datasets import load_dataset
from huggingface_hub import HfApi

# Maximum number of samples per category, not a guaranteed count.
TARGET = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
SEED = 42
OUTPUT = Path("train_large.csv")
LABELS = ["SAFE", "PII", "SECRET", "CONFIDENTIAL"]

GRETEL = "gretelai/gretel-pii-masking-en-v1"
PIILY = "Jwuthrich/piily-dataset"
OASST = "OpenAssistant/oasst1"
DOLLY = "databricks/databricks-dolly-15k"
ROHIT = "Rohit-D/synthetic-confidential-information-injected-business-excerpts"
ELEPHANT = "MorryShah/complex_ner"

LICENSES = {
    GRETEL: "Apache-2.0", PIILY: "CC BY 4.0", OASST: "Apache-2.0",
    DOLLY: "CC BY-SA 3.0", ROHIT: "MIT", ELEPHANT: "CC BY 4.0"
}

original = {label: [] for label in LABELS}
added = {label: [] for label in LABELS}
seen = set()
source_ids = set()
eval_ids = set()
eval_grams = []
gram_index = defaultdict(set)


def normalize(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def trigrams(key):
    words = key.split()
    return set(zip(words, words[1:], words[2:]))


def mark_evaluation(row):
    key = normalize(row["text"])
    seen.add(key)
    grams = trigrams(key)
    index = len(eval_grams)
    eval_grams.append(grams)
    for gram in grams:
        gram_index[gram].add(index)
    if row.get("source") and row.get("source_id"):
        eval_ids.add((row["source"], str(row["source_id"])))


def overlaps_evaluation(key):
    # Compare overlapping word trigrams with earlier evaluation texts.
    grams = trigrams(key)
    hits = Counter()
    for gram in grams:
        hits.update(gram_index.get(gram, ()))

    for index, shared in hits.items():
        other = eval_grams[index]
        union = len(grams) + len(other) - shared
        if union and shared / union >= 0.8:
            return True
        smaller = min(len(grams), len(other))
        if smaller >= 12 and shared / smaller >= 0.9:
            return True
    return False


def count(label):
    return len(original[label]) + len(added[label])


def add(text, label, source, revision, source_id, hint=""):
    text = text.strip()
    if not 12 <= len(text) <= 4000 or count(label) >= TARGET:
        return False
    key = normalize(text)
    identity = (source, str(source_id))
    if not key or key in seen or identity in source_ids or identity in eval_ids:
        return False
    if overlaps_evaluation(key):
        return False

    added[label].append({
        "text": text, "label": label, "source": source, "revision": revision,
        "source_id": str(source_id), "source_license": LICENSES[source],
        "source_hint": hint, "review_status": "auto_label"
    })
    seen.add(key)
    source_ids.add(identity)
    return True


def load_source(name):
    print("\nLoading:", name, flush=True)
    revision = HfApi().dataset_info(name).sha
    if not revision:
        raise RuntimeError("Could not identify source revision")
    data = load_dataset(name, split="train", revision=revision)
    return data.shuffle(seed=SEED), revision


def span_list(value):
    if isinstance(value, dict):
        return [dict(zip(value, values)) for values in zip(*value.values())]
    return value or []


def safe_text(text):
    # Allow questions about passwords, phones and other sensitive topics,
    # but reject obvious disclosures. This screening is not human review.
    pattern = (
        r"[\w.+-]+@[\w.-]+\.[a-z]{2,}|(?:\d[\s().+-]*){7,}|"
        r"\b(?:my|our)\s+(?:name|password|address|phone|ssn|api key)\s+is\b|"
        r"\b(?:password|api[\s_-]*key|access[\s_-]*token)\s*[:=]|"
        r"\b(?:internal only|do not distribute|confidential document)\b"
    )
    return not re.search(pattern, text, re.I)


def get_gretel_label(text, entities):
    if isinstance(entities, str):
        try:
            entities = ast.literal_eval(entities)
        except (ValueError, SyntaxError):
            return None, ""

    labels = set()
    for entity in span_list(entities):
        value = str(entity.get("entity") or "").strip()
        kinds = entity.get("types") or []
        if value and value.casefold() in text.casefold():
            labels.update([kinds] if isinstance(kinds, str) else kinds)

    if labels & {"password", "api_key", "pin"}:
        return "SECRET", ", ".join(sorted(labels))
    if labels & {"email", "phone_number", "street_address", "address",
                 "date_of_birth", "ssn", "national_id", "credit_card_number",
                 "account_number", "user_name"}:
        return "PII", ", ".join(sorted(labels))
    return None, ""


def get_piily_label(row):
    # Only the original, fully annotated English PiiLy documents.
    # The dataset also contains imported corpora with incomplete labels.
    if row.get("source") != "piily" or row.get("language") != "en":
        return None, ""

    labels = set()
    text = row["text"]
    for span in span_list(row["spans"]):
        start, end = span.get("start"), span.get("end")
        if isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= len(text):
            if span.get("label"):
                labels.add(span["label"])

    secret = {"API_KEY_TOKEN", "PASSWORD", "PIN_OR_CODE", "PRIVATE_KEY"}
    personal = {"EMAIL", "PHONE", "STREET_ADDRESS", "DATE_OF_BIRTH",
                "NATIONAL_ID", "PASSPORT_NUMBER", "EMPLOYEE_STUDENT_ID",
                "BANK_ACCOUNT", "PAYMENT_CARD", "HEALTH_ID"}

    if labels & secret:
        return "SECRET", ", ".join(sorted(labels & secret))
    if labels & personal:
        return "PII", ", ".join(sorted(labels & personal))
    return None, ""


def business_excerpt(row):
    business = {"BUSINESS_STRATEGY", "MARKETING_STRATEGY", "TRADE_SECRET",
                "PROPRIETARY_TECHNOLOGY", "SCIENTIFIC_RESEARCH", "MANUFACTURING_PROCESS"}
    personal_or_secret = {"PERSON", "ADDRESS", "ID_NUMBER", "CONTACT_INFO",
                         "BANK_OR_FINANCIAL_ACCOUNT", "PASSWORD_OR_KEY", "USERNAME",
                         "HEALTH", "DEVICE_ID"}

    text = row["text"]
    entities = []
    for entity in span_list(row["entities"]):
        value = normalize(str(entity.get("text") or ""))
        if value:
            entities.append((" " + value + " ", entity.get("type"), value))

    # Use original passages containing annotated business information.
    parts = re.split(r"\n\s*\n", text) + text.splitlines()
    for part in parts:
        part = part.strip()
        if not 70 <= len(part) <= 1500:
            continue
        if not re.search(r"internal|confidential|non.public|unpublished|unreleased|proprietary|trade secret|projected|planned|private", part, re.I):
            continue
        if re.search(r"\b(?:patent(?:ed)?|trademark|respondent|defendants?|court order)\b", part, re.I):
            continue

        key = " " + normalize(part) + " "
        labels = set()
        blocked = False
        for value, kind, plain in entities:
            if value not in key:
                continue
            if kind in personal_or_secret:
                blocked = True
            if kind in business and len(plain.split()) >= 3:
                if plain.replace("_", " ") != kind.lower().replace("_", " "):
                    labels.add(kind)

        if labels and not blocked:
            return part, ", ".join(sorted(labels))
    return None, ""


def main():
    if TARGET < 200:
        raise ValueError("Choose at least 200 samples per category.")
    if OUTPUT.exists():
        raise FileExistsError("train_large.csv already exists; it will not be overwritten.")
    for filename in ["train.csv", "test.csv", "test_v2_review.csv"]:
        if not Path(filename).exists():
            raise FileNotFoundError(filename)

    # Keep every evaluation file separate from the new training data.
    for filename in ["validation.csv", "test.csv", "test_v2.csv", "test_v2_review.csv"]:
        if Path(filename).exists():
            with open(filename, encoding="utf-8-sig", newline="") as file:
                for row in csv.DictReader(file):
                    mark_evaluation(row)

    # Keep the existing 400 training rows.
    with open("train.csv", encoding="utf-8-sig", newline="") as file:
        for i, row in enumerate(csv.DictReader(file)):
            label = row["label"]
            key = normalize(row["text"])
            if key in seen:
                raise ValueError("Existing training text overlaps another row.")
            source = row.get("source", "original")
            source_id = row.get("source_id") or str(i)
            identity = (source, source_id)
            if identity in eval_ids:
                raise ValueError("Existing training source ID overlaps evaluation data.")
            original[label].append({
                "text": row["text"], "label": label, "source": source,
                "revision": row.get("revision", ""), "source_id": source_id,
                "source_license": row.get("source_license") or LICENSES.get(source, ""),
                "source_hint": row.get("source_hint", ""), "review_status": "original"
            })
            seen.add(key)
            source_ids.add(identity)

    base = {label: len(original[label]) for label in LABELS}
    if min(base.values()) == 0 or max(base.values()) >= TARGET:
        raise ValueError("Unexpected original training size: " + str(base))

    # PiiLy adds a different synthetic source for personal data and credentials.
    data, revision = load_source(PIILY)
    for row in data:
        label, hint = get_piily_label(row)
        if label and count(label) < TARGET * 0.6:
            add(row["text"], label, PIILY, revision, row["id"], hint)
    print("Counts after PiiLy:", {label: count(label) for label in LABELS}, flush=True)

    # Add further synthetic PII/SECRET from the original Gretel source.
    data, revision = load_source(GRETEL)
    for row in data:
        label, hint = get_gretel_label(row["text"], row["entities"])
        if label:
            add(row["text"], label, GRETEL, revision, row["uid"], hint)
        if count("PII") == TARGET and count("SECRET") == TARGET:
            break

    # SAFE: mix different sources and do not exclude all security terminology.
    data, revision = load_source(DOLLY)
    for i, row in enumerate(data):
        text = row["instruction"]
        if safe_text(text):
            add(text, "SAFE", DOLLY, revision, hashlib.sha256(text.encode("utf-8")).hexdigest(), "instruction")
        if count("SAFE") >= TARGET * 0.5:
            break

    data, revision = load_source(OASST)
    for row in data:
        if row["lang"] == "en" and row["role"] == "prompter" and not row.get("deleted") and not row.get("synthetic"):
            if safe_text(row["text"]):
                add(row["text"], "SAFE", OASST, revision, row["message_id"], "prompter")
        if count("SAFE") == TARGET:
            break

    # CONFIDENTIAL: use the remaining synthetic business excerpts.
    data, revision = load_source(ROHIT)
    for row in data:
        text = row["Excerpt"]
        source_id = hashlib.sha256(" ".join(text.split()).encode("utf-8")).hexdigest()
        add(text, "CONFIDENTIAL", ROHIT, revision, source_id, "business excerpt")
        if count("CONFIDENTIAL") == TARGET:
            break

    # Add annotated business passages, excluding whole evaluation source IDs.
    # This source is also in the development evaluation set, so the final
    # independent test must use untouched data.
    data, revision = load_source(ELEPHANT)
    subtype_counts = Counter()
    for row in data:
        if (ELEPHANT, str(row["id"])) in eval_ids:
            continue
        text, hint = business_excerpt(row)
        if text:
            # Prevent one annotation subtype from dominating the new examples.
            primary = hint.split(", ")[0]
            if subtype_counts[primary] < TARGET * 0.45:
                if add(text, "CONFIDENTIAL", ELEPHANT, revision, row["id"], hint):
                    subtype_counts[primary] += 1
        if count("CONFIDENTIAL") == TARGET:
            break

    # Use the largest balanced size available from the chosen candidates.
    available = {label: count(label) for label in LABELS}
    balanced = min(available.values())
    print("\nAvailable before balancing:", available)
    if balanced <= max(base.values()):
        raise RuntimeError("Not enough new candidates to expand every category.")

    final = []
    rng = random.Random(SEED)
    for label in LABELS:
        final.extend(original[label])
        # Preserve the previous data, randomly select new candidates.
        final.extend(rng.sample(added[label], balanced - len(original[label])))

    rng.shuffle(final)
    with OUTPUT.open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(final[0]))
        writer.writeheader()
        writer.writerows(final)

    print("Created:", OUTPUT)
    print("Total:", len(final))
    print("Labels:", dict(Counter(row["label"] for row in final)))
    print("Sources:", dict(Counter(row["source"] for row in final)))
    print("Original train and evaluation files were not changed.")
    print("New labels are automatically mapped and need review.")


if __name__ == "__main__":
    main()
