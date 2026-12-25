import csv
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import HfApi

# Create a larger development evaluation set, not a final blind test.
# All labels are candidates until they have been reviewed.
SEED = 42
TARGET = 570
OUTPUT = Path("test_large.csv")
LABELS = ["SAFE", "PII", "SECRET", "CONFIDENTIAL"]

rows = []
seen = set()
old_ids = set()
old_positions = set()
grams_list = []
gram_index = defaultdict(set)


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    text = "".join(c for c in text if unicodedata.category(c) != "Cf")
    return " ".join(re.findall(r"\w+", text))


def trigrams(key):
    words = key.split()
    return set(zip(words, words[1:], words[2:]))


def remember(text):
    key = normalize(text)
    if key in seen:
        return
    seen.add(key)
    grams = trigrams(key)
    index = len(grams_list)
    grams_list.append(grams)
    for gram in grams:
        gram_index[gram].add(index)


def duplicate(text):
    key = normalize(text)
    if not key or key in seen:
        return True

    # Check similar passages, not just identical text.
    grams = trigrams(key)
    hits = Counter()
    for gram in grams:
        hits.update(gram_index.get(gram, ()))

    for index, shared in hits.items():
        other = grams_list[index]
        union = len(grams) + len(other) - shared
        smaller = min(len(grams), len(other))
        if union and shared / union >= 0.8:
            return True
        if smaller >= 10 and shared / smaller >= 0.9:
            return True
    return False


def read_previous_data():
    required = ["train_large.csv", "test_v2_review.csv"]
    for filename in required:
        if not Path(filename).is_file():
            raise FileNotFoundError("Run this inside PasteGuard. Missing: " + filename)

    # Check all existing training and evaluation CSVs from the earlier steps.
    for filename in ["train.csv", "train_v2.csv", "train_large.csv",
                     "validation.csv", "test.csv", "test_v2.csv", "test_v2_review.csv"]:
        if not Path(filename).is_file():
            continue
        with open(filename, encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                remember(row["text"])
                if row.get("source") and row.get("source_id"):
                    old_ids.add((row["source"], str(row["source_id"])))
                if row.get("source") and row.get("revision") and row.get("source_row"):
                    old_positions.add((row["source"], row.get("config", ""),
                                       row.get("split", ""), row["revision"],
                                       str(row["source_row"])))
        print("Checked:", filename, flush=True)


def as_dict(value):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return {}
    return value if isinstance(value, dict) else {}


def spans(value):
    if isinstance(value, dict):
        return [dict(zip(value, values)) for values in zip(*value.values())]
    return value or []


def source_id(row, config, split, index):
    for field in ["id", "uid", "idx"]:
        if row.get(field) is not None and row[field] != "":
            return str(row[field])
    meta = as_dict(row.get("meta"))
    if meta.get("row_id"):
        return str(meta["row_id"])
    return f"{config}:{split}:{index}"


def source_group(row):
    meta = as_dict(row.get("meta"))
    # Keep one item per credential pair or business document blueprint.
    return str(meta.get("group") or row.get("blueprint_id") or "")


def collect(name, config, split, label, count, selector, license_name):
    print("\nLoading:", name, config or "", split, flush=True)
    revision = HfApi().dataset_info(name).sha
    if not revision:
        raise RuntimeError("Could not identify the source revision.")
    data = load_dataset(name, config, split=split, revision=revision)
    order = list(range(len(data)))
    random.Random(SEED).shuffle(order)
    groups = set()

    def used_before(row, index):
        identity = source_id(row, config, split, index)
        old_version_id = as_dict(row.get("meta")).get("v01_id")
        return (
            (name, identity) in old_ids
            or (old_version_id and (name, str(old_version_id)) in old_ids)
            or (name, config or "", split, revision, str(index)) in old_positions
        )

    # Exclude groups containing earlier benchmark records too.
    for index, row in enumerate(data):
        group = source_group(row)
        if group and used_before(row, index):
            groups.add(group)

    added = 0
    for index in order:
        row = data[index]
        group = source_group(row)
        if used_before(row, index) or (group and group in groups):
            continue
        result = selector(row)
        if result is None:
            continue
        text, hint = result
        text = text.strip()
        if not 8 <= len(text) <= 20000 or duplicate(text):
            continue

        rows.append({
            "text": text,
            "label": label,
            "source": name,
            "config": config or "",
            "split": split,
            "revision": revision,
            "source_row": index,
            "source_id": source_id(row, config, split, index),
            "source_group": group,
            "source_license": license_name,
            "source_hint": hint,
            "review_status": "pending"
        })
        remember(text)
        old_ids.add((name, source_id(row, config, split, index)))
        if group:
            groups.add(group)
        if label == "CONFIDENTIAL":
            theme_counts[row["theme"]] += 1
        added += 1
        if added == count:
            break

    print(label, "candidates:", added, "/", count, flush=True)


# Avoid obvious disclosures in SAFE prompts, but allow security terminology.
PERSONAL_VALUE = re.compile(
    r"[\w.+-]+@[\w.-]+\.[a-z]{2,}|"
    r"(?:\d[\s().+\-]*){7,}|"
    r"\b(?:my|our)\s+(?:name|address|phone|ssn)\s+is\b",
    re.I
)
CREDENTIAL_VALUE = re.compile(
    r"\b(?:password|api[\s_-]*key|access[\s_-]*token|secret[\s_-]*key|"
    r"session[\s_-]*cookie)[\"']?\s*[:=]\s*\S|"
    r"\b(?:password|api[\s_-]*key|access[\s_-]*token)\s+is\s+\S|"
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    re.I
)


def safe_text(row):
    text = row.get("user") or row.get("text") or ""
    if not 8 <= len(text) <= 3000:
        return None
    if PERSONAL_VALUE.search(text) or CREDENTIAL_VALUE.search(text):
        return None
    if re.search(r"\b(?:internal only|do not distribute|confidential document)\b", text, re.I):
        return None
    return text, "ordinary request; screened for obvious disclosures"


def annotated_labels(text, annotations):
    labels = set()
    for span in spans(annotations):
        start, end = span.get("start"), span.get("end")
        label = span.get("label")
        if label and isinstance(start, int) and isinstance(end, int):
            if 0 <= start < end <= len(text) and text[start:end].strip():
                labels.add(label)
    return labels


def privacybench_text(row):
    text = row["text"]
    labels = annotated_labels(text, row["ground_truth_spans"])
    strong = {"EMAIL_ADDRESS", "PHONE_NUMBER", "LOCATION_ADDRESS",
              "EMPLOYEE_ID", "ACCOUNT_NUMBER"}
    if labels & strong and not CREDENTIAL_VALUE.search(text):
        return text, ", ".join(sorted(labels))
    return None


def openpii_text(row):
    if row.get("language") != "en":
        return None
    text = row["source_text"]
    labels = annotated_labels(text, row["privacy_mask"])
    strong = {"EMAIL", "TELEPHONENUM", "SOCIALNUM", "PASSPORTNUM",
              "IDCARDNUM", "DRIVERLICENSENUM", "CREDITCARDNUMBER",
              "TAXNUM", "STREET"}
    if labels & strong and not CREDENTIAL_VALUE.search(text):
        return text, ", ".join(sorted(labels))
    return None


def secret_text(row):
    text = row["text"]
    # Use actual annotated synthetic secrets, not placeholders or examples.
    # Never read the source's official test split for model development.
    if "CREDDETX BENCHMARK DATA SHOULD NEVER APPEAR" in text:
        return None
    labels = set()
    for span in spans(row["spans"]):
        attrs = as_dict(span.get("attrs"))
        if attrs.get("is_example") or attrs.get("is_test_name") or attrs.get("is_identifier"):
            continue
        if attrs.get("masked") not in (None, False, "none", ""):
            continue
        if attrs.get("fake_kind") not in (None, False, "none", ""):
            continue
        labels.update(annotated_labels(text, [span]))
    if labels:
        return text, ", ".join(sorted(labels))
    return None


# Use genuine passages from fictional business records.
# Theme metadata is not a CONFIDENTIAL label. Human review is necessary.
BUSINESS_THEMES = {
    "meeting_minutes", "project_proposal", "project_report", "internal_memo",
    "service_contract", "subcontractor_agreement", "purchase_agreement",
    "consulting_agreement", "change_request", "audit_report", "maintenance_report",
    "contract_amendment", "inspection_report", "incident_report", "quote"
}
BUSINESS_DETAIL = re.compile(
    r"\b(?:budget|forecast|margin|profit|costs?|prices?|rates?|fees?|"
    r"revenue|expenditure|investment|savings|discount|valuation|"
    r"negotiat\w*|bid|tender|strategy|roadmap|milestone|"
    r"nonconformit\w*|defect\w*|root cause|risk\w*|"
    r"capacity|performance target|internal decision)\b", re.I
)
CONCRETE_DETAIL = re.compile(
    r"\d|[%€£$]|\b(?:approved|decided|agreed|proposed|"
    r"allocated|reduced|increased|identified|selected|rejected)\b", re.I
)
theme_counts = Counter()


def confidential_text(row):
    theme = row.get("theme", "")
    if row.get("lang") != "en" or theme not in BUSINESS_THEMES:
        return None
    if theme_counts[theme] >= 100:
        return None
    lines = row["text"].splitlines()

    # Look for concrete details, rather than the word "confidential".
    # Keep consecutive lines from the original document.
    candidates = []
    for i, line in enumerate(lines):
        if not BUSINESS_DETAIL.search(line):
            continue
        passage = "\n".join(lines[i:i + 3]).strip()
        if not 80 <= len(passage) <= 1800:
            continue
        if not CONCRETE_DETAIL.search(passage):
            continue
        if PERSONAL_VALUE.search(passage) or CREDENTIAL_VALUE.search(passage):
            continue
        candidates.append(passage)

    if candidates:
        # Deterministic choice based on the source document, not model scores.
        text = random.Random(str(row.get("idx", "")) + str(SEED)).choice(candidates)
        return text, theme + "; suspected nonpublic business detail"
    return None


def main():
    if OUTPUT.exists():
        raise FileExistsError("test_large.csv exists. It will not be overwritten.")
    read_previous_data()

    collect("PolyAI/banking77", None, "test", "SAFE", 200,
            safe_text, "CC BY 4.0")
    collect("clinc/clinc_oos", "plus", "test", "SAFE", 170,
            safe_text, "CC BY 3.0")
    collect("AlicanKiraz0/Cybersecurity-Dataset-v1", None, "train", "SAFE", 200,
            safe_text, "Apache-2.0")

    collect("Tracer-ML/PrivacyBench-Plus", "messages", "train", "PII", 250,
            privacybench_text, "CC BY 4.0")
    collect("Tracer-ML/PrivacyBench-Plus", "documents", "train", "PII", 150,
            privacybench_text, "CC BY 4.0")
    collect("ai4privacy/openpii-masking-mini-10k", None, "train", "PII", 170,
            openpii_text, "CC BY 4.0")

    collect("CobuildX-AI/CredDetX", None, "dev", "SECRET", TARGET,
            secret_text, "CC BY 4.0")

    collect("sinabis-group/sinabis-10k-synthetic-docx", None, "train",
            "CONFIDENTIAL", TARGET, confidential_text, "CC BY 4.0")

    # If filters leave fewer candidates, keep equal class counts.
    counts = Counter(row["label"] for row in rows)
    print("\nAvailable:", {label: counts[label] for label in LABELS})
    balanced = min(TARGET, *(counts[label] for label in LABELS))
    if balanced == 0:
        raise RuntimeError("A category has no valid candidates. No CSV written.")

    rng = random.Random(SEED)
    final = []
    for label in LABELS:
        candidates = [row for row in rows if row["label"] == label]
        final.extend(rng.sample(candidates, balanced))
    rng.shuffle(final)

    with OUTPUT.open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(final[0]))
        writer.writeheader()
        writer.writerows(final)

    print("Created:", OUTPUT)
    print("Total:", len(final))
    print("Labels:", dict(Counter(row["label"] for row in final)))
    print("Sources:", dict(Counter(row["source"] for row in final)))
    if balanced < TARGET:
        print("Note: fewer than 570 candidates were available in at least one category.")
    print("Review all candidate labels, especially CONFIDENTIAL, before evaluation.")
    print("Existing files were not changed. Keep raw sensitive-looking data local.")


if __name__ == "__main__":
    main()
