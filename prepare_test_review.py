import csv
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from datasets import load_dataset

# Improve only the CONFIDENTIAL part of the existing evaluation dataset.
SOURCE = "sinabis-group/sinabis-10k-synthetic-docx"
INPUT = Path("test_large.csv")
OUTPUT = Path("test_large_review.csv")
SEED = 42
LABELS = ["SAFE", "PII", "SECRET", "CONFIDENTIAL"]

THEMES = {
    "meeting_minutes", "project_proposal", "project_report", "internal_memo",
    "service_contract", "subcontractor_agreement", "purchase_agreement",
    "consulting_agreement", "change_request", "audit_report", "maintenance_report",
    "contract_amendment", "inspection_report", "incident_report", "quote"
}

# Concrete financial or operational information, rather than headings.
FINANCIAL = re.compile(
    r"\b(?:budget|forecast|margin|profit|costs?|prices?|rates?|fees?|"
    r"revenue|expenditure|investment|savings|discount|penalt\w*)\b", re.I
)
AMOUNT = re.compile(
    r"(?:[$€£]\s*\d|\b\d[\d,.]*\s*(?:%|sinabis credits?|"
    r"USD\b|EUR\b|GBP\b|million\b|billion\b))", re.I
)
OPERATIONAL = re.compile(
    r"\b(?:project|prototype|product|procurement|supplier|contract|"
    r"production|manufacturing|system|software|infrastructure|"
    r"technology|deployment|migration|inspection|audit|vulnerabilit\w*|"
    r"defect\w*|failure\w*|root cause|capacity|milestone|restructur\w*)\b",
    re.I
)
ACTION = re.compile(
    r"\b(?:approved|decided|agreed|proposed|allocated|identified|"
    r"selected|rejected|negotiated|cancelled|discovered|failed|"
    r"revealed|recommended|implemented|planned|scheduled|"
    r"requires?|will replace|will transition|will procure|will deploy|"
    r"must undergo|not yet launched)\b", re.I
)
MEASURE = re.compile(
    r"\b\d[\d,.]*\s*(?:hours?|days?|weeks?|months?|units?|engineers?|"
    r"employees?|MW|kW|tonnes?|percent)\b", re.I
)
INTERNAL = re.compile(
    r"\b(?:internal|unreleased|non.public|not for distribution|"
    r"unannounced|proprietary|trade secret|confidential)\b", re.I
)
PERSONAL_OR_SECRET = re.compile(
    r"[\w.+-]+@[\w.-]+\.[a-z]{2,}|\b\d{3}-\d{2}-\d{4}\b|"
    r"\b\d{13,19}\b|"
    r"\b(?:phone|telephone|mobile|passport|employee id|bank account|"
    r"date of birth|password|api[\s_-]*key|access[\s_-]*token|"
    r"private[\s_-]*key)[\"']?\s*[:=]|"
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----", re.I
)
BOILERPLATE = re.compile(
    r"\b(?:definition of confidential information|both parties agree to maintain"
    r"|shall maintain confidentiality|shall not disclose confidential information)\b",
    re.I
)


def read_csv(filename):
    with open(filename, encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        return list(reader), reader.fieldnames


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    text = "".join(c for c in text if unicodedata.category(c) != "Cf")
    return " ".join(re.findall(r"\w+", text))


# Use the same duplicate checks as the previous preparation experiment.
seen = set()
grams_list = []
gram_index = defaultdict(set)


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


def complete_paragraph(text):
    # A paragraph must contain readable prose, not a table heading.
    words = re.findall(r"[A-Za-z]+", text)
    if len(words) < 20 or not 100 <= len(text) <= 2300:
        return False
    if not re.search(r"[.!?][\"')\]]?$", text):
        return False
    return not BOILERPLATE.search(text)


def actual_detail(text):
    finance = FINANCIAL.search(text) and AMOUNT.search(text)
    operations = OPERATIONAL.search(text) and (
        ACTION.search(text) or MEASURE.search(text)
    )
    return bool(finance or operations)


def better_passages(row):
    if row.get("lang") != "en" or row.get("theme") not in THEMES:
        return []

    # The source stores paragraphs, headings and table cells on separate lines.
    # Start from a complete paragraph with a business detail. Include an
    # adjacent complete paragraph when possible to preserve its context.
    lines = [line.strip() for line in row["text"].splitlines() if line.strip()]
    candidates = []
    for i, line in enumerate(lines):
        if not complete_paragraph(line) or not actual_detail(line):
            continue
        if PERSONAL_OR_SECRET.search(line):
            continue

        # Prefer the original surrounding prose when it is also complete.
        passage = line
        if i + 1 < len(lines) and complete_paragraph(lines[i + 1]):
            combined = line + "\n" + lines[i + 1]
            if len(combined) <= 3000 and not PERSONAL_OR_SECRET.search(combined):
                passage = combined

        candidates.append(passage)

    # Prefer explicit internal context, concrete figures, and substantive
    # operational facts. No model predictions are used to select passages.
    def detail_score(passage):
        return (
            2 * bool(INTERNAL.search(passage))
            + 2 * bool(FINANCIAL.search(passage) and AMOUNT.search(passage))
            + bool(MEASURE.search(passage))
            + bool(ACTION.search(passage))
        )

    random.Random(SEED + int(row["idx"])).shuffle(candidates)
    candidates.sort(key=detail_score, reverse=True)
    return candidates


def main():
    if OUTPUT.exists():
        raise FileExistsError("test_large_review.csv already exists. No files changed.")
    for filename in [INPUT, Path("train_large.csv"), Path("test_v2_review.csv")]:
        if not filename.is_file():
            raise FileNotFoundError("Missing: " + str(filename))

    original, fields = read_csv(INPUT)
    counts = Counter(row["label"] for row in original)
    if set(counts) != set(LABELS) or len(set(counts.values())) != 1:
        raise ValueError("The existing evaluation dataset is not balanced.")

    old_confidential = [row for row in original if row["label"] == "CONFIDENTIAL"]
    target = len(old_confidential)
    if not target or any(row["source"] != SOURCE for row in old_confidential):
        raise ValueError("Unexpected confidential source in test_large.csv.")

    revisions = {row["revision"] for row in old_confidential}
    if len(revisions) != 1 or not next(iter(revisions)):
        raise ValueError("Expected one recorded Sinabis source revision.")
    revision = next(iter(revisions))

    # Protect the training data, earlier evaluations and the existing
    # non-confidential rows. The old confidential passages are intentionally
    # not blocked because we are re-extracting them from their source.
    used_ids = set()
    used_groups = set()
    for filename in ["train.csv", "train_v2.csv", "train_large.csv",
                     "validation.csv", "test.csv", "test_v2.csv", "test_v2_review.csv"]:
        if Path(filename).is_file():
            previous, _ = read_csv(filename)
            for row in previous:
                remember(row["text"])
                if row.get("source") == SOURCE:
                    if row.get("source_id"):
                        used_ids.add(str(row["source_id"]))
                    if row.get("source_group"):
                        used_groups.add(str(row["source_group"]))

    for row in original:
        if row["label"] != "CONFIDENTIAL":
            remember(row["text"])

    print("Keeping non-confidential samples:", len(original) - target, flush=True)
    print("Loading original Sinabis revision:", revision, flush=True)
    data = load_dataset(SOURCE, split="train", revision=revision)

    new_confidential = []
    themes = Counter()
    original_documents = 0

    def collect(index, row, original_doc=False):
        nonlocal original_documents
        source_id = str(row["idx"])
        group = str(row.get("blueprint_id") or "")
        theme = row["theme"]

        if source_id in used_ids or (group and group in used_groups):
            return
        if themes[theme] >= 100:
            return

        for passage in better_passages(row):
            if duplicate(passage):
                continue

            # Keep the existing CSV columns and source information.
            item = {field: "" for field in fields}
            item.update({
                "text": passage,
                "label": "CONFIDENTIAL",
                "source": SOURCE,
                "config": "",
                "split": "train",
                "revision": revision,
                "source_row": index,
                "source_id": source_id,
                "source_group": group,
                "source_license": "CC BY 4.0",
                "source_hint": theme + "; complete business passage",
                "review_status": "pending"
            })

            new_confidential.append(item)
            remember(passage)
            used_ids.add(source_id)
            if group:
                used_groups.add(group)
            themes[theme] += 1
            if original_doc:
                original_documents += 1
            return

    # First try to improve each original document, using recorded source IDs.
    old_positions = []
    for row in old_confidential:
        index = int(row["source_row"])
        if not 0 <= index < len(data):
            raise ValueError("A saved source row is outside the original dataset.")
        source_row = data[index]
        if str(source_row["idx"]) != str(row["source_id"]):
            raise ValueError("Source ID does not match the recorded revision.")
        old_positions.append(index)
        collect(index, source_row, original_doc=True)

    print("Improved passages from original documents:", original_documents,
          "/", target, flush=True)

    # If an original document has no suitable prose, use an unused document.
    order = list(range(len(data)))
    random.Random(SEED).shuffle(order)
    old_positions = set(old_positions)
    for index in order:
        if len(new_confidential) == target:
            break
        if index not in old_positions:
            collect(index, data[index])

    if len(new_confidential) != target:
        raise RuntimeError(
            f"Only {len(new_confidential)} of {target} candidates found. "
            "No CSV written. Existing data is unchanged."
        )

    # Replace the confidential rows in place, preserving all other records.
    replacements = iter(new_confidential)
    final = [next(replacements) if row["label"] == "CONFIDENTIAL" else row
             for row in original]

    before = [row for row in original if row["label"] != "CONFIDENTIAL"]
    after = [row for row in final if row["label"] != "CONFIDENTIAL"]
    if before != after or Counter(row["label"] for row in final) != counts:
        raise RuntimeError("The non-confidential data or label balance changed.")

    with OUTPUT.open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(final)

    print("\nCreated:", OUTPUT)
    print("Total:", len(final))
    print("Labels:", dict(counts))
    print("Unchanged SAFE, PII and SECRET samples:", len(before))
    print("Confidential passages from original documents:", original_documents)
    print("Confidential passages from replacement documents:", target - original_documents)
    print("Confidential document types:", dict(themes))
    print("All revised confidential labels still need human review.")
    print("The original dataset, training data and model were not changed.")


if __name__ == "__main__":
    main()
