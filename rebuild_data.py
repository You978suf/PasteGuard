"""Rebuild PasteGuard's three CSV inputs from the frozen row selection."""
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import zipfile
from collections import defaultdict

# Short cache path for the longer source names on Windows.
os.environ.setdefault("HF_DATASETS_CACHE", str(Path.home() / "pg_cache"))


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def variants(text, source):
    # Match the original complete text or the exact excerpt used in the CSV.
    yield text
    if text.strip() != text:
        yield text.strip()
    if source.endswith("/CredDetX"):
        yield from text.splitlines()
    if source.endswith("/complex_ner"):
        for part in re.split(r"\n\s*\n", text) + text.splitlines():
            yield part.strip()
    if source.endswith("synthetic-docx"):
        lines = [s.strip() for s in text.splitlines() if s.strip()]
        yield from lines
        for first, second in zip(lines, lines[1:]):
            yield first + "\n" + second


def source_texts(info):
    name, revision, config, split = info
    if name == "initial_synthetic":
        # Only the original project examples whose checksums match are used.
        for filename in ["train.csv", "train_old.csv"]:
            if Path(filename).exists():
                with open(filename, encoding="utf-8-sig", newline="") as f:
                    for row in csv.DictReader(f):
                        yield row["text"]
        history = subprocess.check_output(["git", "log", "--format=%H", "--", "train.csv"], text=True)
        for commit in history.splitlines():
            data = subprocess.run(["git", "show", commit + ":train.csv"], capture_output=True)
            if data.returncode == 0:
                for row in csv.DictReader(io.StringIO(data.stdout.decode("utf-8-sig"), newline="")):
                    if row.get("text"):
                        yield row["text"]
        return

    from huggingface_hub import hf_hub_download
    from datasets import load_dataset
    if name.endswith("synthetic-ediscovery-testset"):
        path = hf_hub_download(name, "Sinabis_10k_ediscovery_text.zip",
                               revision=revision, repo_type="dataset")
        with zipfile.ZipFile(path) as archive:
            for filename in archive.namelist():
                if filename.endswith(".txt"):
                    try:
                        yield archive.read(filename).decode("utf-8-sig")
                    except UnicodeDecodeError:
                        continue
        return

    data = load_dataset(name, config or None, split=split, revision=revision or "main")
    for row in data:
        for field in ("text", "Excerpt", "instruction", "source_text", "user", "llm_input"):
            if isinstance(row.get(field), str):
                yield row[field]


def main():
    index = json.loads(Path("data_index.json").read_text(encoding="utf-8"))
    missing = defaultdict(set)
    output = {}
    for filename, records in index["files"].items():
        if Path(filename).exists():
            with open(filename, encoding="utf-8-sig", newline="") as f:
                found = [(digest(r["text"]), r["label"]) for r in csv.DictReader(f)]
            if found != [(r[1], r[2]) for r in records]:
                raise SystemExit("Existing input differs. Keep it safe and use a clean clone: " + filename)
            print("Verified", filename, len(records))
            continue
        output[filename] = records
        for source, checksum, *_ in records:
            missing[source].add(checksum)

    texts = {}
    for source, wanted in missing.items():
        info = index["sources"][source]
        print("Reading", info[0], info[3], flush=True)
        for original in source_texts(info):
            for text in variants(original, info[0]):
                checksum = digest(text)
                if checksum in wanted:
                    texts[checksum] = text
                    wanted.remove(checksum)
            if not wanted:
                break
        if wanted:
            raise SystemExit(f"Could not match {len(wanted)} rows from {info[0]}. Check access, the source version and full Git history. No CSV written.")

    for filename, records in output.items():
        with open(filename, "x", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["text", "label", "source", "source_id", "source_hint"])
            for source, checksum, label, hint in records:
                writer.writerow([texts[checksum], label, index["sources"][source][0], checksum, hint])
        print("Rebuilt", filename, len(records))


if __name__ == "__main__":
    main()
