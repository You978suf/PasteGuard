# PasteGuard

**InvoSpark · Machine learning lane**

I built a command-line tool for someone who wants to check English text before sharing it. It returns one label: `SAFE`, `PII` (personal information), `SECRET` (credentials) or `CONFIDENTIAL` (internal business material). The user decides what to do with the warning. There is no clipboard monitoring, automatic blocking or hosted service.

On the same 200 held-out samples, PasteGuard got **129 correct** and the original keyword classifier got **122 correct**. The main tradeoff was ten fewer missed sensitive texts and seven more false alarms. I would use this as a demonstration only. A SAFE prediction is not permission to share a document.

## Run the demo

Use a full Git clone with history, Python **3.11.9** and an internet connection to install packages and download the published sources. Run these commands from the repository root in PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe rebuild_data.py
.\.venv\Scripts\python.exe baseline.py final_test_revised.csv --check-only
.\.venv\Scripts\python.exe baseline.py final_test_revised.csv
.\.venv\Scripts\python.exe pasteguard.py train_large.csv final_test_revised.csv
.\.venv\Scripts\python.exe pasteguard.py train_large.csv final_test_revised.csv "contact = ops@rivergate.example"
```

The last command trains, prints the evaluation and classifies the quoted input. The input is a generic example mailbox from [CredDetX](https://huggingface.co/datasets/CobuildX-AI/CredDetX), row `cdx-v02-03916`. I labelled it SAFE. The observed output was:

```text
ML prediction: PII
Final prediction: PII
```

This is a failure case. The final system flagged every one of the 15 generic mailbox examples. The classifier had already flagged all 15 before the email rule ran. The rule fixed 15 other cases and introduced no new errors on this particular test. Do not use private text in command arguments or paste raw examples into public issues.

## Requirements and evidence

These are review checks for the submitted version. I did not record a minimum accuracy target before training.

| Check | Status | Evidence |
|---|---|---|
| Train on a separate split and return a single label for a new input | Complete | [Model and inference](pasteguard.py), demo above |
| Compare two approaches on the same 200 rows | Complete | [Keyword baseline](baseline.py) and Experiment 12 below |
| Check for duplicate or closely matching text | Passed the implemented checks | The check-only command found no matches in the available earlier files |
| Detect sensitive text without excessive false alarms | Partial | 34 misses among 150 sensitive texts and 16 false alarms among 50 SAFE texts |
| Provide the data selection, input integrity checks and setup | Provided | [Data index](data_index.json), [rebuild script](rebuild_data.py), [versions](requirements.txt) |
| Confirm the labels independently | Partial | The original review flags still said pending. Review was informal, without a second annotator. |

## Architecture and decisions

```mermaid
flowchart LR
  A[Published sources and project seed rows] --> B[Rebuild by SHA-256]
  B --> C[Training CSV]
  B --> D[Validation or held-out CSV]
  C --> E[Fit TF-IDF vocabulary and logistic regression]
  D --> F[Transform with training vocabulary]
  G[New user text] --> F
  E --> F
  F --> H[Predict one class]
  H --> I[Credential rule then email rule]
  I --> J[Final label]
  D --> K[Keyword baseline]
  J --> L[Compare with expected labels for evaluation]
  K --> L
```

- The CSV interface uses UTF-8 with `text` and `label`. Source metadata is used for analysis. It is excluded from model features.
- The baseline looks for fixed substrings in priority order SECRET, CONFIDENTIAL, PII, then SAFE. It requires no training.
- I chose word TF-IDF and logistic regression because I could inspect which words influenced errors and run the workflow locally. Adding two-word phrases reduced accuracy from 95.5% to 95% on the earlier 200-row development set.
- The vectorizer uses scikit-learn defaults, lowercase word unigrams and L2 normalization. Only training text is used to learn the vocabulary and IDF. Logistic regression uses `max_iter=1000`, `random_state=42` and other defaults from the recorded package version. Dataset sampling used seed 42.
- A credential pattern can change PII to SECRET. An email match can change SAFE to PII. These rules came from inspecting validation errors. They cannot assign several labels to the same input.

## Model card and data

**Intended use.** Local review of English text. The model trains from scratch on each run. No pretrained model, saved weights, GPU or external inference service is required. The machine needs enough memory for the downloaded data and sparse feature matrix. The first rebuild needs disk space for the Hugging Face cache.

**Compute recorded during the submission check.** Windows 10, CPU Intel64 Family 6 Model 183 Stepping 1, GenuineIntel, 28 logical processors. The final model command with the example took 3.03 seconds including training, evaluation and Python startup. Hardware and cache state affect this time.

| File | Role | Samples | Each class |
|---|---|---:|---:|
| `train_large.csv` | Fit vocabulary and model | 9,124 | 2,281 |
| `test_large_review.csv` | Validation and error analysis | 1,992 | 498 |
| `final_test_revised.csv` | Held-out comparison | 200 | 50 |

Earlier small tests and the 1,992-row set informed development. I treated them as validation data. The final test used published external examples. The training set retained 20 early project examples marked `initial_synthetic`. It was not entirely external. The final test used 85 AdvPIIBench rows, 65 CredDetX rows and 50 Sinabis eDiscovery documents. The split called train by a publisher can still be held out from PasteGuard training.

**Preparation.** Source annotations and filters provided candidate labels. SAFE prompts were screened for obvious disclosures. Credential and personal spans were mapped to project classes. Business passages came from the original documents. The final set used separate CredDetX test groups, one variant per selected AdvPIIBench prompt and document family, duplicate and thread information from Sinabis. Before evaluation I replaced ten questionable SAFE email lines and two ambiguous confidential documents. I did not use model scores to choose replacements.

**Leakage checks.** The check script normalizes case, Unicode, spacing and punctuation. It compares exact text and sets of three-word sequences, flagging Jaccard similarity of at least 0.8 or 90% containment when the smaller set has at least ten sequences. It also checks within the held-out set. These checks can miss paraphrases and related templates. Some publishers occur across splits. Some final examples contain more than one type of sensitive data.

**Reconstruction.** The [index](data_index.json) stores the order, source version, SHA-256 of each UTF-8 text, label and PII analysis tags. It contains no sample text. The rebuild script matches the selected rows against the published versions and the original project rows in Git history. It recreates the fields needed by the evaluation, not every original metadata column. It checks existing files instead of overwriting them. It is a replay of the selected records, not a fresh random split. Data availability and permissions depend on the source publishers.

If an input fails verification, keep the original files and use a clean full clone. Check version access and retry the download. If duplicate detection fails, inspect the reported IDs before scoring. Missing or malformed inputs stop the workflow. For an uncertain prediction, keep the content private and review it manually.

## Experiment 12 — Held-out results

I kept the classifier and rules fixed and ran both programs on the same 200 texts. I used macro-F1 because it gives each class the same weight. A miss means sensitive text was labelled SAFE. A false alarm means SAFE text was flagged. Confusing two sensitive classes is a classification error, even if the text was still flagged.

| Measure | Keyword baseline | PasteGuard |
|---|---:|---:|
| Correct | 122/200 | 129/200 |
| Accuracy | 61.0% | 64.5% |
| Macro-F1 | 0.589 | 0.643 |
| Missed sensitive texts | 44 | 34 |
| False alarms | 9 | 16 |
| SAFE recall | 82% | 68% |
| PII recall | 18% | 38% |
| SECRET recall | 70% | 96% |
| CONFIDENTIAL recall | 74% | 56% |

I caught 48 of 50 secrets, but 30 of 50 PII examples were marked SAFE. Of the 50 confidential documents, 15 were labelled PII and five SECRET. The model may be giving too much weight to details such as email addresses inside long documents. That is a possible explanation, not a proven cause.

The final system scored 99.01% on training data, 84.99% on the larger validation set and 64.5% on this test. The sources and text formats changed. Examples from a single source often share a class, so writing style may also influence the result. The small, balanced test does not estimate the frequency of sensitive text in everyday use.

### Confusion matrices

Rows are actual labels and columns are predictions. Both matrices use SAFE, PII, SECRET, CONFIDENTIAL in that order.

```text
Keyword baseline          PasteGuard
41  5   4   0             34 10   6   0
37  9   3   1             30 19   1   0
 6  6  35   3              2  0  48   0
 1  2  10  37              2 15   5  28
```

See [previous experiments](EXPERIMENTS.md) for the development history.

## Sources, terms and contribution

The table lists the sources and license labels recorded during preparation. Follow the linked source terms for reuse. The project uses selected examples and excerpts with labels mapped into four classes. Keep raw data out of Git. The synthetic credential benchmark is used for evaluation only.

| Dataset | Recorded terms |
|---|---|
| [AlicanKiraz0/Cybersecurity-Dataset-v1](https://huggingface.co/datasets/AlicanKiraz0/Cybersecurity-Dataset-v1) | Apache-2.0 |
| [CobuildX-AI/CredDetX](https://huggingface.co/datasets/CobuildX-AI/CredDetX) | cc-by-4.0 |
| [Jwuthrich/piily-dataset](https://huggingface.co/datasets/Jwuthrich/piily-dataset) | CC BY 4.0 |
| [MorryShah/complex_ner](https://huggingface.co/datasets/MorryShah/complex_ner) | CC BY 4.0 |
| [OpenAssistant/oasst1](https://huggingface.co/datasets/OpenAssistant/oasst1) | Apache-2.0 |
| [PolyAI/banking77](https://huggingface.co/datasets/PolyAI/banking77) | CC BY 4.0 |
| [Rohit-D/synthetic-confidential-information-injected-business-excerpts](https://huggingface.co/datasets/Rohit-D/synthetic-confidential-information-injected-business-excerpts) | MIT |
| [Tracer-ML/PrivacyBench-Plus](https://huggingface.co/datasets/Tracer-ML/PrivacyBench-Plus) | CC BY 4.0 |
| [ai4privacy/openpii-masking-mini-10k](https://huggingface.co/datasets/ai4privacy/openpii-masking-mini-10k) | CC BY 4.0 |
| [clinc/clinc_oos](https://huggingface.co/datasets/clinc/clinc_oos) | CC BY 3.0 |
| [databricks/databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) | CC BY-SA 3.0 |
| [gretelai/gretel-pii-masking-en-v1](https://huggingface.co/datasets/gretelai/gretel-pii-masking-en-v1) | Apache-2.0 |
| [roei-ar/AdvPIIBench](https://huggingface.co/datasets/roei-ar/AdvPIIBench) | cc-by-4.0 |
| [sinabis-group/sinabis-10k-synthetic-docx](https://huggingface.co/datasets/sinabis-group/sinabis-10k-synthetic-docx) | CC BY 4.0 |
| [sinabis-group/sinabis-10k-synthetic-ediscovery-testset](https://huggingface.co/datasets/sinabis-group/sinabis-10k-synthetic-ediscovery-testset) | cc-by-4.0 |
| [sinabis-group/sinabis-10k-synthetic-ediscovery-testset-groundtruth](https://huggingface.co/datasets/sinabis-group/sinabis-10k-synthetic-ediscovery-testset-groundtruth) | CC BY 4.0 |

Software: [Python](https://www.python.org/), [scikit-learn](https://scikit-learn.org/), [Hugging Face Datasets](https://github.com/huggingface/datasets), [Hugging Face Hub](https://github.com/huggingface/huggingface_hub) and Git.

I chose the scope and labels, ran the experiments locally, checked the results, and used the errors to decide what to test. ChatGPT helped me find data sources, write and debug Python, review sample labels, interpret results, and prepare the documentation and reproduction scripts. The measured results came from the local runs.

Estimated project time: about 20 hours.
