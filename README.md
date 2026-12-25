# PasteGuard

It's easy to copy an error log into a chat and forget there's a password in it. I built PasteGuard to check text before sharing it.

It runs locally and gives English text one label.

| Label | Meaning |
|---|---|
| `SAFE` | No sensitive information detected |
| `PII` | Personal details like a phone number |
| `SECRET` | A password, API key or other credential |
| `CONFIDENTIAL` | Internal business information like a draft contract |

## What I found

I started with simple keyword rules. They missed personal details when people used different words. I then tried a few models and tested the final version against the original rules on the same 200 examples.

| Measure | Keyword rules | PasteGuard |
|---|---:|---:|
| Accuracy | 61% | 64.5% |
| Macro-F1 | 0.589 | 0.643 |
| Sensitive texts marked SAFE | 44 | 34 |
| False alarms | 9 | 16 |

PasteGuard caught 10 more sensitive texts, but it also raised 7 more false alarms. It correctly labelled 48 of 50 secrets. Its biggest problem was personal information. It marked 30 of 50 PII examples as SAFE.

That's why I'd still check the text myself before sharing it.

## Try it on Windows

Use Python 3.11 and PowerShell. The first setup needs internet access and the full Git history.

```powershell
git clone https://github.com/You978suf/PasteGuard.git
cd PasteGuard
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py rebuild_data.py
& $py baseline.py final_test_revised.csv --check-only
& $py baseline.py final_test_revised.csv
& $py pasteguard.py train_large.csv final_test_revised.csv "contact = ops@rivergate.example"
```

The last command trains the model, prints the results and checks the quoted text. This [CredDetX](https://huggingface.co/datasets/CobuildX-AI/CredDetX) example shows a mistake. I marked the shared mailbox SAFE, but PasteGuard flagged it. It did the same with all 15 generic email examples.

## How it works

```text
Training text → Fit TF-IDF → Train logistic regression
New text → Use the same word weights → Predict → Check two rules → Final label
```

TF-IDF gives words a weight based on the training data. I chose logistic regression because I could see which words influenced a prediction. I added two rules after reviewing mistakes.

- A credential pattern can change PII to SECRET.
- An email address changes SAFE to PII.

[Model code](pasteguard.py) · [Keyword baseline](baseline.py) · [Experiment notes](EXPERIMENTS.md)

<details>
<summary>Model card, data sources and how to verify the results</summary>

I built this command-line demo for the InvoSpark machine learning challenge. It checks one text at a time. It doesn't monitor the clipboard or block sharing.

| Data | Rows | Purpose |
|---|---:|---|
| `train_large.csv` | 9,124 | Train the model |
| `test_large_review.csv` | 1,992 | Review mistakes and choose rules |
| `final_test_revised.csv` | 200 | Compare both versions after development |

The training set includes 20 early synthetic project examples. The final test used 85 examples from [AdvPIIBench](https://huggingface.co/datasets/roei-ar/AdvPIIBench), 65 from [CredDetX](https://huggingface.co/datasets/CobuildX-AI/CredDetX) and 50 from [Sinabis](https://huggingface.co/datasets/sinabis-group/sinabis-10k-synthetic-ediscovery-testset).

I checked for exact and near duplicates and found no matches. Label review was informal. A document can contain both personal and business information, but the model returns only one label. I used macro-F1 to give each label equal weight.

Each run trains on the CPU. I used seed 42 and a maximum of 1,000 iterations. The [rebuild script](rebuild_data.py) checks the text against SHA-256 hashes in the [data index](data_index.json). If verification fails, keep your files and retry in a fresh full clone.

[Package versions](requirements.txt) · [Original run record with demo output, hardware, runtime, hours spent and dataset licenses](https://github.com/You978suf/PasteGuard/blob/c94b2eb32e6e8c6d4532319c42cf8763be0895a7/README.md)

</details>

## My contribution

I chose the problem and labels, ran the experiments and used the mistakes to decide what to try next. ChatGPT helped me find datasets, write and debug Python, review examples and prepare the documentation.
