# DNABERT-2 cfDNA Fragmentomics Classifier

A small end-to-end example pipeline that uses [DNABERT-2](https://huggingface.co/zhihan1996/DNABERT-2-117M)
embeddings of cell-free DNA (cfDNA) fragment sequences to classify fragments
into two classes (e.g. "case" vs. "control") with SVM / XGBoost.

Originally developed as a course project for **MIE1520: Learning with Graphs
and Sequences**.

This repo is a portfolio/demo version of a real analysis pipeline: sample
identifiers, institution-specific paths, and raw sequencing data have all
been removed or genericized, and it uses relative paths throughout so it
runs the same on any machine. **No sequencing data is included** — drop your
own fragment CSVs into `data/raw/` (see [Data format](#data-format) below) to
run it end-to-end.

## What it does

1. **`notebooks/01_prepare_train_test_split.ipynb`** — loads raw per-fragment
   CSVs, filters to fragments with clean 4-bp end-motif sequences, labels
   them, balances classes via undersampling, and writes 70/15/15
   train/validation/test splits to `data/processed/`.
2. **`src/dnabert_pipeline.py`** — loads a locally cached DNABERT-2 model,
   extracts mean-pooled sequence embeddings for each fragment, and trains
   XGBoost (and optionally SVM / a small feed-forward network) classifiers
   on the embeddings, reporting accuracy / F1 / precision / recall / AUC and
   saving ROC curve plots to `output/`.

## Project structure

```
.
├── data/
│   ├── raw/            # input fragment CSVs (not included — see Data format)
│   └── processed/      # train/validate/test splits written by the notebook
├── models/              # local DNABERT-2 model cache (not included)
├── notebooks/
│   └── 01_prepare_train_test_split.ipynb
├── src/
│   └── dnabert_pipeline.py
├── output/               # metrics + ROC curve plots land here
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Then cache DNABERT-2 locally (only needs to be done once):

```python
from transformers import AutoTokenizer, AutoModel

tokenizer = AutoTokenizer.from_pretrained("zhihan1996/DNABERT-2-117M", trust_remote_code=True)
model = AutoModel.from_pretrained("zhihan1996/DNABERT-2-117M", trust_remote_code=True)

tokenizer.save_pretrained("models/DNABERT")
model.save_pretrained("models/DNABERT")
```

## Data format

`notebooks/01_prepare_train_test_split.ipynb` expects two case/control CSV
pairs (no header row) at:

```
data/raw/sample_1_case_fragments.csv
data/raw/sample_1_control_fragments.csv
data/raw/sample_2_case_fragments.csv
data/raw/sample_2_control_fragments.csv
```

Each row is one sequenced DNA fragment, with (0-indexed) columns:

| index | field | description |
|---|---|---|
| 0 | name | read name |
| 1 | mapq | mapping quality |
| 2 | ascore | alignment score |
| 3 | edist | edit distance |
| 4 | chrom | chromosome |
| 5 | start | fragment start position |
| 6 | end | fragment end position |
| 7 | insert_size | insert size |
| 8 | size | fragment size |
| 9 | cigar | CIGAR string |
| 10 | gc | GC content |
| 11 | uend | 4-bp upstream end motif |
| 12 | dend | 4-bp downstream end motif |
| 13 | sequence | full fragment sequence |
| 14 | chr_and_start | chromosome + start position |
| 15 | mut_type_1 | auxiliary annotation |
| 16 | mut_type_2 | auxiliary annotation |

The notebook writes balanced `train.csv` / `validate.csv` / `test.csv` files
(each with `sequence` and `label` columns, plus the original metadata) to
`data/processed/<sample>_balanced/`.

## Running the pipeline

```bash
python src/dnabert_pipeline.py \
    --train data/processed/all_balanced/train.csv \
    --test data/processed/all_balanced/test.csv \
    --validate data/processed/all_balanced/validate.csv \
    --out_path output \
    --project demo_run \
    --model_path models/DNABERT
```

This prints classification metrics for two feature sets (DNABERT-2
embeddings alone, and embeddings + selected fragment-level features) and
saves ROC curve plots to `output/`.

## Notes

- A GPU is used automatically if available (`device=0`), otherwise the
  pipeline falls back to CPU.
- `run_SVM` and `run_NeuralNet` in `src/dnabert_pipeline.py` are included as
  alternative classifiers but not called by default in `main()` — swap in
  whichever fits your use case.
