"""
dnabert_pipeline.py

Extracts DNABERT-2 embeddings for cfDNA fragment-end sequences and trains
simple classifiers (SVM / XGBoost) to distinguish two classes of fragments
(e.g. case vs. control) from the resulting embeddings.

This script expects three CSV files (train/test/validate) that each contain,
at minimum, a `sequence` column (the DNA fragment-end sequence) and a `label`
column (0/1). These can be produced with `notebooks/01_prepare_train_test_split.ipynb`.

Example
-------
    python src/dnabert_pipeline.py \\
        --train data/processed/combined_balanced/train.csv \\
        --test data/processed/combined_balanced/test.csv \\
        --validate data/processed/combined_balanced/validate.csv \\
        --out_path output \\
        --project demo_run \\
        --model_path models/DNABERT
"""

import argparse
import os
import re

import numpy as np
import pandas as pd
import torch
import transformers
from torch import nn
from torch.optim import Adam
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel, pipeline
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
import matplotlib.pyplot as plt


def get_embeddings(dataset, model, tokenizer):
    """Compute mean-pooled DNABERT-2 embeddings for every sequence in `dataset['sequence']`."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_gpu = torch.cuda.device_count()
    print(f"device: {device} | gpu count: {n_gpu}")
    print(f"torch version: {torch.__version__} (cuda: {torch.version.cuda})")
    print(f"transformers version: {transformers.__version__}")

    feature_extractor = pipeline(
        "feature-extraction",
        model=model,
        tokenizer=tokenizer,
        device=0 if torch.cuda.is_available() else -1,
    )

    embeddings = []
    for sequence in tqdm(dataset["sequence"]):
        result = feature_extractor(sequence, return_tensors="pt", batch_size=32)
        mean_embedding = result[0].numpy().mean(axis=0)  # mean pooling over the sequence
        embeddings.append(mean_embedding)
    return np.array(embeddings).squeeze()


def split_dataframe(df, columns_to_keep):
    """Split a dataframe into (sequence + label columns) and (everything else, minus sequence)."""
    df_kept = df[columns_to_keep]
    df_rest = df.drop(columns="sequence")
    return df_kept, df_rest


def rename_df_columns(dataset):
    """
    Apply the fragmentomics feature-table column names to a dataframe produced
    by `split_dataframe` + embedding concatenation.

    Columns 0-16 come from the upstream fragment-level feature extraction step:
        name, mapq, ascore, edist, chrom, start, end, insert_size, size,
        cigar, gc, uend, dend, chr_and_start, mut_type_1, mut_type_2, label
    Columns 17-784 are the 768-dim DNABERT-2 embedding (emb_1 ... emb_768).
    """
    dataset.columns = [
        "name", "mapq", "ascore", "edist", "chrom", "start", "end",
        "insert_size", "size", "cigar", "gc", "uend", "dend",
        "chr_and_start", "mut_type_1", "mut_type_2", "label",
    ] + [f"emb_{i}" for i in range(1, 769)]
    return dataset


def drop_columns(dataset, lst_of_columns, embeddings=True, motifs=False):
    """Keep only the requested columns (plus embedding columns, optionally), with
    optional one-hot encoding of the upstream/downstream end-motif columns."""
    if embeddings:
        dataset = dataset.drop(
            columns=[
                col for col in dataset.columns
                if col not in lst_of_columns and not re.match(r"emb_", col)
            ]
        )
    else:
        dataset = dataset.drop(columns=[col for col in dataset.columns if col not in lst_of_columns])

    if motifs:
        one_hot_uend = pd.get_dummies(dataset["uend"].apply(list).apply(pd.Series)).add_prefix("uend_")
        one_hot_dend = pd.get_dummies(dataset["dend"].apply(list).apply(pd.Series)).add_prefix("dend_")
        dataset = pd.concat([dataset, one_hot_uend, one_hot_dend], axis=1)
        dataset = dataset.drop(columns=["uend", "dend"])

    print(f"Features kept: {list(dataset.columns)}")
    return dataset


def print_metrics(labels, predictions, prob_predictions, dataset_name, out_path):
    """Print classification metrics and save an ROC curve plot to `out_path`."""
    accuracy = accuracy_score(labels, predictions)
    f1 = f1_score(labels, predictions, average="macro")
    precision = precision_score(labels, predictions, average="macro")
    recall = recall_score(labels, predictions, average="macro")
    auc = roc_auc_score(labels, prob_predictions)

    print(f"{dataset_name} Accuracy: {accuracy}")
    print(f"{dataset_name} F1 Score: {f1}")
    print(f"{dataset_name} Precision: {precision}")
    print(f"{dataset_name} Recall: {recall}")
    print(f"{dataset_name} AUC: {auc}")

    fpr, tpr, _ = roc_curve(labels, prob_predictions)
    plt.figure()
    plt.plot(fpr, tpr, label=f"{dataset_name} (area = {auc:.3f})")
    plt.plot([0, 1], [0, 1], "r--")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"{dataset_name} Receiver Operating Characteristic")
    plt.legend(loc="lower right")

    os.makedirs(out_path, exist_ok=True)
    plt.savefig(os.path.join(out_path, f"{dataset_name}_roc_curve.png"))
    plt.close()


def run_SVM(train_emb, val_emb, train_labels, val_labels, out_path, description):
    svm_model = SVC(verbose=True, shrinking=False, probability=True)
    svm_model.fit(train_emb, train_labels)

    train_predictions = svm_model.predict(train_emb)
    train_prob_predictions = svm_model.predict_proba(train_emb)[:, 1]
    print_metrics(train_labels, train_predictions, train_prob_predictions, description + "Training", out_path)

    val_predictions = svm_model.predict(val_emb)
    val_prob_predictions = svm_model.predict_proba(val_emb)[:, 1]
    print_metrics(val_labels, val_predictions, val_prob_predictions, description + "Validation", out_path)


def run_Xgboost(train_emb, val_emb, train_labels, val_labels, feature_names=None, out_path=None, description=None):
    from xgboost import XGBClassifier

    xgb_model = XGBClassifier()
    xgb_model.fit(train_emb, train_labels)

    if feature_names is not None:
        feature_importances = xgb_model.feature_importances_
        most_important_idx = np.argsort(feature_importances)[-40:][::-1]
        most_important_features = [feature_names[i] for i in most_important_idx]
        print(f"40 most important features: {most_important_features}")

    train_predictions = xgb_model.predict(train_emb)
    train_prob_predictions = xgb_model.predict_proba(train_emb)[:, 1]
    print_metrics(train_labels, train_predictions, train_prob_predictions, description + "Training", out_path)

    val_predictions = xgb_model.predict(val_emb)
    val_prob_predictions = xgb_model.predict_proba(val_emb)[:, 1]
    print_metrics(val_labels, val_predictions, val_prob_predictions, description + "Validation", out_path)


def run_NeuralNet(train_emb, val_emb, train_labels, val_labels):
    model = nn.Sequential(
        nn.Linear(train_emb.shape[1], 128),
        nn.ReLU(),
        nn.Linear(128, 2),
        nn.Softmax(dim=1),
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters())

    train_emb = torch.tensor(train_emb).float()
    train_labels = torch.tensor(train_labels).long()
    val_emb = torch.tensor(val_emb).float()
    val_labels = torch.tensor(val_labels).long()

    for _ in range(100):
        optimizer.zero_grad()
        outputs = model(train_emb)
        loss = criterion(outputs, train_labels)
        loss.backward()
        optimizer.step()

    train_predictions = model(train_emb).argmax(dim=1).numpy()
    train_accuracy = accuracy_score(train_labels, train_predictions)
    print(f"Neural Network Training Accuracy: {train_accuracy}")

    val_predictions = model(val_emb).argmax(dim=1).numpy()
    val_accuracy = accuracy_score(val_labels, val_predictions)
    print(f"Neural Network Evaluation Accuracy: {val_accuracy}")


def write_file(train, test, dev, out_path, project_name, extra_description=""):
    os.makedirs(out_path, exist_ok=True)
    pd.DataFrame(train).to_csv(os.path.join(out_path, f"{project_name}{extra_description}_train.csv"), index=False)
    pd.DataFrame(test).to_csv(os.path.join(out_path, f"{project_name}{extra_description}_test.csv"), index=False)
    pd.DataFrame(dev).to_csv(os.path.join(out_path, f"{project_name}{extra_description}_validate.csv"), index=False)


def main(train, test, validate, out_path, project_name, model_path, features=None):
    # DNABERT-2 model/tokenizer, loaded from a local relative path by default.
    # See notebooks/01_prepare_train_test_split.ipynb for how to download and
    # cache the model locally with `AutoModel.from_pretrained(...).save_pretrained(...)`.
    model = AutoModel.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)

    train = pd.read_csv(train)
    test = pd.read_csv(test)
    dev = pd.read_csv(validate)

    train_label = train["label"]
    test_label = test["label"]
    dev_label = dev["label"]

    columns_to_keep = ["sequence", "label"]
    dev_sequence, dev_rest = split_dataframe(dev, columns_to_keep)
    train_sequence, train_rest = split_dataframe(train, columns_to_keep)
    test_sequence, test_rest = split_dataframe(test, columns_to_keep)

    train_emb = get_embeddings(train_sequence, model, tokenizer)
    test_emb = get_embeddings(test_sequence, model, tokenizer)
    dev_emb = get_embeddings(dev_sequence, model, tokenizer)

    train_merged = pd.concat([train_rest.reset_index(drop=True), pd.DataFrame(train_emb)], axis=1)
    val_merged = pd.concat([dev_rest.reset_index(drop=True), pd.DataFrame(dev_emb)], axis=1)
    test_merged = pd.concat([test_rest.reset_index(drop=True), pd.DataFrame(test_emb)], axis=1)

    train_merged = rename_df_columns(train_merged)
    val_merged = rename_df_columns(val_merged)
    test_merged = rename_df_columns(test_merged)

    print("\nRunning XGBoost on embeddings only")
    run_Xgboost(
        train_emb, test_emb, train_label, test_label,
        feature_names=list(train_merged.columns), out_path=out_path,
        description="only_embeddings_Xgboost",
    )

    columns_to_keep = ["start", "end", "insert_size", "size", "gc", "uend", "dend"]
    train_merged_filtered = drop_columns(train_merged, columns_to_keep, embeddings=True, motifs=True)
    test_merged_filtered = drop_columns(test_merged, columns_to_keep, embeddings=True, motifs=True)

    print("\nRunning XGBoost on selected features + embeddings")
    run_Xgboost(
        train_merged_filtered, test_merged_filtered, train_label, test_label,
        feature_names=list(train_merged_filtered.columns), out_path=out_path,
        description="features_and_embeddings_Xgboost",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract DNABERT-2 embeddings and classify cfDNA fragments.")
    parser.add_argument("--train", required=True, help="Path to the training CSV")
    parser.add_argument("--test", required=True, help="Path to the test CSV")
    parser.add_argument("--validate", required=True, help="Path to the validation CSV")
    parser.add_argument("--out_path", required=True, help="Directory to write metrics/plots to")
    parser.add_argument("--project", required=True, help="Name of the project/run, used to prefix output files")
    parser.add_argument(
        "--model_path", default="models/DNABERT",
        help="Path to a locally cached DNABERT-2 model/tokenizer directory (default: models/DNABERT)",
    )
    parser.add_argument("--features", nargs="*", required=False, help="Optional list of feature column names")

    args = parser.parse_args()
    main(args.train, args.test, args.validate, args.out_path, args.project, args.model_path, args.features)
