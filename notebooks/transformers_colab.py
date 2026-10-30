# %% [markdown]
# # SMiShing Shield v2 - multilingual transformer fine-tuning (Google Colab)
# Fine-tunes **XLM-RoBERTa-base**, **MuRIL-base** (Google's model for Indian languages) and
# **multilingual DistilBERT** on the SAME train/test split as the classical models.
#
# 1. Runtime -> Change runtime type -> **T4 GPU**
# 2. Left sidebar -> Files -> upload `train.csv` and `test.csv` (made by `python export_splits.py`)
# 3. Run all cells (~20-30 min for all three; set MODELS below to run fewer)
# 4. Download `transformer_metrics.json`, `transformer_test_probs.csv`, `transformers.zip`, then on your PC:
#      results/transformer_metrics.json       <- put here
#      results/transformer_test_probs.csv     <- put here
#      unzip transformers.zip into models/    (-> models/transformers/<name>/)
#      pip install transformers torch
#      python train_models.py                 (adds the transformers to the comparison + significance tests)
#      python research_experiments.py

# %%
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "-q", "install", "transformers", "datasets", "accelerate",
                "scikit-learn", "sentencepiece"], check=True)

# %%
import json, time, shutil
import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments,
                          set_seed)

MODELS = {                                   # display name -> (hub id, epochs, learning rate)
    "XLM-RoBERTa-base": ("xlm-roberta-base", 3, 2e-5),
    "MuRIL-base": ("google/muril-base-cased", 3, 3e-5),
    "mDistilBERT": ("distilbert-base-multilingual-cased", 3, 4e-5),
}
MAX_LEN = 128
SEED = 42

train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")
print(len(train_df), "train /", len(test_df), "test | GPU:", torch.cuda.is_available())
y = test_df["label"].values
india_mask = ((test_df["source"] == "india") & (test_df["label"] == 1)).values


def scores(yt, yp):
    return {"accuracy": float(accuracy_score(yt, yp)), "precision": float(precision_score(yt, yp, zero_division=0)),
            "recall": float(recall_score(yt, yp, zero_division=0)), "f1": float(f1_score(yt, yp, zero_division=0))}


# %% - fine-tune each model, evaluate on the shared test set
all_metrics, all_probs = {}, {}
for name, (hub, epochs, lr) in MODELS.items():
    print(f"\n===== {name} ({hub}) =====")
    set_seed(SEED)
    tok = AutoTokenizer.from_pretrained(hub)

    def to_ds(d):
        ds = Dataset.from_pandas(d[["message", "label"]].reset_index(drop=True))
        return ds.map(lambda b: tok(b["message"], truncation=True, max_length=MAX_LEN, padding="max_length"),
                      batched=True)

    train_ds, test_ds = to_ds(train_df), to_ds(test_df)
    model = AutoModelForSequenceClassification.from_pretrained(hub, num_labels=2)
    args = TrainingArguments(output_dir=f"out_{name}", num_train_epochs=epochs, per_device_train_batch_size=32,
                             per_device_eval_batch_size=64, learning_rate=lr, weight_decay=0.01, warmup_ratio=0.1,
                             save_strategy="no", report_to="none", fp16=torch.cuda.is_available(), seed=SEED)
    trainer = Trainer(model=model, args=args, train_dataset=train_ds)
    t0 = time.time()
    trainer.train()
    train_time = time.time() - t0

    logits = trainer.predict(test_ds).predictions
    probs = torch.softmax(torch.tensor(logits), dim=-1)[:, 1].numpy()
    pred = (probs >= 0.5).astype(int)
    m = scores(y, pred)
    m.update({"india_scam_recall": float((pred[india_mask] == 1).mean()) if india_mask.any() else None,
              "train_time_s": float(train_time), "confusion_matrix": confusion_matrix(y, pred).tolist(),
              "by_lang": {lg: {**scores(y[mk], pred[mk]), "n": int(mk.sum())}
                          for lg in test_df["lang"].unique() for mk in [(test_df["lang"] == lg).values]}})
    all_metrics[name], all_probs[name] = m, probs
    print(json.dumps({k: v for k, v in m.items() if k not in ("by_lang", "confusion_matrix")}, indent=2))
    print({lg: round(s["f1"], 3) for lg, s in m["by_lang"].items()})

    folder = f"transformers/{name}"                       # unzips into models/transformers/<name>/
    trainer.save_model(folder)
    tok.save_pretrained(folder)
    del model, trainer
    torch.cuda.empty_cache()

# %% - save everything
json.dump(all_metrics, open("transformer_metrics.json", "w"), indent=2)
pd.DataFrame({f"p_{k}": v for k, v in all_probs.items()}).round(5).to_csv("transformer_test_probs.csv", index=False)
shutil.make_archive("transformers", "zip", ".", "transformers")
print("saved transformer_metrics.json, transformer_test_probs.csv, transformers.zip")

# %% - download (Colab only)
try:
    from google.colab import files
    for f in ("transformer_metrics.json", "transformer_test_probs.csv", "transformers.zip"):
        files.download(f)
except ImportError:
    pass
