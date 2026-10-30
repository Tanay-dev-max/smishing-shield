"""Write the exact train / test split used by every model to CSV, for the Colab transformer notebook.

Run:  python export_splits.py      ->  data/train.csv, data/test.csv   (upload both to Colab)
Why: the transformers must be evaluated on the SAME held-out messages as the classical models,
so Colab reads these files instead of re-implementing the split.
"""
from src.config import DATA_DIR
from src.data_loader import load_dataset, split

train, test = split(load_dataset())
cols = ["message", "label", "lang", "source", "scenario"]
train[cols].to_csv(DATA_DIR / "train.csv", index=False, encoding="utf-8")
test[cols].to_csv(DATA_DIR / "test.csv", index=False, encoding="utf-8")
print(f"train.csv: {len(train)} rows   test.csv: {len(test)} rows   -> {DATA_DIR}")
