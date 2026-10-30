"""Load every data source and build the train / test split.

Sources
  uci    - UCI SMS Spam Collection (real, English)                      data/spam.csv
  india  - 78 author-written Indian-style English messages              data/india_scam_samples.csv
  ml_*   - author-written Hindi / Tamil / Hinglish / Tanglish / English data/multilingual_samples.csv
           (generate with `python build_multilingual_data.py`)

Split policy (important for honest numbers)
  * uci + india : stratified random 80/20 (as before).
  * ml_*        : whole SCENARIOS are held out (HELD_OUT_SCENARIOS) - in ALL languages -
                  so the test set contains scam / genuine message types never seen in training.
                  A random split would leak templates and inflate accuracy.
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import DATA_DIR, RANDOM_STATE, TEST_SIZE
from .lang import detect_language

HELD_OUT_SCENARIOS = {"sim_block", "tax_refund", "digital_arrest", "recharge", "bill", "meeting", "gas",
                      "policy_renewal", "epf_update", "fraud_awareness", "pin_receive"}
LABEL_MAP = {"ham": 0, "safe": 0, "spam": 1, "scam": 1}


def _read_uci(path):
    df = pd.read_csv(path, encoding="latin-1")
    if {"label", "message"}.issubset(df.columns):
        df = df[["label", "message"]]
    elif {"v1", "v2"}.issubset(df.columns):
        df = df[["v1", "v2"]].rename(columns={"v1": "label", "v2": "message"})
    else:  # fall back to first two columns
        df = df.iloc[:, :2]
        df.columns = ["label", "message"]
    df = df.copy()
    df["source"] = "uci"
    return df


def load_dataset(include_india: bool = True, include_multilingual: bool = True) -> pd.DataFrame:
    """DataFrame: label (0 safe / 1 scam), message, source, lang, scenario."""
    frames = [_read_uci(DATA_DIR / "spam.csv")]
    india_path = DATA_DIR / "india_scam_samples.csv"
    if include_india and india_path.exists():
        india = pd.read_csv(india_path, encoding="utf-8")[["label", "message"]].copy()
        india["source"] = "india"
        frames.append(india)
    ml_path = DATA_DIR / "multilingual_samples.csv"
    if include_multilingual and ml_path.exists():
        frames.append(pd.read_csv(ml_path, encoding="utf-8")[["label", "message", "source", "lang", "scenario"]])

    df = pd.concat(frames, ignore_index=True)
    df["label"] = df["label"].astype(str).str.strip().str.lower().map(LABEL_MAP)
    df = df.dropna(subset=["label", "message"])
    df = df.drop_duplicates(subset="message").reset_index(drop=True)
    df["label"] = df["label"].astype(int)
    if "lang" not in df:
        df["lang"] = None
    df["lang"] = [l if isinstance(l, str) else detect_language(m) for l, m in zip(df["lang"], df["message"])]
    if "scenario" not in df:
        df["scenario"] = None
    df["scenario"] = df["scenario"].where(df["scenario"].notna(), "")
    return df


def split(df: pd.DataFrame):
    """(train, test).  Identical for every model, including the Colab transformers."""
    ml = df["source"].str.startswith("ml_")
    base, ml_df = df[~ml], df[ml]
    tr, te = train_test_split(base, test_size=TEST_SIZE, stratify=base["label"], random_state=RANDOM_STATE)
    held = ml_df["scenario"].isin(HELD_OUT_SCENARIOS)
    train = pd.concat([tr, ml_df[~held]], ignore_index=True)
    test = pd.concat([te, ml_df[held]], ignore_index=True)
    return train, test
