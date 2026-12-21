"""Seen vs unseen attack types: how the saved MLP does on KDDTest+.

Run from anywhere:
    python scripts/seen.py

Needs
    data/KDDTrain+.txt.zip and data/KDDTest+.txt.zip (the .txt files also work)
    outputs/preprocess.joblib and outputs/mlp_nids.keras (saved by the notebook)
Writes
    outputs/MLP_seen_unseen_by_attack_type.csv
"""
import os
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import joblib
import keras
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / "data", ROOT / "outputs"

COLS = ["duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land",
        "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in", "num_compromised",
        "root_shell", "su_attempted", "num_root", "num_file_creations", "num_shells",
        "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
        "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
        "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
        "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
        "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
        "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
        "label", "difficulty"]

# attack name -> class (same mapping as the notebook)
CLS = {"normal": "Normal"}
for n in "back land neptune pod smurf teardrop apache2 udpstorm processtable mailbomb worm".split():
    CLS[n] = "DoS"
for n in "satan ipsweep nmap portsweep mscan saint".split():
    CLS[n] = "Probe"
for n in ("guess_passwd ftp_write imap phf multihop warezmaster warezclient spy xlock xsnoop "
          "snmpguess snmpgetattack httptunnel sendmail named").split():
    CLS[n] = "R2L"
for n in "buffer_overflow loadmodule rootkit perl sqlattack xterm ps".split():
    CLS[n] = "U2R"

CLASSES = ["DoS", "Normal", "Probe", "R2L", "U2R"]  # same order as the model output


def find(stem):
    for ext in (".txt.zip", ".txt", ".zip", ".csv"):
        p = DATA / f"{stem}{ext}"
        if p.exists():
            return p
    raise FileNotFoundError(f"{stem} not found in {DATA}. See data/README.md for the download.")


tr = pd.read_csv(find("KDDTrain+"), header=None, names=COLS)
te = pd.read_csv(find("KDDTest+"), header=None, names=COLS)
for d in (tr, te):
    d["cls"] = d.label.map(CLS)
assert tr.cls.notna().all() and te.cls.notna().all(), "unmapped attack name"

te["unseen"] = ~te.label.isin(set(tr.label))

pre = joblib.load(OUT / "preprocess.joblib")
model = keras.saving.load_model(OUT / "mlp_nids.keras")

X = te.drop(columns=["label", "difficulty", "cls", "unseen"]).copy()
for c in ["duration", "src_bytes", "dst_bytes"]:
    X[c] = np.log1p(X[c])
proba = model.predict(pre.transform(X), batch_size=2048, verbose=0)
te["pred"] = np.array(CLASSES)[proba.argmax(1)]

# sanity check against the notebook (MLP on KDDTest+: acc 0.7721, macro-F1 0.6445)
acc = accuracy_score(te.cls, te.pred)
mf1 = f1_score(te.cls, te.pred, average="macro")
print(f"MLP on KDDTest+: accuracy {acc:.4f}, macro-F1 {mf1:.4f}  (notebook: 0.7721 and 0.6445)")

# one row per attack type
rows = []
for (cls, name), g in te[te.cls != "Normal"].groupby(["cls", "label"]):
    rows.append({
        "class": cls,
        "attack_type": name,
        "test_records": len(g),
        "unseen_in_training": bool(g.unseen.iloc[0]),
        "detected_share": float((g.pred != "Normal").mean()),
        "exact_class_share": float((g.pred == cls).mean()),
        "train_records": int((tr.label == name).sum()),
    })
table = pd.DataFrame(rows)
table["_o"] = table["class"].map(["DoS", "Probe", "R2L", "U2R"].index)
table = (table.sort_values(["_o", "test_records"], ascending=[True, False], kind="stable")
              .drop(columns="_o").reset_index(drop=True))
table.to_csv(OUT / "MLP_seen_unseen_by_attack_type.csv", index=False)
print("Saved", OUT / "MLP_seen_unseen_by_attack_type.csv")

# summary
att = te[te.cls != "Normal"]
n_types = att.loc[att.unseen, "label"].nunique()
print(f"\n{n_types} attack types in KDDTest+ never appear in KDDTrain+; "
      f"{int(att.unseen.sum()):,} of {len(att):,} test attacks ({100 * att.unseen.mean():.1f}%)")
rep = pd.DataFrame({
    "seen": att[~att.unseen].groupby("cls").pred.apply(lambda s: (s != "Normal").mean()),
    "unseen": att[att.unseen].groupby("cls").pred.apply(lambda s: (s != "Normal").mean()),
}) * 100
rep.loc["All attacks"] = [(att[~att.unseen].pred != "Normal").mean() * 100,
                          (att[att.unseen].pred != "Normal").mean() * 100]
print("\nDetected as any attack (%):")
print(rep.round(1))
keep = te[(te.cls == "Normal") | (~te.unseen)]
print(f"\nAccuracy on Normal plus seen attacks: {accuracy_score(keep.cls, keep.pred):.3f} "
      f"(all of KDDTest+: {acc:.3f})")
