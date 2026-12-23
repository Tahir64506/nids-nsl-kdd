"""Gradio demo for the NIDS project (standalone version of notebook section 17).

Run from the repo root:
    python demo/app.py            # local app at http://127.0.0.1:7860
    python demo/app.py --share    # public link (use this in Colab)

The app uses the saved MLP (outputs/mlp_nids.keras and outputs/preprocess.joblib).
KDDTrain+ and KDDTest+ are read from data/ and downloaded from Hugging Face if missing.
The Kumo models in the notebook need a GPU and the notebook session, so they are
not part of this standalone app.
"""
import argparse
import os
import tempfile
import urllib.request
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import gradio as gr
import joblib
import keras
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / "data", ROOT / "outputs"
HF_BASE = "https://huggingface.co/datasets/Tahir64506/nsl-kdd/resolve/main/"
SEED = 42

COLS = ["duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land",
        "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in", "num_compromised",
        "root_shell", "su_attempted", "num_root", "num_file_creations", "num_shells",
        "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
        "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
        "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
        "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
        "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
        "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
        "attack", "difficulty"]
FEATURES = COLS[:41]
CAT_COLS = ["protocol_type", "service", "flag"]

ATTACK_TO_CLASS = {"normal": "Normal"}
for n in "back land neptune pod smurf teardrop apache2 udpstorm processtable mailbomb worm".split():
    ATTACK_TO_CLASS[n] = "DoS"
for n in "satan ipsweep nmap portsweep mscan saint".split():
    ATTACK_TO_CLASS[n] = "Probe"
for n in ("guess_passwd ftp_write imap phf multihop warezmaster warezclient spy xlock xsnoop "
          "snmpguess snmpgetattack httptunnel sendmail named").split():
    ATTACK_TO_CLASS[n] = "R2L"
for n in "buffer_overflow loadmodule rootkit perl sqlattack xterm ps".split():
    ATTACK_TO_CLASS[n] = "U2R"

CLASSES = np.array(["DoS", "Normal", "Probe", "R2L", "U2R"])   # order of the model output
NORMAL_IDX = 1
DISPLAY_ORDER = ["Normal", "DoS", "Probe", "R2L", "U2R"]


def data_file(stem):
    for ext in (".txt.zip", ".txt", ".zip", ".csv"):
        p = DATA / f"{stem}{ext}"
        if p.exists():
            return p
    DATA.mkdir(exist_ok=True)
    target = DATA / f"{stem}.txt.zip"
    print(f"Downloading {target.name} from Hugging Face ...")
    urllib.request.urlretrieve(HF_BASE + stem.replace("+", "%2B") + ".txt.zip", target)
    return target


# ---------------------------------------------------------------- data and model
train = pd.read_csv(data_file("KDDTrain+"), header=None, names=COLS)
test = pd.read_csv(data_file("KDDTest+"), header=None, names=COLS)
X_test_raw = test[FEATURES]
y_test = test["attack"].map(ATTACK_TO_CLASS).to_numpy()

normal_rows = train.loc[train["attack"] == "normal", FEATURES]
default_row = {c: (normal_rows[c].mode().iloc[0] if c in CAT_COLS else float(normal_rows[c].median()))
               for c in FEATURES}

# 20 demo records, 4 per class (same choice as the notebook)
rng = np.random.RandomState(SEED)
demo_idx = np.concatenate([rng.choice(np.where(y_test == c)[0], min(4, int((y_test == c).sum())), replace=False)
                           for c in DISPLAY_ORDER])
demo_df = X_test_raw.iloc[demo_idx].reset_index(drop=True)
demo_true = y_test[demo_idx]
sample_labels = [f"{i + 1}. {r['protocol_type']} / {r['service']} / {r['flag']}  ({int(r['src_bytes'])} source bytes)"
                 for i, r in demo_df.iterrows()]
SAMPLE_CSV = OUT / "sample_connections.csv"

preprocess = joblib.load(OUT / "preprocess.joblib")
mlp = keras.saving.load_model(OUT / "mlp_nids.keras")


def mlp_proba(df):
    X = df[FEATURES].copy()
    for c in ("duration", "src_bytes", "dst_bytes"):
        X[c] = np.log1p(X[c].astype(float))
    return mlp.predict(preprocess.transform(X), batch_size=2048, verbose=0)


MODELS = {"Neural Network (MLP)": mlp_proba}


# ---------------------------------------------------------------- demo functions
def make_row(state, protocol_type, service, flag, src_bytes, dst_bytes, count, serror_rate, logged_in):
    row = dict(state)
    row.update(protocol_type=protocol_type, service=service, flag=flag,
               src_bytes=float(src_bytes or 0), dst_bytes=float(dst_bytes or 0),
               count=float(count or 0), serror_rate=float(serror_rate or 0), logged_in=int(bool(logged_in)))
    return pd.DataFrame([row])[FEATURES]


def predict_one(model_name, state, protocol_type, service, flag, src_bytes, dst_bytes, count, serror_rate, logged_in):
    P = MODELS[model_name](make_row(state, protocol_type, service, flag, src_bytes, dst_bytes,
                                    count, serror_rate, logged_in))[0]
    top = CLASSES[int(P.argmax())]
    head = "Normal traffic" if top == "Normal" else f"ATTACK detected: {top}"
    text = f"### {head}\nProbability of an attack: **{1 - P[NORMAL_IDX]:.1%}**  |  model: {model_name}"
    if state.get("_actual"):
        text += f"\n\nTrue label of the loaded record: **{state['_actual']}**"
    return text, {str(CLASSES[i]): float(P[i]) for i in range(len(CLASSES))}


def load_sample(choice):
    i = sample_labels.index(choice)
    r = demo_df.iloc[i]
    state = {c: (r[c].item() if hasattr(r[c], "item") else r[c]) for c in FEATURES}
    state["_actual"] = str(demo_true[i])
    return (state, r["protocol_type"], r["service"], r["flag"], float(r["src_bytes"]), float(r["dst_bytes"]),
            float(r["count"]), float(r["serror_rate"]), bool(r["logged_in"]))


def predict_batch(model_name, file):
    if file is None:
        return None, None, "Upload a CSV file first."
    path = file if isinstance(file, str) else getattr(file, "name", str(file))
    df = pd.read_csv(path)
    if "protocol_type" not in df.columns:               # file without a header row
        df = pd.read_csv(path, header=None)
        df.columns = COLS[:df.shape[1]]
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        return None, None, f"Missing columns: {missing[:5]}"
    P = MODELS[model_name](df[FEATURES])
    out = df[["protocol_type", "service", "flag"]].copy()
    out["prediction"] = CLASSES[P.argmax(1)]
    out["attack_probability"] = (1 - P[:, NORMAL_IDX]).round(4)
    for i, c in enumerate(CLASSES):
        out[f"p_{c}"] = P[:, i].round(4)
    out_path = Path(tempfile.mkdtemp()) / "batch_predictions.csv"
    out.to_csv(out_path, index=False)
    summary = "  ".join(f"{k}: {v}" for k, v in out["prediction"].value_counts().items())
    return out.head(200), str(out_path), f"{len(out)} records scored.  {summary}"


# ---------------------------------------------------------------- interface
def build_demo():
    with gr.Blocks(title="Network Intrusion Detection") as demo:
        gr.Markdown("# Network Intrusion Detection System\nTrained on NSL-KDD. Pick a model, load a record or edit the fields, then press **Predict**.")
        model_dd = gr.Dropdown(choices=list(MODELS), value=list(MODELS)[0], label="Model")
        with gr.Tab("Single connection"):
            state = gr.State(dict(default_row))
            with gr.Row():
                with gr.Column():
                    sample_dd = gr.Dropdown(choices=sample_labels, label="Load a record from KDDTest+ (optional)")
                    protocol = gr.Dropdown(choices=sorted(train["protocol_type"].unique()), value=default_row["protocol_type"], label="Protocol")
                    service = gr.Dropdown(choices=sorted(train["service"].unique()), value=default_row["service"], label="Service")
                    flag = gr.Dropdown(choices=sorted(train["flag"].unique()), value=default_row["flag"], label="Connection flag")
                    src_bytes = gr.Number(value=default_row["src_bytes"], label="Source bytes")
                    dst_bytes = gr.Number(value=default_row["dst_bytes"], label="Destination bytes")
                    count = gr.Number(value=default_row["count"], label="Connections to the same host in the last 2 seconds (count)")
                    serror = gr.Slider(0, 1, step=0.01, value=default_row["serror_rate"], label="SYN error rate (serror_rate)")
                    logged_in = gr.Checkbox(value=bool(default_row["logged_in"]), label="Logged in")
                    btn = gr.Button("Predict", variant="primary")
                with gr.Column():
                    verdict = gr.Markdown()
                    probs_out = gr.Label(num_top_classes=5, label="Class probabilities")
            fields = [protocol, service, flag, src_bytes, dst_bytes, count, serror, logged_in]
            sample_dd.change(load_sample, sample_dd, [state] + fields)
            btn.click(predict_one, [model_dd, state] + fields, [verdict, probs_out], api_name="predict_one")
        with gr.Tab("CSV batch"):
            gr.Markdown("Upload a CSV in NSL-KDD format. The sample file below can be downloaded and uploaded again.")
            gr.File(value=str(SAMPLE_CSV), label="sample_connections.csv", interactive=False)
            up = gr.File(label="Your CSV file", file_types=[".csv", ".txt"])
            btn2 = gr.Button("Predict all rows", variant="primary")
            info = gr.Markdown()
            table_out = gr.Dataframe(label="Predictions (first 200 rows)")
            file_out = gr.File(label="Download all predictions")
            btn2.click(predict_batch, [model_dd, up], [table_out, file_out, info], api_name="predict_batch")
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="NIDS Gradio demo")
    ap.add_argument("--share", action="store_true", help="create a public gradio.live link")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    build_demo().launch(share=args.share, server_port=args.port)
