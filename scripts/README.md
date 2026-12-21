# Scripts

Run both from the repo root (or anywhere, the paths are relative to the repo).

- `seen.py`: seen vs unseen attack type analysis for the saved MLP on KDDTest+. Needs the two data files in `data/` and `outputs/mlp_nids.keras` plus `outputs/preprocess.joblib`. Writes `outputs/MLP_seen_unseen_by_attack_type.csv`.
- `seenfig.py`: draws `images/seen_unseen.png` from that csv.

Only the MLP is analysed this way, because the other trained models were not saved. These scripts need TensorFlow (Keras 3) and scikit-learn 1.6.1, see `requirements.txt`.
