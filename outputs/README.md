# Outputs

Results saved from the final run of `notebooks/NIDS_v2.ipynb` (T4 GPU, `QUICK = False`, seed 42).

| File | Content |
| --- | --- |
| `results_validation.csv` | Validation scores of all models |
| `results_test.csv` | KDDTest+ scores of all models |
| `results_auc.csv` | ROC AUC values |
| `kumo_val_probabilities.csv` | Kumo validation probabilities (used for the validation ranking) |
| `MLP_seen_unseen_by_attack_type.csv` | MLP detection by attack type, seen vs unseen in training |
| `mlp_nids.keras` | Trained MLP (needs TensorFlow) |
| `preprocess.joblib` | Fitted preprocessing (needs scikit-learn 1.6.1) |
| `sample_connections.csv` | Example records for the Gradio demo |
| `*.png` | Figures from the notebook |
