# Outputs

Results saved from the final run of `notebooks/NIDS_v2.ipynb` (T4 GPU, `QUICK = False`, seed 42).

## Tables and models

| File | Content |
| --- | --- |
| `results_validation.csv` | Validation scores of all models |
| `results_test.csv` | KDDTest+ scores of all models |
| `results_auc.csv` | ROC AUC values |
| `kumo_val_probabilities.csv` | Kumo validation probabilities (used for the validation ranking) |
| `MLP_seen_unseen_by_attack_type.csv` | MLP detection by attack type, seen vs unseen in training (written by `scripts/seen.py`) |
| `mlp_nids.keras` | Trained MLP (needs TensorFlow) |
| `preprocess.joblib` | Fitted preprocessing (needs scikit-learn 1.6.1) |
| `sample_connections.csv` | Example records for the Gradio demo |

## Figures

The number in each file name is the notebook section it comes from.

| Files | Section |
| --- | --- |
| `01_data_exploration.png` | 1 to 3. Data loading and exploration |
| `04_candidate_elimination.png` | 4. Candidate Elimination |
| `05_dt_importance.png`, `05_dt_pruning.png`, `05_dt_tree.png` | 5. Decision tree |
| `06_nb_smoothing.png` | 6. Naive Bayes |
| `07_mlp_curves.png` | 7. MLP |
| `08_svm_tuning.png` | 8. SVM |
| `09_ensemble_size.png` | 9. Bagging and AdaBoost |
| `10_depth_sweep.png`, `10_regularization.png`, `10_train_vs_cv.png` | 10. Cross-validation and overfitting |
| `11_clustering.png`, `11_kmeans_k.png` | 11. Clustering |
| `12_som_maps.png`, `12_som_anomaly.png` | 12. Self-Organizing Map |
| `13_semi_supervised.png` | 13. EM semi-supervised learning |
| `15_model_comparison.png`, `15_per_class_recall.png`, `15_confusion_matrices.png` | 15. Final evaluation |
| `16_roc_binary.png` | 16. ROC curves |
