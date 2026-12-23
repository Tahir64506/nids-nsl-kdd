# Network Intrusion Detection System on NSL-KDD

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Tahir64506/nids-nsl-kdd/blob/main/notebooks/NIDS_v2.ipynb)
[![Hugging Face Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Dataset-yellow)](https://huggingface.co/datasets/Tahir64506/nsl-kdd)
[![Gradio demo code](https://img.shields.io/badge/Gradio-demo%20code-F97316?logo=gradio&logoColor=white)](demo/app.py)
[![Run the Gradio demo in Colab](https://img.shields.io/badge/Colab-Run%20the%20Gradio%20demo-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/Tahir64506/nids-nsl-kdd/blob/main/demo/NIDS_Gradio_Demo.ipynb)
[![Slides](https://img.shields.io/badge/Slides-PDF-blue)](report/Machine_Learning_for_Network_Intrusion_Detection.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Final project for ML Lab (AIC 221-L), Iqra University. Author: Tahir Ali.

A network connection is classified into one of 5 classes: **Normal, DoS, Probe, R2L, U2R**. Ten methods from the lab are compared on the NSL-KDD benchmark, and the best model is wrapped in a Gradio demo. Everything runs from one notebook.

**Quick start:** click the Colab badge, choose a **T4 GPU** runtime and run all cells. The notebook downloads the data from the [Hugging Face dataset](https://huggingface.co/datasets/Tahir64506/nsl-kdd) by itself.

**Just want to try the demo?** Click **Run the Gradio demo in Colab**, run the two cells and open the link it prints (no GPU needed).

## Main finding

The model that wins on validation is not the model that wins on the test file. AdaBoost has the best validation macro-F1 (0.9779) but only 0.5136 on KDDTest+, where it labels 2,748 of 2,885 R2L records as Normal. Kumo large ranks 7th on validation and first on the test file (macro-F1 0.7095). Part of the gap comes from 17 attack types that exist only in KDDTest+ (see [Seen vs unseen attack types](#seen-vs-unseen-attack-types-mlp-only)).

![Model comparison](outputs/15_model_comparison.png)

## Contents

- [Pipeline](#pipeline)
- [Data](#data)
- [Protocol](#protocol)
- [Methods](#methods)
- [Results](#results)
- [Seen vs unseen attack types](#seen-vs-unseen-attack-types-mlp-only)
- [Gradio demo](#gradio-demo)
- [Slides](#slides)
- [Repo structure](#repo-structure)
- [How to run](#how-to-run)
- [Environment notes](#environment-notes)
- [Limitations](#limitations)

## Pipeline

![Pipeline](images/block_diagram.png)

## Data

| | KDDTrain+ | KDDTest+ |
| --- | --- | --- |
| Records | 125,973 | 22,544 |
| Normal | 67,343 | 9,711 |
| DoS | 45,927 | 7,460 |
| Probe | 11,656 | 2,421 |
| R2L | 995 | 2,885 |
| U2R | 52 | 67 |

41 features, 5 classes. The files are not stored in this repo. They are hosted on Hugging Face: https://huggingface.co/datasets/Tahir64506/nsl-kdd (details in [`data/README.md`](data/README.md)). The original source is the [NSL-KDD page](https://www.unb.ca/cic/datasets/nsl.html) of the University of New Brunswick.

## Protocol

- 80/20 stratified split of KDDTrain+ with seed 42 (train 100,778, validation 25,195).
- Model selection uses **validation macro-F1 only**. KDDTest+ is scored once, at the end.
- The scaler and encoder are fitted on the training part only.
- Preprocessing: `log1p` on `duration`, `src_bytes`, `dst_bytes`; one-hot on `protocol_type`, `service`, `flag`; `StandardScaler` on the rest (122 input columns).
- Class order in the code: DoS, Normal, Probe, R2L, U2R.

## Methods

| Method | Notebook section |
| --- | --- |
| Candidate Elimination (general-to-specific ordering, version space) | 4 |
| Decision tree with `ccp_alpha` pruning | 5 |
| Naive Bayes and smoothing | 6 |
| Keras MLP (256/128, batch norm, dropout, early stopping) | 7 |
| Linear and RBF SVM | 8 |
| Bagging and AdaBoost | 9 |
| Cross-validation and overfitting analysis | 10 |
| k-means and hierarchical clustering | 11 |
| Self-Organizing Map (MiniSom), including anomaly detection | 12 |
| EM semi-supervised learning | 13 |
| NVIDIA Kumo tabular model (small, medium, large) | 14 |
| Final evaluation and ROC curves | 15 and 16 |
| Gradio demo | 17 |

## Results

| Model | Val macro-F1 | Test macro-F1 | Test acc | Detection rate | False alarm rate | R2L recall | U2R recall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| AdaBoost (validation winner) | 0.9779 | 0.5136 | 0.7360 | 0.6084 | 0.0365 | 0.0225 | 0.1343 |
| Kumo small | 0.9620 | 0.6718 | 0.7961 | 0.6925 | 0.0295 | 0.2274 | 0.5970 |
| Bagging | 0.9618 | 0.4938 | 0.7596 | 0.6359 | 0.0296 | 0.0087 | 0.0448 |
| Decision tree | 0.9539 | 0.5444 | 0.7675 | 0.6788 | 0.0369 | 0.0471 | 0.1642 |
| MLP | 0.9480 | 0.6445 | 0.7721 | 0.6486 | 0.0313 | 0.1338 | 0.4030 |
| Kumo medium | 0.9455 | 0.7004 | **0.8105** | 0.7191 | 0.0295 | 0.3130 | 0.5821 |
| Kumo large | 0.9286 | **0.7095** | 0.8087 | 0.7173 | **0.0290** | 0.3158 | 0.6567 |
| RBF SVM | 0.8703 | 0.5459 | 0.7492 | 0.6093 | 0.0415 | 0.0256 | 0.1642 |
| Linear SVM | 0.6665 | 0.4642 | 0.7316 | 0.5982 | 0.0653 | 0.0010 | 0.0000 |
| Naive Bayes | 0.5922 | 0.4634 | 0.6582 | **0.7786** | 0.0703 | 0.2620 | 0.7164 |

Bold marks the best value in a column (for false alarm rate, the lowest). The raw tables are in [`outputs/`](outputs/). Kumo large: test binary AUC 0.9729, 5-class AUC 0.9637.

![Per-class recall](outputs/15_per_class_recall.png)

### Other findings

- **Decision tree:** train 1.00 vs validation 0.954. Pruning is flat up to `ccp_alpha` 1e-5, then validation falls to 0.91 at 3e-4, 0.86 at 1e-3 and 0.64 at 1e-2.
- **Train vs CV macro-F1 (gap):** decision tree 1.00 vs 0.80 (0.20), AdaBoost 1.00 vs 0.84 (0.16), RBF SVM 0.97 vs 0.83 (0.15), Bagging 0.97 vs 0.84 (0.14), linear SVM 0.89 vs 0.77 (0.13), Naive Bayes 0.62 vs 0.58 (0.04).
- **RBF SVM:** best C=100, gamma=0.03, CV 0.760.
- **Ensembles:** AdaBoost plateaus near 0.977 to 0.978 from 20 estimators. Bagging peaks near 0.973 at 20, then about 0.962.
- **Clustering:** elbow at k=4. Silhouette 0.37 at k=2 and 0.42 to 0.48 for k=3 to 10. With k=5, one cluster holds 1,387 of 1,407 DoS and another holds 1,810 of 1,856 Normal.
- **SOM:** anomaly AUC 0.979 (trained on normal traffic only).
- **EM at 20% labels:** mixture 0.695, EM 0.702, decision tree 0.883, self-training 0.824. Best lambda 0.02 (0.702). EM converges in about 6 iterations.
- **Candidate Elimination:** |G| goes 19, 3, 2, 1 by example 4, and |S| = 1 (12 examples).

## Seen vs unseen attack types (MLP only)

17 attack types in KDDTest+ never appear in KDDTrain+: apache2, httptunnel, mailbomb, mscan, named, processtable, ps, saint, sendmail, snmpgetattack, snmpguess, sqlattack, udpstorm, worm, xlock, xsnoop, xterm. They cover 3,750 of 12,833 test attacks (29.2%).

| Class | Detected, seen types | Detected, unseen types |
| --- | --- | --- |
| All attacks | 79.7% (9,083 records) | 28.8% (3,750 records) |
| DoS | 99.9% | 9.4% |
| Probe | 99.7% | 67.1% |
| R2L | 17.6% | 3.4% |
| U2R | 54.1% | 46.7% |

R2L also fails on seen types: `guess_passwd` (1,231 test, 53 train) is flagged 1.9%, `warezmaster` (944 test, 20 train) 37.7%. R2L grows from 0.79% of the training set to 12.8% of the test set. MLP accuracy on Normal plus seen attacks is 0.884, against 0.772 overall.

Only the MLP is broken down, because the other trained models were not saved. Per attack type numbers are in [`outputs/MLP_seen_unseen_by_attack_type.csv`](outputs/MLP_seen_unseen_by_attack_type.csv). The analysis can be re-run with [`scripts/seen.py`](scripts/seen.py).

![Seen vs unseen attack types](images/seen_unseen.png)

## Gradio demo

Section 17 of the notebook launches a Gradio app on Kumo large, with a model picker. Example: a KDDTest+ record (tcp, ftp, SF, 94 source bytes) is predicted U2R with 88.0% attack probability (U2R 77%, Normal 12%, R2L 11%); the true label is U2R. A batch of 200 rows gave Normal 125, Probe 37, DoS 28, U2R 6, R2L 4. Example rows for the demo are in [`outputs/sample_connections.csv`](outputs/sample_connections.csv).

| | |
| --- | --- |
| ![Demo header with the model picker](images/gradio_1.png) | ![Single connection tab](images/gradio_2.png) |
| ![Prediction for the loaded record](images/gradio_3.png) | ![CSV batch tab](images/gradio_4.png) |
| ![Batch result](images/gradio_5.png) | |

Screenshots: model picker and tabs, a KDDTest+ record loaded into the form, its prediction, the CSV batch tab and the batch result.

**Run it yourself:** [open the demo in Colab](https://colab.research.google.com/github/Tahir64506/nids-nsl-kdd/blob/main/demo/NIDS_Gradio_Demo.ipynb), run the two cells and open the `gradio.live` link. The code of the demo is in [`demo/app.py`](demo/app.py), a standalone version of the notebook cells that runs on a CPU with the saved MLP (`python demo/app.py`). The Kumo models in the screenshots need a GPU and stay in the main notebook. See [`demo/README.md`](demo/README.md) for local steps.

## Slides

[![Slides cover](images/slides_cover.png)](report/Machine_Learning_for_Network_Intrusion_Detection.pdf)

The presentation slides of the project (13 slides) are in [`report/`](report/).

## Repo structure

```
nids-nsl-kdd/
├── notebooks/
│   └── NIDS_v2.ipynb                  # full pipeline (Colab, T4 GPU)
├── demo/
│   ├── app.py                         # standalone Gradio app (saved MLP, CPU)
│   ├── NIDS_Gradio_Demo.ipynb         # Colab notebook that starts the app
│   └── README.md
├── scripts/
│   ├── seen.py                        # seen vs unseen analysis for the MLP
│   └── seenfig.py                     # draws images/seen_unseen.png
├── outputs/                           # results of the final run
│   ├── results_validation.csv
│   ├── results_test.csv
│   ├── results_auc.csv
│   ├── kumo_val_probabilities.csv
│   ├── MLP_seen_unseen_by_attack_type.csv
│   ├── mlp_nids.keras                 # trained MLP
│   ├── preprocess.joblib              # fitted preprocessing
│   ├── sample_connections.csv         # rows for the Gradio demo
│   └── *.png                          # 21 figures from the notebook
├── report/                            # presentation slides (PDF)
├── images/                            # README images and Gradio screenshots
├── data/                              # NSL-KDD files go here (see data/README.md)
├── requirements.txt
├── LICENSE
└── README.md
```

## How to run

### Google Colab (recommended)

1. Click the **Open in Colab** badge at the top.
2. Runtime > Change runtime type > **T4 GPU**.
3. Run all cells. The data is downloaded from Hugging Face automatically. A full run takes roughly 30 to 40 minutes.

### Local

```bash
git clone https://github.com/Tahir64506/nids-nsl-kdd.git
cd nids-nsl-kdd
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/NIDS_v2.ipynb
```

Start Jupyter from the repo root so the notebook can use `data/`. The data cell downloads the two files from Hugging Face if they are missing. Results are written to `nids_outputs/` in the folder where you started Jupyter.

### Run the Gradio demo

```bash
python demo/app.py            # add --share for a public link
```

In Colab, use the [demo notebook](https://colab.research.google.com/github/Tahir64506/nids-nsl-kdd/blob/main/demo/NIDS_Gradio_Demo.ipynb). Details are in [`demo/README.md`](demo/README.md).

### Re-run the seen vs unseen analysis

Download the data into `data/` (commands in [`data/README.md`](data/README.md)), then from the repo root:

```bash
python scripts/seen.py
python scripts/seenfig.py
```

`seen.py` prints the accuracy and macro-F1 of the saved MLP on KDDTest+ (0.7721 and 0.6445, the same as in the notebook), writes the per attack type csv and prints the summary numbers above. `seenfig.py` redraws the figure from that csv.

### Settings in the notebook

- `QUICK = True` runs smaller samples and fewer epochs for a fast smoke test. The reported results use `QUICK = False`.
- `SEED = 42`.
- `KUMO_SIZE` selects `small` (default), `medium` or `large`.

## Environment notes

- The saved `preprocess.joblib` needs **scikit-learn 1.6.1**, and `mlp_nids.keras` needs TensorFlow, to load.
- **Kumo needs a GPU.** Without one, the notebook skips Kumo and runs the other methods.
- The notebook installs `gradio`, `minisom` and `structured-data-models` (imported as `sdm`) in its setup cell.

## Limitations

- NSL-KDD is based on traffic from 1998. It has no modern attack types or encrypted traffic, so the scores describe the benchmark, not a live network.
- KDDTest+ contains attack types absent from KDDTrain+. This is the main reason for the lower test scores.
- U2R has 52 training records and R2L has 995, so their recall is low and unstable. Macro-F1 is used because accuracy hides this.
- SVMs, cross-validation and clustering run on samples for speed. The sample sizes are stated in each notebook section.
- Kumo predicts from a context sample of about 9,800 rows and is not trained on the full data. Its results depend on that context and the model size.

## Credits

Dataset: M. Tavallaee, E. Bagheri, W. Lu and A. Ghorbani, "A detailed analysis of the KDD CUP 99 data set", 2009. NSL-KDD is published by the Canadian Institute for Cybersecurity, University of New Brunswick.

## License

MIT. See [`LICENSE`](LICENSE).
