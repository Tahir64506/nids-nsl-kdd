# Gradio demo

[![Run the Gradio demo in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Tahir64506/nids-nsl-kdd/blob/main/demo/NIDS_Gradio_Demo.ipynb)

`app.py` is the standalone version of section 17 of the notebook: a single connection tab and a CSV batch tab.

It uses the saved MLP (`outputs/mlp_nids.keras` and `outputs/preprocess.joblib`), so it runs on a CPU. The Kumo models shown in the screenshots need a GPU and the notebook session, so they are only in the main notebook.

## Run in Google Colab

1. Click the badge above.
2. Run the two cells in order (**Runtime > Run all**). A CPU runtime is enough.
3. Open the `gradio.live` link printed under the second cell.

`app.py` must run as a script from the cloned repo, so do not paste its code into a cell. The notebook does the clone for you.

## Run locally

```bash
git clone https://github.com/Tahir64506/nids-nsl-kdd.git
cd nids-nsl-kdd
pip install -r requirements.txt
python demo/app.py
```

Open http://127.0.0.1:7860. If `data/KDDTrain+.txt.zip` and `data/KDDTest+.txt.zip` are missing, the app downloads them from the [Hugging Face dataset](https://huggingface.co/datasets/Tahir64506/nsl-kdd).

## Notes

- The saved preprocessing needs scikit-learn 1.6.1.
- The 20 records in "Load a record from KDDTest+" are the same 20 records as in the notebook (4 per class, seed 42). Record 19 is the U2R example from the screenshots.
- With the MLP, record 19 is predicted U2R with 79.6% attack probability. The screenshots show Kumo large, which gives 88.0%.
