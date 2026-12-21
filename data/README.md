# Data

The NSL-KDD files are not stored in this repo. They are hosted on Hugging Face:

https://huggingface.co/datasets/Tahir64506/nsl-kdd

Download these two files and put them in this folder:

- `KDDTrain+.txt.zip` (125,973 records)
- `KDDTest+.txt.zip` (22,544 records)

Terminal download (run from the repo root):

```bash
curl -L -o "data/KDDTrain+.txt.zip" "https://huggingface.co/datasets/Tahir64506/nsl-kdd/resolve/main/KDDTrain%2B.txt.zip"
curl -L -o "data/KDDTest+.txt.zip" "https://huggingface.co/datasets/Tahir64506/nsl-kdd/resolve/main/KDDTest%2B.txt.zip"
```

Original source: https://www.unb.ca/cic/datasets/nsl.html

The notebook looks for the files in `/content`, `/content/drive/MyDrive/NSL-KDD`, the current folder and `data/`. It accepts `.txt.zip`, `.txt`, `.zip` and `.csv`.
