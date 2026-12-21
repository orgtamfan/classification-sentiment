
## Project Structure

The project is organized into the following directories and files:

```text
classification-sentiment/
│
├── data/
│   ├── raw/
│   │   ├── cs2_comments_raw.json
│   │   ├── valorant_comments_raw.json
│   │   └── reddit_comments_raw.json
│   │
│   ├── processed/
│   │   ├── comments_preprocessed.csv
│   │   ├── sentiment_labels_vader.csv
│   │   └── tfidf/
│   │       ├── X_train.npz
│   │       ├── X_test.npz
│   │       ├── train_metadata.csv
│   │       ├── test_metadata.csv
│   │       ├── tfidf_vectorizer.joblib
│   │       └── tfidf_features.csv
│   │
│   └── slang_dict.json
│
├── src/
│   ├── preprocessing/
│   │   └── text_preprocessing.py
│   │
│   ├── prepare_labels.py
│   ├── extract_tfidf.py
│   └── train_and_evaluate.py
│
├── models/
│   ├── dummy_baseline.joblib
│   ├── multinomial_nb.joblib
│   ├── complement_nb.joblib
│   └── linear_svm.joblib
│
├── reports/
│   ├── model_comparison_metrics.csv
│   ├── community_comparison.csv
│   ├── figures/
│   └── README.md
│
└── README.md
```

### Directory Description

| Directory/File | Description |
|---|---|
| `data/raw/` | Contains raw Reddit comment datasets for CS2 and VALORANT. |
| `data/processed/` | Stores cleaned comments and sentiment-labeled datasets. |
| `data/processed/tfidf/` | Contains TF-IDF feature matrices, vectorizer, and dataset metadata. |
| `data/slang_dict.json` | Contains slang and gaming terminology normalization mappings. |
| `src/preprocessing/` | Contains text preprocessing implementation. |
| `src/prepare_labels.py` | Generates sentiment labels using VADER. |
| `src/extract_tfidf.py` | Performs train-test splitting and TF-IDF feature extraction. |
| `src/train_and_evaluate.py` | Performs model training, hyperparameter tuning, and evaluation. |
| `models/` | Stores trained machine learning models. |
| `reports/` | Contains model evaluation metrics and community comparison results. |
| `reports/figures/` | Stores generated evaluation visualizations. |
| `README.md` | Main project documentation. |
