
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
