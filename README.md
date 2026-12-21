# Reddit Comment Sentiment Classification: CS2 vs VALORANT

A Machine Learning research project that analyzes and classifies Reddit comments from the **Counter-Strike 2 (CS2)** and **VALORANT** communities into positive, neutral, and negative sentiment categories using Natural Language Processing (NLP) and Machine Learning algorithms.

The project compares Multinomial Naive Bayes, Complement Naive Bayes, and Linear Support Vector Machine (SVM) to identify the best-performing classification model.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Research Objectives](#research-objectives)
3. [Research Scope](#research-scope)
4. [Dataset](#dataset)
5. [Technologies and Libraries](#technologies-and-libraries)
6. [Project Architecture](#project-architecture)
7. [Methodology](#methodology)
8. [Data Preprocessing](#data-preprocessing)
9. [Sentiment Labeling](#sentiment-labeling)
10. [Feature Extraction](#feature-extraction)
11. [Model Training](#model-training)
12. [Model Evaluation](#model-evaluation)
13. [Experimental Results](#experimental-results)
14. [Community Sentiment Comparison](#community-sentiment-comparison)
15. [Visualizations](#visualizations)
16. [Installation and Setup](#installation-and-setup)
17. [How to Run](#how-to-run)
18. [Making Predictions](#making-predictions)
19. [Output Files](#output-files)
20. [Research Limitations](#research-limitations)
21. [Future Improvements](#future-improvements)
22. [Reproducibility Notes](#reproducibility-notes)
23. [Conclusion](#conclusion)

---

## Project Overview

Online gaming communities provide a large amount of user-generated content that reflects player experiences, opinions, feedback, and reactions to game updates.

This research explores sentiment classification in two gaming communities on Reddit:

- **Counter-Strike 2:** `r/GlobalOffensive`
- **VALORANT:** `r/VALORANT`

The project applies Natural Language Processing techniques to process Reddit comments and classify their sentiment into three categories:

| Sentiment | Description |
|---|---|
| Positive | Comments expressing satisfaction, appreciation, or favorable opinions. |
| Neutral | Comments expressing factual information or opinions without a clearly positive or negative tone. |
| Negative | Comments expressing dissatisfaction, criticism, or unfavorable opinions. |

The research also compares different machine learning algorithms to evaluate their effectiveness in classifying gaming-related discussions.

## Research Objectives

The primary objectives are:

1. Collect and process Reddit comments from CS2 and VALORANT communities.
2. Clean and normalize informal gaming-related text.
3. Generate sentiment labels using VADER.
4. Transform textual data into numerical representations using TF-IDF.
5. Train and compare multiple machine learning classification algorithms.
6. Evaluate model performance using standard classification metrics.
7. Compare predicted sentiment distributions between the two gaming communities.

## Research Scope

This research focuses on:

- English-language Reddit comments.
- Two selected gaming communities.
- Three sentiment categories: positive, neutral, and negative.
- Traditional machine learning classification algorithms.
- TF-IDF as the primary text feature extraction technique.
- Automatic sentiment labeling using VADER.

The results represent the collected Reddit dataset and should not be generalized to all CS2 or VALORANT players.

## Dataset

The dataset consists of Reddit comments collected from two gaming communities.

| Game | Subreddit | Raw Dataset |
|---|---|---|
| Counter-Strike 2 | `r/GlobalOffensive` | `cs2_comments_raw.json` |
| VALORANT | `r/VALORANT` | `valorant_comments_raw.json` |
| Combined | Both communities | `reddit_comments_raw.json` |

The available raw data contains approximately:

- 5,000 CS2 comments.
- 5,000 VALORANT comments.
- Approximately 10,000 combined comments before duplicate removal.

The combined dataset may contain comments already present in the individual datasets. Duplicate comments are removed using their unique `comment_id`.

### Dataset Attributes

Depending on the available source records, the dataset contains information such as:

- `game`
- `subreddit`
- `post_id`
- `post_title`
- `comment_id`
- `comment_text`
- `comment_score`
- `comment_created_at`
- `author`

The `comment_text` field is the primary text input for sentiment analysis.

### Required Input Schema

To run the pipeline with a new dataset, place one or more `*_raw.json` files in
`data/raw/`. Each file must be a JSON array (or JSON records readable by
Pandas) with these fields:

| Field | Required | Purpose |
|---|---:|---|
| `game` | Yes | Community/game label, for example `CS2` or `VALORANT`. |
| `post_id` | Yes | Groups comments during splitting to prevent post-level leakage. |
| `comment_id` | Yes | Unique identifier used for duplicate detection. |
| `comment_text` | Yes | Raw text analyzed for sentiment. |
| `subreddit` | No | Included in processed outputs when available. |
| `post_title`, `comment_score`, `comment_created_at`, `author` | No | Preserved as metadata when available. |

`comment_id` and `post_id` must not be empty. Duplicate `comment_id` values are
removed only when their game, post, and text values agree; conflicting duplicates
stop the pipeline so that source-data issues can be corrected.

## Technologies and Libraries

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Dataset manipulation and processing |
| NumPy | Numerical operations |
| NLTK | Tokenization, stopwords, and stemming |
| VADER Sentiment | Automatic sentiment labeling |
| Scikit-learn | Feature extraction, model training, tuning, and evaluation |
| SciPy | Sparse matrix operations |
| Joblib | Saving and loading trained models |
| Matplotlib | Data visualization |
| Seaborn | Confusion matrix visualization |

### Machine Learning Algorithms

- Multinomial Naive Bayes
- Complement Naive Bayes
- Linear Support Vector Machine (SVM)
- Dummy Classifier (baseline)

## Project Architecture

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
│   └── figures/
│       ├── confusion_matrices.png
│       └── sentiment_comparison_cs2_vs_valorant.png
│
└── README.md
```

### Directory Description

| Directory/File | Description |
|---|---|
| `data/raw/` | Original Reddit comment datasets. |
| `data/processed/` | Cleaned comments and generated sentiment labels. |
| `data/processed/tfidf/` | TF-IDF matrices, vectorizer, and metadata. |
| `data/slang_dict.json` | Gaming slang normalization dictionary. |
| `src/preprocessing/` | Text cleaning and preprocessing implementation. |
| `src/prepare_labels.py` | Automatic sentiment labeling using VADER. |
| `src/extract_tfidf.py` | Dataset splitting and TF-IDF feature extraction. |
| `src/train_and_evaluate.py` | Model training, hyperparameter tuning, and evaluation. |
| `models/` | Serialized machine learning models. |
| `reports/` | Evaluation metrics and comparison results. |
| `reports/figures/` | Generated research visualizations. |

## Methodology

The research follows a sequential machine learning pipeline.

```text
Reddit Raw Comments
        |
        v
Data Integration
        |
        v
Duplicate Removal
        |
        v
Text Preprocessing
        |
        v
VADER Sentiment Labeling
        |
        v
Human Review Status
        |
        v
Stratified Group Train-Test Split
        |
        v
TF-IDF Feature Extraction
        |
        v
Model Training and Hyperparameter Tuning
        |
        v
Model Evaluation
        |
        v
CS2 vs VALORANT Comparison
        |
        v
Research Reports and Visualizations
```

### 1. Data Integration

The raw JSON datasets are loaded and combined into a single dataset.

Duplicate comments are identified using `comment_id`. Conflicting records with the same ID are checked before duplicate removal.

### 2. Text Preprocessing

Reddit comments contain informal language, gaming slang, URLs, emojis, and Markdown formatting. These elements require preprocessing before feature extraction.

### 3. Sentiment Labeling

VADER analyzes the original comment text and assigns one of three sentiment labels.

### 4. Feature Extraction

TF-IDF transforms the cleaned text into numerical feature vectors.

### 5. Model Training

Multiple machine learning algorithms are trained and tuned using grouped cross-validation.

### 6. Model Evaluation

The trained models are evaluated using a separate test dataset.

### 7. Community Comparison

The selected Linear SVM model is used to analyze predicted sentiment distributions in the CS2 and VALORANT test subsets.

## Data Preprocessing

The preprocessing pipeline is implemented in:

`src/preprocessing/text_preprocessing.py`

The following operations are applied:

1. Decode HTML entities.
2. Remove URLs and hyperlinks.
3. Remove Reddit mentions.
4. Remove Reddit Markdown formatting.
5. Remove Unicode emojis and symbols.
6. Remove ASCII emoticons.
7. Remove corrupted and unsupported characters.
8. Convert text to lowercase.
9. Normalize repeated characters.
10. Normalize gaming slang and terminology.
11. Remove standalone numbers.
12. Remove punctuation.
13. Remove unnecessary characters.
14. Normalize whitespace.
15. Tokenize text.
16. Remove short tokens.
17. Remove English stopwords.
18. Apply Porter Stemming.
19. Remove short tokens again after stemming.

### Gaming Slang Normalization

A custom dictionary is maintained in:

`data/slang_dict.json`

This dictionary maps informal gaming expressions into standardized terms.

The purpose is to reduce vocabulary variations and improve text consistency.

### Negation Handling

Negation words such as `not`, `no`, `never`, and common negative contractions are retained during stopword removal.

This is important because negation can change the meaning and sentiment of a sentence.

The final preprocessed dataset is saved as:

`data/processed/comments_preprocessed.csv`

## Sentiment Labeling

Sentiment labels are generated using **VADER (Valence Aware Dictionary and sEntiment Reasoner)**.

VADER is a lexicon and rule-based sentiment analysis tool designed to evaluate sentiment in social media text.

The labeling process uses the compound sentiment score.

### Sentiment Classification Rules

| Compound Score | Assigned Label |
|---|---|
| >= 0.05 | Positive |
| <= -0.05 | Negative |
| Between -0.05 and 0.05 | Neutral |

The output is saved as:

`data/processed/sentiment_labels_vader.csv`

### Human Review Workflow

The generated labels include a `review_status` column.

| Status | Meaning |
|---|---|
| `pending` | Label has not been manually reviewed. |
| `accepted` | Automatically generated label has been accepted by a reviewer. |
| `corrected` | Label has been manually corrected. |

Corrected records must have their `sentiment` field updated to the reviewed class.

**Important:** Automatically generated VADER labels are not equivalent to human-annotated ground truth. The current reported model evaluation measures agreement with VADER-generated labels.

## Feature Extraction

The project uses **Term Frequency-Inverse Document Frequency (TF-IDF)** to convert text into numerical feature vectors.

TF-IDF helps represent the importance of words and phrases within a collection of documents.

The implementation is located in:

`src/extract_tfidf.py`

### Configuration

- Feature extraction: TF-IDF.
- N-gram range: Unigrams and bigrams.
- Maximum features: 10,000.
- Dataset split target: 80% training and 20% testing.
- Splitting strategy: StratifiedGroupKFold.

### Data Leakage Prevention

The dataset is split by `post_id` rather than randomly splitting individual comments.

This ensures comments from the same Reddit post do not appear in both training and test datasets.

Additional checks verify:

- No overlapping `comment_id` between partitions.
- No overlapping `post_id` between partitions.
- All three sentiment classes are represented in both partitions.
- Metadata and feature matrix dimensions are consistent.

The TF-IDF vectorizer is fitted inside the scikit-learn training pipeline during cross-validation to prevent vocabulary leakage from validation data.

## Model Training

The implementation is located in:

`src/train_and_evaluate.py`

Four classification models are evaluated.

### 1. Dummy Classifier

A baseline model using the most frequent training class.

It provides a reference point for determining whether machine learning models perform better than a simple majority-class prediction.

### 2. Multinomial Naive Bayes

A probabilistic classification algorithm based on Bayes' theorem.

It is commonly used for text classification and works with non-negative TF-IDF features.

### 3. Complement Naive Bayes

An extension of Naive Bayes designed to improve classification performance, particularly in imbalanced datasets.

It estimates class probabilities using statistics from the complementary classes.

### 4. Linear Support Vector Machine

Linear SVM finds a decision boundary that separates different sentiment classes.

It is particularly suitable for high-dimensional text classification tasks.

### Hyperparameter Optimization

GridSearchCV is used to identify suitable hyperparameters.

| Model | Hyperparameter |
|---|---|
| Multinomial Naive Bayes | `alpha` |
| Complement Naive Bayes | `alpha` |
| Linear SVM | `C` |

The search uses stratified group-based 5-fold cross-validation.

The optimization objective is **Macro F1-score**.

## Model Evaluation

The models are evaluated using the following metrics:

| Metric | Purpose |
|---|---|
| Accuracy | Measures the overall proportion of correct predictions. |
| Precision (Macro) | Measures classification precision across sentiment classes. |
| Recall (Macro) | Measures classification recall across sentiment classes. |
| F1-score (Macro) | Measures the harmonic mean of macro precision and recall. |
| F1-score (Weighted) | Calculates F1-score while accounting for class support. |
| Confusion Matrix | Shows correct and incorrect predictions for each class. |

Macro F1 is particularly important because it gives equal weight to each sentiment category, regardless of class frequency.

## Experimental Results

The following results are from the current experiment stored in `reports/model_comparison_metrics.csv`.

### Model Performance Comparison

| Algorithm | Best Parameters | CV Macro F1 | Test Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| Dummy Baseline | Default | 0.2140 | 47.21% | 0.1574 | 0.3333 | 0.2138 | 0.3028 |
| Multinomial Naive Bayes | alpha = 0.05 | 0.5184 | 57.40% | 0.5714 | 0.4960 | 0.4917 | 0.5343 |
| Complement Naive Bayes | alpha = 0.2 | 0.5699 | 60.09% | 0.5674 | 0.5587 | 0.5524 | 0.5913 |
| Linear SVM | C = 2.0 | **0.7063** | **70.84%** | **0.6892** | **0.6835** | **0.6856** | **0.7063** |

### Key Findings

- Linear SVM achieved the highest test accuracy of 70.84%.
- Linear SVM also achieved the highest Macro F1-score of 0.6856.
- Complement Naive Bayes outperformed Multinomial Naive Bayes in this experiment.
- All three machine learning classifiers performed better than the Dummy Baseline.
- Linear SVM demonstrated the strongest overall classification performance among the evaluated models.

Based on these results, Linear SVM is selected as the primary model for the community comparison.

## Community Sentiment Comparison

The project also investigates the sentiment predictions for the CS2 and VALORANT communities.

The comparison uses Linear SVM predictions on the held-out test dataset.

### Community Evaluation

| Community | Test Samples | Accuracy | Macro F1 |
|---|---:|---:|---:|
| CS2 (`r/GlobalOffensive`) | 924 | 69.37% | 0.6800 |
| VALORANT (`r/VALORANT`) | 1,048 | 72.14% | 0.6814 |

### Predicted Sentiment Distribution

| Community | Positive | Neutral | Negative |
|---|---:|---:|---:|
| CS2 | 44.16% | 33.44% | 22.40% |
| VALORANT | 54.01% | 21.09% | 24.90% |

### Interpretation

Based on the model's predictions:

- VALORANT has a higher predicted positive sentiment proportion.
- CS2 has a higher predicted neutral sentiment proportion.
- VALORANT has a slightly higher predicted negative sentiment proportion.
- The two communities show different predicted sentiment distributions.

These values represent predictions from the test samples, not verified sentiment proportions across the entire Reddit communities.

## Visualizations

The project generates visualizations to support the evaluation and interpretation of experimental results.

### Confusion Matrices

`reports/figures/confusion_matrices.png`

Displays the confusion matrices for the evaluated classification models.

![Confusion matrices for the evaluated models](reports/figures/confusion_matrices.png)

### Community Sentiment Comparison

`reports/figures/sentiment_comparison_cs2_vs_valorant.png`

Displays the predicted sentiment distribution for the CS2 and VALORANT test subsets.

![Predicted sentiment distribution: CS2 versus VALORANT](reports/figures/sentiment_comparison_cs2_vs_valorant.png)

## Installation and Setup

### Requirements

- Python 3.10 or later recommended.
- Git.
- pip package manager.

### 1. Clone the Repository

```bash
git clone https://github.com/orgtamfan/classification-sentiment.git
cd classification-sentiment
```

### 2. Create a Virtual Environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip

python -m pip install -r requirements.txt
```

The preprocessing module automatically downloads the required NLTK resources if they are missing.

If you do not use the requirements file, install `pandas`, `numpy`, `scipy`,
`scikit-learn`, `joblib`, `matplotlib`, `seaborn`, `nltk`, and `vaderSentiment`.

## How to Run

Run the following commands from the project root directory.

### Step 1: Text Preprocessing

```bash
python -m src.preprocessing.text_preprocessing
```

This processes the raw JSON datasets and generates:

`data/processed/comments_preprocessed.csv`

### Step 2: Sentiment Labeling

```bash
python -m src.prepare_labels
```

This generates VADER sentiment labels:

`data/processed/sentiment_labels_vader.csv`

The labeling script does not overwrite an existing output file by default. Use its `--help` option to inspect available options. Preserve manually reviewed labels before using `--overwrite`.

### Step 3: Feature Extraction

```bash
python -m src.extract_tfidf
```

This performs the grouped train-test split and generates TF-IDF feature artifacts.

### Step 4: Model Training and Evaluation

```bash
python -m src.train_and_evaluate
```

This performs:

- Model training.
- Hyperparameter optimization.
- Cross-validation.
- Test-set evaluation.
- Confusion matrix generation.
- Community sentiment comparison.
- Report generation.

### Command-Line Options

The labeling and TF-IDF stages accept options for alternate inputs and
reproducible experiments. View the complete help at any time:

```bash
python -m src.prepare_labels --help
python -m src.extract_tfidf --help
```

Common examples:

```bash
# Write labels to another file and use custom VADER thresholds.
python -m src.prepare_labels --output data/processed/labels_custom.csv --positive-threshold 0.10 --negative-threshold -0.10

# Re-create the default labels deliberately. This replaces the output file.
python -m src.prepare_labels --overwrite

# Use a different seed, test proportion, and vocabulary limit.
python -m src.extract_tfidf --random-state 7 --test-size 0.2 --max-features 15000
```

Keep a copy of any manually reviewed label file before using `--overwrite`.
The preprocessing, TF-IDF, training, and report stages write to their default
output paths, so rerunning them updates the existing artifacts.

## Making Predictions

The project includes an inference function in `src/train_and_evaluate.py`.

Example:

```python
from src.train_and_evaluate import predict_sentiment

comment = (
    "The latest CS2 update feels amazing. "
    "The gameplay is much smoother now!"
)

result = predict_sentiment(
    comment,
    model_name="Linear SVM"
)

print(result)
```

The function returns:

- Original comment.
- Preprocessed comment.
- Selected model.
- Predicted sentiment.
- Decision scores for Linear SVM, or class probabilities for models that support probability prediction.

Supported model names:

```python
"Dummy Baseline"
"Multinomial Naive Bayes"
"Complement Naive Bayes"
"Linear SVM"
```

The corresponding trained model must already exist in the `models/` directory.

## Output Files

| File | Description |
|---|---|
| `comments_preprocessed.csv` | Cleaned Reddit comments. |
| `sentiment_labels_vader.csv` | Sentiment-labeled comments. |
| `X_train.npz` | Training feature matrix. |
| `X_test.npz` | Testing feature matrix. |
| `train_metadata.csv` | Training metadata and labels. |
| `test_metadata.csv` | Testing metadata and labels. |
| `tfidf_vectorizer.joblib` | TF-IDF vectorizer artifact. |
| `model_comparison_metrics.csv` | Model performance comparison. |
| `community_comparison.csv` | Community evaluation and predicted sentiment distribution. |
| `confusion_matrices.png` | Model confusion matrices. |
| `sentiment_comparison_cs2_vs_valorant.png` | Community sentiment visualization. |

## Research Limitations

Several limitations should be considered when interpreting the results.

### 1. Automatic Sentiment Labels

The current sentiment labels are generated using VADER rather than independent human annotation.

Therefore, the reported model metrics measure agreement with VADER-generated labels and do not directly establish human-level sentiment classification performance.

### 2. Dataset Coverage

The dataset represents only two selected Reddit communities.

It does not represent every CS2 or VALORANT player, platform, or online community.

### 3. Emoji Removal

Emojis and emoticons are removed during preprocessing.

However, emojis can contain important sentiment information, so their removal may affect classification performance.

### 4. Repeated Text

Identical cleaned comments across different posts are reported but retained.

This means identical text may still occur across training and testing datasets even though post-level leakage is prevented.

### 5. No Independent Annotator Evaluation

Human-annotation evaluation and inter-annotator agreement, such as Cohen's Kappa, are not currently reported because the project does not contain an independently annotated dataset.

### 6. SVM Probability Interpretation

Linear SVM does not provide calibrated class probabilities by default.

The implementation reports decision scores instead of presenting them as probabilities.

### 7. Community Distribution Interpretation

Community sentiment percentages are based on model predictions from the test subsets.

They should not be interpreted as verified sentiment distributions for the entire subreddits.

## Future Improvements

Potential research and technical improvements include:

- Introduce human-annotated sentiment labels to validate automatic VADER labeling.
- Measure inter-annotator agreement using Cohen's Kappa.
- Compare VADER labels with human judgments.
- Evaluate additional NLP approaches, including word embeddings and transformer-based models.
- Investigate the effect of retaining emojis and emoticons.
- Perform more detailed error analysis for each sentiment class.
- Investigate the impact of gaming slang normalization.
- Evaluate model generalization across different Reddit communities.
- Explore temporal sentiment analysis to investigate changes in player opinions over time.

These improvements can strengthen the reliability and research contribution of the project.

## Reproducibility Notes

- The default train/test split uses `random_state=42`; record any changed seed
  alongside the generated reports.
- Grouped splitting uses `post_id`, so the exact row ratio can differ slightly
  from the requested 80/20 target while keeping posts isolated between sets.
- Training uses the labels present in `sentiment_labels_vader.csv`. If labels
  are manually corrected, rerun TF-IDF extraction and model training before
  interpreting the reports.
- The committed results and model artifacts correspond to the dataset included
  in this repository. Changing raw data, labels, package versions, or split
  parameters can change the metrics.

## Conclusion

This project demonstrates an end-to-end Natural Language Processing and Machine Learning workflow for classifying sentiment in Reddit gaming discussions.

The experiment compares three machine learning classifiers against a baseline model using TF-IDF features and grouped cross-validation.

Among the evaluated models, **Linear SVM achieved the best performance**, with 70.84% test accuracy and a 0.6856 Macro F1-score.

The community comparison also reveals differences in predicted sentiment distributions between CS2 and VALORANT.

Overall, the project provides a practical foundation for studying sentiment classification, model comparison, and opinion analysis in online gaming communities.

---

## Author

**Olan Siallagan**

GitHub: [@orgtamfan](https://github.com/orgtamfan)

Repository: [classification-sentiment](https://github.com/orgtamfan/classification-sentiment)

---

*This repository is an academic and portfolio project focused on Natural Language Processing, sentiment analysis, and machine learning model evaluation.*
