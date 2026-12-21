Reddit Comment Sentiment Classification: CS2 and VALORANT

A machine learning project for classifying Reddit comments into positive, neutral, and negative sentiment categories. This project focuses on comments from the Counter-Strike 2 (CS2) and VALORANT communities and compares the performance of Naive Bayes and Support Vector Machine (SVM) algorithms.

Table of Contents
Project Overview
Data Sources
Project Structure
Methodology and Workflow
Machine Learning Models
Installation
Running the Pipeline
Evaluation Results
Community Sentiment Comparison
Output Files
Limitations
Project Overview

This project analyzes sentiment in Reddit comments from two gaming communities:

Counter-Strike 2 (CS2): r/GlobalOffensive
VALORANT: r/VALORANT

The main objectives are:

Collect and preprocess Reddit comments from both gaming communities.
Assign sentiment labels using VADER sentiment analysis.
Extract textual features using Term Frequency-Inverse Document Frequency (TF-IDF).
Train and optimize multiple machine learning classification algorithms.
Evaluate model performance using cross-validation and an independent test set.
Compare predicted sentiment distributions between CS2 and VALORANT communities.

The classification task consists of three sentiment categories:

Positive
Neutral
Negative
Data Sources

The raw datasets are stored in data/raw/.

Game	Subreddit	Data File
CS2	r/GlobalOffensive	cs2_comments_raw.json
VALORANT	r/VALORANT	valorant_comments_raw.json
Combined	Both communities	reddit_comments_raw.json

The available dataset contains approximately 5,000 comments per subreddit, or approximately 10,000 comments combined.

The preprocessing pipeline reads the available *_raw.json files and removes duplicate comments based on comment_id.

Dataset scope: The data represents only the two selected subreddits and should not be interpreted as representative of all CS2 or VALORANT players. The observation period is determined by the comment_created_at values in the source data.

Project Structure
text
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
│
└── README.md

Methodology and Workflow

The project consists of eight main stages.

1. Data Collection

Reddit comments are obtained from the CS2 and VALORANT subreddits and stored in JSON format.

The datasets are combined during preprocessing. Duplicate comments are removed based on their unique comment_id to avoid duplicate records.

2. Text Preprocessing

The preprocessing stage prepares raw comments for sentiment analysis and machine learning.

The implemented operations include:

Text cleaning and removal of unnecessary characters.
Slang and gaming terminology normalization using slang_dict.json.
English stopword removal.
Porter stemming.
Preservation of negation terms to retain important sentiment information.

The preprocessing output is saved to:

data/processed/comments_preprocessed.csv

3. Sentiment Labeling Using VADER

Sentiment labels are initially generated using the VADER (Valence Aware Dictionary and sEntiment Reasoner) sentiment analyzer.

VADER calculates a compound sentiment score ranging from -1 to +1.

The default classification thresholds are:

Compound Score	Sentiment
>= 0.05	Positive
<= -0.05	Negative
Between -0.05 and 0.05	Neutral

The resulting labels are stored in:

data/processed/sentiment_labels_vader.csv

Each generated record contains a review_status field, initially set to pending.

The supported review statuses are:

pending: Label has not been reviewed.
accepted: Automatically generated label has been accepted.
corrected: Label has been corrected through manual review.

For corrected records, the sentiment field must contain the reviewed label.

Important: The current feature extraction implementation validates the review status but does not exclude records with pending status. Therefore, manually reviewing and finalizing labels before training is recommended. The current pipeline should not be interpreted as automatically filtering only human-reviewed labels.

4. Train-Test Splitting

The labeled dataset is divided into training and testing partitions using StratifiedGroupKFold.

The target split ratio is:

80% Training data
20% Testing data

The splitting strategy uses post_id as the grouping variable.

This ensures that comments originating from the same Reddit post cannot appear in both training and testing partitions.

The implementation also checks that:

All three sentiment classes are present in both partitions.
No duplicate comment_id values exist across partitions.
No overlapping post_id values exist across partitions.

The actual train-test ratio may differ slightly from 80:20 because the splitting process preserves complete post groups.

Identical cleaned text across different posts is reported but retained because repeated short comments may represent legitimate observations.

5. TF-IDF Feature Extraction

TF-IDF is used to represent textual comments as numerical feature vectors.

The feature extraction configuration includes:

Maximum features: 10,000.
N-gram range: (1, 2), including unigrams and bigrams.

The feature extraction stage generates the following artifacts:

X_train.npz
X_test.npz
tfidf_vectorizer.joblib
tfidf_features.csv
train_metadata.csv
test_metadata.csv

The vectorizer is fitted only on the training partition and subsequently applied to the testing partition using transform().

This prevents information from the test partition from influencing vocabulary construction and inverse document frequency calculations.

TF-IDF during model training

A separate TF-IDF process is implemented inside the Scikit-learn Pipeline during model training and hyperparameter optimization.

In this process, the vectorizer is fitted independently within each cross-validation training fold.

This approach ensures that validation data does not influence the TF-IDF vocabulary or IDF statistics used to train the corresponding fold.

The two TF-IDF implementations serve different purposes:

Dataset preparation and feature artifact generation.
Leakage-safe feature extraction during cross-validation and model optimization.
6. Model Training and Hyperparameter Optimization

Three machine learning algorithms are evaluated:

Algorithm	Hyperparameter	Search Values
Multinomial Naive Bayes	alpha	0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0
Complement Naive Bayes	alpha	0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0
Linear SVM	C	0.05, 0.1, 0.5, 1.0, 2.0, 5.0

A DummyClassifier using the most frequent class is also implemented as a baseline.

Cross-validation configuration

Method: StratifiedGroupKFold.
Number of folds: 5.
Grouping variable: post_id.
Hyperparameter optimization: GridSearchCV.
Optimization metric: Macro F1-score.
Random state: 42.

TF-IDF and the classifier are integrated into a single Scikit-learn Pipeline.

GridSearchCV evaluates the candidate hyperparameters and selects the configuration with the highest mean cross-validation Macro F1-score.

After optimization, the selected pipeline is fitted on the complete training partition and saved in models/.

7. Final Model Evaluation

The optimized models are evaluated using the independent held-out test partition.

The evaluation metrics include:

Accuracy
Macro Precision
Macro Recall
Macro F1-score
Weighted F1-score

Confusion matrices are also generated to visualize the classification performance across the three sentiment categories.

Cross-validation results are used for model selection, while test metrics are used to assess the final performance on unseen data.

8. Community Sentiment Comparison

The final stage compares CS2 and VALORANT using predictions from the Linear SVM model.

The analysis includes:

Number of test samples per community.
Classification accuracy per community.
Macro F1-score per community.
Predicted positive sentiment percentage.
Predicted neutral sentiment percentage.
Predicted negative sentiment percentage.

The predicted sentiment distribution represents the model's output on the test dataset, not verified sentiment proportions of the entire Reddit communities.

Installation

The project requires Python and the following libraries:

pandas
numpy
scipy
scikit-learn
joblib
matplotlib
seaborn
nltk
vaderSentiment

Install the dependencies using:

bash
python -m pip install pandas numpy scipy scikit-learn joblib matplotlib seaborn nltk vaderSentiment

Running the Pipeline

Run the following commands sequentially from the project root directory.

Step 1. Text preprocessing

bash
python -m src.preprocessing.text_preprocessing


Step 2. Generate sentiment labels

bash
python -m src.prepare_labels


The generated labels are initially marked as pending. Review and finalize labels before proceeding if human-reviewed labels are required.

The labeling module does not overwrite an existing output file by default. To generate a new output file, use --output. Use --overwrite only after preserving existing manual annotations.

Step 3. Split data and extract TF-IDF features

bash
python -m src.extract_tfidf


This stage generates the training and testing feature artifacts and metadata.

Step 4. Train and evaluate models

bash
python -m src.train_and_evaluate


This stage performs cross-validation, hyperparameter optimization, final test evaluation, model comparison, and visualization generation.

The complete execution order is:

bash
python -m src.preprocessing.text_preprocessing
python -m src.prepare_labels
python -m src.extract_tfidf
python -m src.train_and_evaluate


The preprocessing module downloads the required NLTK resources if they are not already available.

For available command-line options, run:

bash
python -m src.prepare_labels --help
python -m src.extract_tfidf --help

Evaluation Results

The following results are obtained from the available experiment report, reports/model_comparison_metrics.csv.

The evaluation uses automatically generated VADER labels as reference labels.

Model	Best Parameters	CV Macro F1	Test Accuracy	Macro Precision	Macro Recall	Test Macro F1	Weighted F1
Dummy Baseline	{}	0.2140	47.21%	0.1574	0.3333	0.2138	0.3028
Multinomial NB	alpha=0.05	0.5184	57.40%	0.5714	0.4960	0.4917	0.5343
Complement NB	alpha=0.2	0.5699	60.09%	0.5674	0.5587	0.5524	0.5913
Linear SVM	C=2.0	0.7063	70.84%	0.6892	0.6835	0.6856	0.7063

Based on the available results, Linear SVM achieves the highest cross-validation Macro F1-score and test performance among the evaluated classification algorithms.

Community Sentiment Comparison

The following results are obtained using Linear SVM predictions on the held-out test dataset.

Community	Test Samples	Accuracy	Macro F1	Predicted Positive	Predicted Neutral	Predicted Negative
CS2 (r/GlobalOffensive)	924	69.37%	0.6800	44.16%	33.44%	22.40%
VALORANT (r/VALORANT)	1,048	72.14%	0.6814	54.01%	21.09%	24.90%

The results show differences in the predicted sentiment distributions between the two gaming communities.

VALORANT has a higher predicted positive sentiment proportion, while CS2 has a higher predicted neutral sentiment proportion in the evaluated test samples.

These findings should be interpreted as model-based observations rather than definitive measurements of overall community sentiment.

Output Files

The main generated outputs are stored in the following directories.

Processed data (data/processed/)

comments_preprocessed.csv: Preprocessed Reddit comments.
sentiment_labels_vader.csv: Comments with VADER sentiment labels.
tfidf/: TF-IDF feature matrices, vectorizer, feature names, and dataset metadata.

Trained models (models/)

dummy_baseline.joblib
multinomial_nb.joblib
complement_nb.joblib
linear_svm.joblib

Evaluation reports (reports/)

model_comparison_metrics.csv: Performance comparison of all classification models.
community_comparison.csv: Evaluation results and predicted sentiment distributions for CS2 and VALORANT.

Visualizations (reports/figures/)

confusion_matrices.png: Confusion matrices for the evaluated models.
sentiment_comparison_cs2_vs_valorant.png: Predicted sentiment distribution comparison between CS2 and VALORANT.
Limitations

Several limitations should be considered when interpreting the experimental results.

Automatic sentiment labeling: Sentiment labels are generated using VADER. Consequently, the evaluation measures model agreement with automatically generated labels rather than independently verified human sentiment judgments.
Manual annotation: Although the dataset supports review statuses (pending, accepted, and corrected), the current feature extraction code does not filter out pending records. Independent human annotation is needed for human-validated performance evaluation.
Repeated text: Comments with identical cleaned text across different Reddit posts are retained. Such overlaps may affect the interpretation of generalization performance.
Emoji removal: Emojis are removed during preprocessing, even though they may contain useful sentiment information.
Annotator agreement: Cohen's Kappa and inter-annotator agreement are not reported because independent annotations from multiple reviewers are not currently available.
SVM decision scores: Linear SVM does not provide calibrated class probabilities by default. Its inference output therefore reports decision scores rather than probabilities.
Community representation: The datasets cover only the selected subreddits and observation period. The results cannot automatically be generalized to all players or gaming communities.
Predicted sentiment distribution: Community sentiment percentages are based on Linear SVM predictions on the held-out test samples, not human-verified sentiment proportions.
License and Usage

This repository is intended for educational and research purposes involving text preprocessing, sentiment analysis, and machine learning classification.

The results should be interpreted within the scope and limitations of the available Reddit datasets and automatic sentiment labeling methodology.
