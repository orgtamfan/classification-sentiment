# Reddit Sentiment Classification: CS2 vs VALORANT

Machine-learning project for classifying sentiment in Reddit comments from the
CS2 (`r/GlobalOffensive`) and VALORANT (`r/VALORANT`) communities. Comments are
classified as **positive**, **neutral**, or **negative**.

The pipeline preprocesses the text, generates labels with VADER, extracts
TF-IDF features, and compares Naive Bayes models with a Linear SVM.

## Results

Linear SVM was the best model in the current experiment.

| Model | Test accuracy | Macro F1 |
|---|---:|---:|
| Dummy baseline | 47.21% | 0.2138 |
| Multinomial Naive Bayes | 57.40% | 0.4917 |
| Complement Naive Bayes | 60.09% | 0.5524 |
| **Linear SVM** | **70.84%** | **0.6856** |

The complete metrics are available in
[`reports/model_comparison_metrics.csv`](reports/model_comparison_metrics.csv).

![Confusion matrices for the evaluated models](reports/figures/confusion_matrices.png)

## Dataset

The repository includes approximately 10,000 Reddit comments from the two
communities. Raw files are stored in `data/raw/` and are deduplicated by
`comment_id` during preprocessing.

To use another dataset, each `*_raw.json` file must include:

| Field | Purpose |
|---|---|
| `game` | Game/community name. |
| `post_id` | Keeps comments from one post in the same split. |
| `comment_id` | Unique comment identifier. |
| `comment_text` | Text to analyze. |

## Project Structure

```text
data/       Raw data, processed data, and TF-IDF artifacts
src/        Preprocessing, labeling, feature extraction, and training scripts
models/     Saved trained models
reports/    Metrics, community comparison, and figures
```

## Setup

Requires Python 3.10+.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The preprocessing script downloads the required NLTK resources automatically
when they are not available.

## Run the Pipeline

Run these commands from the project root:

```bash
python -m src.preprocessing.text_preprocessing
python -m src.prepare_labels
python -m src.extract_tfidf
python -m src.train_and_evaluate
```

The default split is grouped by `post_id`, uses a target 80/20 train-test
partition, and a fixed random seed of `42`. This prevents comments from the
same Reddit post appearing in both partitions.

Use `--help` to see options for labeling and TF-IDF extraction:

```bash
python -m src.prepare_labels --help
python -m src.extract_tfidf --help
```

## Predict a Comment

Trained model files must already be present in `models/`.

```python
from src.train_and_evaluate import predict_sentiment

result = predict_sentiment(
    "The latest CS2 update feels amazing!",
    model_name="Linear SVM",
)

print(result["predicted_sentiment"])
```

Available model names are `Dummy Baseline`, `Multinomial Naive Bayes`,
`Complement Naive Bayes`, and `Linear SVM`.

## Notes

- Labels are generated automatically from VADER compound scores; there is no
  separate review or correction stage.
- Reported metrics measure agreement with VADER-generated labels, not an
  independent sentiment benchmark.
- Community sentiment percentages use held-out test samples and should not be
  treated as sentiment estimates for every CS2 or VALORANT player.

## Author

Olan Siallagan — [@orgtamfan](https://github.com/orgtamfan)
