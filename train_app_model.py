import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "IMDB_Synthetic_Reviews_50K.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)


df = pd.read_csv(DATA_PATH)
train_text, test_text, train_label, test_label = train_test_split(
    df["review"],
    df["sentiment"].map({"negative": 0, "positive": 1}),
    test_size=0.2,
    random_state=42,
    stratify=df["sentiment"],
)

model = Pipeline(
    [
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("classifier", LogisticRegression(max_iter=500, random_state=42)),
    ]
)
model.fit(train_text, train_label)

probabilities = model.predict_proba(test_text)[:, 1]
predictions = (probabilities >= 0.5).astype(int)
report = classification_report(
    test_label,
    predictions,
    target_names=["Negative", "Positive"],
    output_dict=True,
)

metrics = {
    "test_accuracy": accuracy_score(test_label, predictions),
    "negative_precision": report["Negative"]["precision"],
    "negative_recall": report["Negative"]["recall"],
    "positive_precision": report["Positive"]["precision"],
    "positive_recall": report["Positive"]["recall"],
    "confusion_matrix": confusion_matrix(test_label, predictions).tolist(),
    "training_samples": len(train_text),
    "test_samples": len(test_text),
}

joblib.dump(model, MODEL_DIR / "sentiment_pipeline.joblib")
(MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

print(json.dumps(metrics, indent=2))
