
import json
import joblib
import numpy as np

from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score
)
from sklearn.pipeline import Pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"


def load_dataset(split):
    file_path = PROCESSED_DIR / f"{split}.jsonl"

    data = []

    with open(file_path, "r", encoding="utf-8") as file:
        for line in file:
            data.append(json.loads(line))

    return data


def extract_features(data):
    contexts = []
    labels = []

    for sentence in data:
        words = sentence["words"]
        sentence_labels = sentence["lid"]

        if len(words) != len(sentence_labels):
            raise ValueError("Word/label length mismatch")

        for i, word in enumerate(words):
            previous_word = (
                words[i - 1].lower() if i > 0 else "<BOS>"
            )

            next_word = (
                words[i + 1].lower()
                if i < len(words) - 1
                else "<EOS>"
            )

            context = (
                f"{previous_word} "
                f"{word.lower()} "
                f"{next_word}"
            )

            contexts.append(context)
            labels.append(sentence_labels[i])

    return contexts, labels


def main():
    print("Loading datasets...")

    train_data = load_dataset("train")
    validation_data = load_dataset("validation")

    print("Extracting training features...")

    X_train, y_train = extract_features(train_data)

    print("Extracting validation features...")

    X_val, y_val = extract_features(validation_data)

    print(f"Training tokens: {len(X_train):,}")
    print(f"Validation tokens: {len(X_val):,}")

    model = Pipeline([
        (
            "vectorizer",
            TfidfVectorizer(
                analyzer="char",
                ngram_range=(2, 5),
                min_df=2,
                max_features=50000,
                sublinear_tf=True,
                dtype=np.float32
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=200,
                C=1.0
            )
        )
    ])

    print("\nTraining Logistic Regression model...")

    model.fit(X_train, y_train)

    print("\nMaking validation predictions...")

    predictions = model.predict(X_val)

    accuracy = accuracy_score(y_val, predictions)

    macro_f1 = f1_score(
        y_val,
        predictions,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_val,
        predictions,
        average="weighted",
        zero_division=0
    )

    print("\n========== MODEL RESULTS ==========")
    print(f"Accuracy:    {accuracy:.4f}")
    print(f"Macro F1:    {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")

    print("\n========== CLASSIFICATION REPORT ==========")

    print(
        classification_report(
            y_val,
            predictions,
            zero_division=0
        )
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODEL_DIR / "logistic_regression_baseline.joblib"

    joblib.dump(model, model_path)

    print(f"\nModel saved to: {model_path}")


if __name__ == "__main__":
    main()
