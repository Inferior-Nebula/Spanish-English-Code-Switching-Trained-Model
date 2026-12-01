
import json

from pathlib import Path
from transformers import AutoTokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.jsonl"

MODEL_NAME = "xlm-roberta-base"

LABELS = [
    "ambiguous",
    "fw",
    "lang1",
    "lang2",
    "mixed",
    "ne",
    "other",
    "unk"
]

label2id = {
    label: index
    for index, label in enumerate(LABELS)
}

id2label = {
    index: label
    for label, index in label2id.items()
}


def main():
    print("Loading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print("Loading training dataset...")

    with open(TRAIN_PATH, "r", encoding="utf-8") as file:
        first_sentence = json.loads(file.readline())

    words = first_sentence["words"]
    labels = first_sentence["lid"]

    print("\nOriginal words:")
    print(words)

    print("\nOriginal labels:")
    print(labels)

    # Convert words into XLM-RoBERTa tokens.
    encoding = tokenizer(
        words,
        is_split_into_words=True,
        truncation=True,
        max_length=128
    )

    word_ids = encoding.word_ids()

    # Assign the original word's label to its first subword.
    # Special tokens and continuation subwords receive -100.
    aligned_labels = []
    previous_word_id = None

    for word_id in word_ids:

        if word_id is None:
            aligned_labels.append(-100)

        elif word_id != previous_word_id:
            aligned_labels.append(
                label2id[labels[word_id]]
            )

        else:
            aligned_labels.append(-100)

        previous_word_id = word_id

    tokens = tokenizer.convert_ids_to_tokens(
        encoding["input_ids"]
    )

    print("\n========== TOKEN ALIGNMENT ==========")

    for token, word_id, label_id in zip(
        tokens,
        word_ids,
        aligned_labels
    ):
        if label_id == -100:
            label_name = "IGNORED"
        else:
            label_name = id2label[label_id]

        print(
            f"Token: {token:20} "
            f"Word ID: {str(word_id):5} "
            f"Label: {label_name}"
        )

    print("\nOriginal word count:", len(words))
    print("Token count:", len(tokens))
    print("Aligned label count:", len(aligned_labels))

    assert len(tokens) == len(aligned_labels)


if __name__ == "__main__":
    main()
