import ast
import shlex
import re
import pandas as pd
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "raw"

def parse_array(value):
    if pd.isna(value):
        return []

    value = value.strip()

    if not value.startswith("[") or not value.endswith("]"):
        raise ValueError(f"Invalid array format: {value[:100]}")

    value = value[1:-1]

    tokens = []
    i = 0

    while i < len(value):

        # Skip whitespace and newlines
        if value[i].isspace():
            i += 1
            continue

        # Each token should begin with a quote
        if value[i] not in ("'", '"'):
            raise ValueError(
                f"Unexpected character at position {i}: "
                f"{value[i:i+30]!r}"
            )

        quote = value[i]
        start = i
        i += 1

        # Find the matching, unescaped closing quote
        while i < len(value):

            if value[i] == "\\":
                i += 2
                continue

            if value[i] == quote:
                i += 1
                break

            i += 1

        else:
            raise ValueError(
                f"Unclosed quotation in array: {value[:200]!r}"
            )

        # Decode the individual Python string literal
        token = ast.literal_eval(value[start:i])
        tokens.append(token)

    return tokens


def main():
    for split in ["train", "validation", "test"]:

        print(f"\n--- {split.upper()} ---", flush=True)

        file_path = DATA_DIR / f"lid_spaeng_{split}.csv"
        df = pd.read_csv(file_path)

        print("Number of sentences:", len(df), flush=True)

        label_counts = Counter()
        mismatches = 0

        for i, (words_raw, labels_raw) in enumerate(
            zip(df["words"], df["lid"])
        ):
            words = parse_array(words_raw)
            labels = parse_array(labels_raw)

            if len(words) != len(labels):
                mismatches += 1

            label_counts.update(labels)

            if (i + 1) % 5000 == 0:
                print(
                    f"Processed {i + 1}/{len(df)} sentences",
                    flush=True
                )

        print("Label distribution:", label_counts)
        print("Token/label mismatches:", mismatches)

        if split != "test":
            words = parse_array(df.iloc[0]["words"])
            labels = parse_array(df.iloc[0]["lid"])

            print("\nExample:")
            for word, label in zip(words, labels):
                print(f"{word:20} -> {label}")


if __name__ == "__main__":
    main()
