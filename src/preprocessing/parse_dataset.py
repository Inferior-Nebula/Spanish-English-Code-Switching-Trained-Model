import csv
import json
import argparse
from pathlib import Path
from collections import Counter


def parse_array(value):
    """Parse whitespace-separated, quoted NumPy-style string arrays."""

    value = value.strip()

    if not value.startswith("[") or not value.endswith("]"):
        raise ValueError(f"Invalid array format: {value}")

    tokens = []
    i = 1
    end = len(value) - 1

    while i < end:
        while i < end and value[i].isspace():
            i += 1

        if i >= end:
            break

        quote = value[i]

        if quote not in ("'", '"'):
            raise ValueError(f"Unexpected character: {value[i]}")

        i += 1
        token = []

        while i < end:
            char = value[i]

            if char == "\\" and i + 1 < end:
                next_char = value[i + 1]

                if next_char in (quote, "\\"):
                    token.append(next_char)
                else:
                    token.extend([char, next_char])

                i += 2

            elif char == quote:
                i += 1
                break

            else:
                token.append(char)
                i += 1

        else:
            raise ValueError("Unclosed quotation mark")

        tokens.append("".join(token))

    return tokens


def process_dataset(input_path, output_path, split):
    label_counts = Counter()
    sentence_count = 0
    token_count = 0
    errors = []

    is_test = split == "test"

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(input_path, "r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)

        required_columns = {"idx", "words", "lid"}

        if not required_columns.issubset(reader.fieldnames or []):
            raise ValueError(
                f"Missing required columns: {required_columns}"
            )

        processed_data = []

        for row in reader:
            try:
                words = parse_array(row["words"])

                if is_test:
                    # Test labels are intentionally blank.
                    processed_data.append({
                        "idx": row["idx"],
                        "words": words
                    })

                else:
                    labels = parse_array(row["lid"])

                    if len(words) != len(labels):
                        raise ValueError(
                            f"Word/label mismatch: {len(words)} words, "
                            f"{len(labels)} labels"
                        )

                    processed_data.append({
                        "idx": row["idx"],
                        "words": words,
                        "lid": labels
                    })

                    label_counts.update(labels)

                sentence_count += 1
                token_count += len(words)

            except ValueError as error:
                errors.append((row["idx"], str(error)))

    print("\n========== PROCESSING REPORT ==========")
    print("Split:", split)
    print("Input:", input_path)
    print("Sentences:", sentence_count)
    print("Total tokens:", token_count)

    if not is_test:
        print("Label distribution:", dict(label_counts))
    else:
        print("Labels: Not included (unlabeled test set)")

    print("Errors:", len(errors))

    if errors:
        print("\nFirst errors:")
        for error in errors[:10]:
            print(error)

        print("\nDataset was NOT saved.")
        return

    with open(output_path, "w", encoding="utf-8") as file:
        for item in processed_data:
            file.write(
                json.dumps(item, ensure_ascii=False) + "\n"
            )

    print("\nSuccessfully saved:", output_path)



def main():
    parser = argparse.ArgumentParser(
        description="Preprocess LinCE language identification datasets."
    )

    parser.add_argument(
        "--split",
        choices=["train", "validation", "test"],
        required=True,
        help="Dataset split to process"
    )

    args = parser.parse_args()

    input_path = Path(
        f"data/raw/lid_spaeng_{args.split}.csv"
    )

    output_path = Path(
        f"data/processed/{args.split}.jsonl"
    )

    if not input_path.exists():
        raise FileNotFoundError(input_path)

    process_dataset(input_path, output_path, args.split)


if __name__ == "__main__":
    main()
