import json
from collections import Counter
from pathlib import Path


def load_dataset(path):
    sentences = []

    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            sentences.append(json.loads(line))

    return sentences


def analyze_dataset(sentences):
    label_counts = Counter()

    total_tokens = 0
    total_switches = 0
    sentences_with_switching = 0
    english_only = 0
    spanish_only = 0
    other_only = 0
    mixed_examples = []

    sentence_lengths = []

    for sentence in sentences:
        words = sentence["words"]
        labels = sentence["lid"]

        total_tokens += len(words)
        sentence_lengths.append(len(words))

        label_counts.update(labels)

        # Keep only English and Spanish labels
        language_sequence = [
            label for label in labels
            if label in ("lang1", "lang2")
        ]

        unique_languages = set(language_sequence)

        # Classify sentences by language composition
        if unique_languages == {"lang1", "lang2"}:
            sentences_with_switching += 1

            switches = sum(
                language_sequence[i] != language_sequence[i - 1]
                for i in range(1, len(language_sequence))
            )

            total_switches += switches

            if len(mixed_examples) < 5:
                mixed_examples.append({
                    "words": words,
                    "labels": labels,
                    "switches": switches
                })

        elif unique_languages == {"lang1"}:
            english_only += 1

        elif unique_languages == {"lang2"}:
            spanish_only += 1

        else:
            other_only += 1

    print("\n========== DATASET ANALYSIS ==========")

    print("\nGENERAL STATISTICS")
    print("Total sentences:", len(sentences))
    print("Total tokens:", total_tokens)
    print(
        "Average sentence length:",
        round(total_tokens / len(sentences), 2)
    )

    print("\nLABEL DISTRIBUTION")

    for label, count in label_counts.most_common():
        percentage = count / total_tokens * 100

        print(
            f"{label:12} {count:8} tokens "
            f"({percentage:.2f}%)"
        )

    print("\nLANGUAGE COMPOSITION")

    print("English only:", english_only)
    print("Spanish only:", spanish_only)
    print("Both languages:", sentences_with_switching)
    print("Neither/below threshold:", other_only)

    print(
        "Code-switching percentage:",
        round(
            sentences_with_switching / len(sentences) * 100,
            2
        ),
        "%"
    )

    print("\nCODE-SWITCHING STATISTICS")
    print("Total language switches:", total_switches)

    if sentences_with_switching:
        print(
            "Average switches per mixed sentence:",
            round(
                total_switches / sentences_with_switching,
                2
            )
        )

    print("\nEXAMPLE CODE-SWITCHED SENTENCES")

    for example in mixed_examples:
        print("\nSentence:", " ".join(example["words"]))
        print("Labels:  ", example["labels"])
        print("Switches:", example["switches"])


def main():
    path = Path("data/processed/train.jsonl")

    sentences = load_dataset(path)
    analyze_dataset(sentences)


if __name__ == "__main__":
    main()
