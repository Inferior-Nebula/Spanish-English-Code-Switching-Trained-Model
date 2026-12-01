
import re
import shlex
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "raw"


def regex_parse(value):
    if pd.isna(value):
        return []
    return re.findall(r"""['"]([^'"]*)['"]""", value)


def shlex_parse(value):
    if pd.isna(value):
        return []

    value = value.strip().strip("[]")
    return shlex.split(value)


def main():
    df = pd.read_csv(DATA_DIR / "lid_spaeng_train.csv")

    mismatches_found = 0

    for i, row in df.iterrows():
        words_regex = regex_parse(row["words"])
        labels_regex = regex_parse(row["lid"])

        if len(words_regex) != len(labels_regex):
            words_shlex = shlex_parse(row["words"])
            labels_shlex = shlex_parse(row["lid"])

            print(f"\n--- ROW {i} ---")
            print("Original words:", repr(row["words"]))
            print("Original labels:", repr(row["lid"]))

            print("\nRegex lengths:",
                  len(words_regex), len(labels_regex))
            print("Shlex lengths:",
                  len(words_shlex), len(labels_shlex))

            print("\nShlex words:", words_shlex)
            print("Shlex labels:", labels_shlex)

            mismatches_found += 1

            if mismatches_found >= 10:
                break

    print("\nMismatched examples inspected:", mismatches_found)


if __name__ == "__main__":
    main()
