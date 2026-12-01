import csv

file_path = "data/raw/lid_spaeng_train.csv"

with open(file_path, "r", encoding="utf-8", newline="") as file:
    reader = csv.DictReader(file)

    print("Columns:", reader.fieldnames)

    for i, row in enumerate(reader):
        if i >= 5:
            break

        print(f"\n--- ROW {i + 1} ---")

        print("INDEX:", repr(row.get("idx")))
        print("WORDS:", repr(row.get("words")))
        print("LID:", repr(row.get("lid")))