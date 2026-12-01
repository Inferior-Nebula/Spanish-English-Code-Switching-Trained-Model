
import json
import torch

from pathlib import Path
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification
)

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.jsonl"
VAL_PATH = PROJECT_ROOT / "data" / "processed" / "validation.jsonl"

MODEL_NAME = "xlm-roberta-base"

MODEL_OUTPUT = PROJECT_ROOT / "models" / "xlm_roberta_oversampled"

MAX_LENGTH = 128
BATCH_SIZE = 16
EPOCHS = 3
LEARNING_RATE = 2e-5


# ==========================================
# LABEL CONFIGURATION
# ==========================================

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


# ==========================================
# DEVICE CONFIGURATION
# ==========================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


class CodeSwitchDataset(Dataset):

    def __init__(self, file_path, tokenizer):

        self.tokenizer = tokenizer
        self.sentences = []

        print(f"Loading dataset: {file_path.name}")

        with open(file_path, "r", encoding="utf-8") as file:

            for line in file:

                record = json.loads(line)

                self.sentences.append({
                    "words": record["words"],
                    "labels": record["lid"]
                })

        print("Loaded sentences:", len(self.sentences))

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, index):

        sentence = self.sentences[index]

        words = sentence["words"]
        labels = sentence["labels"]

        encoding = self.tokenizer(
            words,
            is_split_into_words=True,
            truncation=True,
            max_length=MAX_LENGTH
        )

        word_ids = encoding.word_ids()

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

        encoding["labels"] = aligned_labels

        return {
            key: torch.tensor(value, dtype=torch.long)
            for key, value in encoding.items()
        }

def create_oversampled_sampler(dataset):

    rare_labels = {
        "ambiguous",
        "fw",
        "mixed",
        "unk"
    }

    sentence_weights = []

    rare_sentence_count = 0

    for sentence in dataset.sentences:

        # Check whether this sentence contains a rare label.
        contains_rare_label = any(
            label in rare_labels
            for label in sentence["labels"]
        )

        if contains_rare_label:
            sentence_weights.append(3.0)
            rare_sentence_count += 1
        else:
            sentence_weights.append(1.0)

    print("\n========== OVERSAMPLING CONFIGURATION ==========")

    print("Total training sentences:", len(dataset))
    print("Sentences containing rare labels:", rare_sentence_count)
    print("Normal sentence weight: 1.0")
    print("Rare-label sentence weight: 3.0")

    sampler = WeightedRandomSampler(
        weights=torch.DoubleTensor(sentence_weights),
        num_samples=len(dataset),
        replacement=True,
        generator=torch.Generator().manual_seed(42)
    )

    return sampler

def calculate_class_weights(dataset):

    counts = torch.zeros(len(LABELS), dtype=torch.float)

    # Count how frequently each label appears in training data.
    for sentence in dataset.sentences:
        for label in sentence["labels"]:
            counts[label2id[label]] += 1

    # Square-root inverse frequency weighting.
    weights = torch.sqrt(
        counts.sum() / (len(LABELS) * counts.clamp(min=1))
    )

    # Normalize weights and prevent extreme values.
    weights = weights / weights.mean()
    weights = torch.clamp(weights, min=0.5, max=3.0)

    print("\n========== CLASS WEIGHTS ==========")

    for label, count, weight in zip(
        LABELS,
        counts.tolist(),
        weights.tolist()
    ):
        print(
            f"{label:12} | "
            f"Count: {int(count):8} | "
            f"Weight: {weight:.3f}"
        )

    return weights.to(DEVICE)

def collate_batch(batch):

    input_ids = [item["input_ids"] for item in batch]
    attention_masks = [item["attention_mask"] for item in batch]
    labels = [item["labels"] for item in batch]

    # Find the longest sentence in this batch.
    max_length = max(len(ids) for ids in input_ids)

    padded_input_ids = []
    padded_attention_masks = []
    padded_labels = []

    for ids, mask, label in zip(
        input_ids,
        attention_masks,
        labels
    ):

        padding_length = max_length - len(ids)

        padded_input_ids.append(
            torch.cat([
                ids,
                torch.full(
                    (padding_length,),
                    tokenizer.pad_token_id,
                    dtype=torch.long
                )
            ])
        )

        padded_attention_masks.append(
            torch.cat([
                mask,
                torch.zeros(padding_length, dtype=torch.long)
            ])
        )

        padded_labels.append(
            torch.cat([
                label,
                torch.full(
                    (padding_length,),
                    -100,
                    dtype=torch.long
                )
            ])
        )

    return {
        "input_ids": torch.stack(padded_input_ids),
        "attention_mask": torch.stack(padded_attention_masks),
        "labels": torch.stack(padded_labels)
    }

    

def train_one_epoch(model, dataloader, optimizer, epoch):

    model.train()

    total_loss = 0

    print(f"\nStarting training epoch {epoch}...")

    for batch_number, batch in enumerate(dataloader):

        batch = {
            key: value.to(DEVICE)
            for key, value in batch.items()
        }

        optimizer.zero_grad()

        # Model calculates its normal cross-entropy loss.
        outputs = model(**batch)

        loss = outputs.loss

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

        if (batch_number + 1) % 100 == 0:

            print(
                f"Batch {batch_number + 1}/{len(dataloader)} "
                f"| Loss: {loss.item():.4f}"
            )

    average_loss = total_loss / len(dataloader)

    print(f"Epoch {epoch} average loss: {average_loss:.4f}")

    return average_loss


def evaluate_model(model, dataloader):

    model.eval()

    all_predictions = []
    all_labels = []

    print("\nEvaluating model...")

    with torch.no_grad():

        for batch in dataloader:

            batch = {
                key: value.to(DEVICE)
                for key, value in batch.items()
            }

            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"]
            )

            predictions = torch.argmax(
                outputs.logits,
                dim=-1
            )

            labels = batch["labels"]

            # Ignore special tokens, continuation subwords,
            # and padding positions.
            valid_positions = labels != -100

            all_predictions.extend(
                predictions[valid_positions].cpu().tolist()
            )

            all_labels.extend(
                labels[valid_positions].cpu().tolist()
            )

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        all_labels,
        all_predictions,
        average="weighted",
        zero_division=0
    )

    print("\n========== VALIDATION RESULTS ==========")

    print(f"Accuracy:    {accuracy:.4f}")
    print(f"Macro F1:    {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")

    print("\nClassification Report:")

    print(
        classification_report(
            all_labels,
            all_predictions,
            labels=list(range(len(LABELS))),
            target_names=LABELS,
            zero_division=0
        )
    )

    return macro_f1



def main():

    global tokenizer

    # ==========================================
    # LOAD TOKENIZER
    # ==========================================

    print("\nLoading XLM-RoBERTa tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # ==========================================
    # LOAD DATASETS
    # ==========================================

    print("\nPreparing datasets...")

    train_dataset = CodeSwitchDataset(
        TRAIN_PATH,
        tokenizer
    )

    val_dataset = CodeSwitchDataset(
        VAL_PATH,
        tokenizer
    )

    # ==========================================
    # CREATE DATALOADERS
    # ==========================================

    print("\nCreating dataloaders...")

    train_sampler = create_oversampled_sampler(train_dataset)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=train_sampler,
        collate_fn=collate_batch
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_batch
    )

    print("Training batches:", len(train_loader))
    print("Validation batches:", len(val_loader))

    # ==========================================
    # LOAD PRETRAINED MODEL
    # ==========================================

    print("\nLoading XLM-RoBERTa model...")

    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABELS),
        id2label=id2label,
        label2id=label2id
    )

    model.to(DEVICE)

    # ==========================================
    # CREATE OPTIMIZER
    # ==========================================

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    # ==========================================
    # TRAINING
    # ==========================================

    best_macro_f1 = -1.0

    for epoch in range(1, EPOCHS + 1):

        train_one_epoch(
            model,
            train_loader,
            optimizer,
            epoch
        )

        macro_f1 = evaluate_model(
            model,
            val_loader
        )

        # Save the model whenever validation
        # macro F1 improves.

        if macro_f1 > best_macro_f1:

            best_macro_f1 = macro_f1

            print("\nNew best model! Saving...")

            MODEL_OUTPUT.mkdir(
                parents=True,
                exist_ok=True
            )

            model.save_pretrained(MODEL_OUTPUT)
            tokenizer.save_pretrained(MODEL_OUTPUT)

    print("\n========== TRAINING COMPLETE ==========")

    print(f"Best validation Macro F1: {best_macro_f1:.4f}")

    print("Model saved to:", MODEL_OUTPUT)


if __name__ == "__main__":
    main()

    
