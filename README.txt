# Spanish-English Code-Switching Detection & Language Identification

A Natural Language Processing (NLP) project that uses a fine-tuned XLM-RoBERTa transformer to identify languages at the token level in Spanish-English code-switched text.

The project explores multilingual language identification, transformer fine-tuning, and class imbalance through a model trained on the LinCE Spanish-English dataset. A Streamlit application provides an interactive interface where users can enter sentences and view token-level language predictions.

## Overview

Code-switching occurs when speakers alternate between two or more languages within a conversation or sentence. For example:

> I went to the tienda yesterday because necesitaba comida.

This project identifies the language associated with individual tokens rather than assigning one language to an entire sentence.

The model was trained to classify each token into one of eight categories, including English, Spanish, named entities, ambiguous words, and other language-related categories.

## Features

- Token-level English and Spanish identification
- Spanish-English code-switching detection
- Eight-category token classification
- Fine-tuned multilingual XLM-RoBERTa transformer
- Class imbalance experiments using class weighting and sentence-level oversampling
- GPU-accelerated model training using CUDA
- Interactive Streamlit application
- Batch inference on an unlabeled test dataset
- Validation evaluation with classification reports and confusion matrices

## Technologies

| Technology | Purpose |
|---|---|
| Python | Primary programming language |
| PyTorch | Model training and inference |
| Hugging Face Transformers | XLM-RoBERTa architecture and tokenizer |
| Scikit-learn | Evaluation metrics and classification reports |
| Pandas | Dataset processing and prediction exports |
| Streamlit | Interactive application |
| CUDA | GPU acceleration |

## Dataset

**Source:** LinCE (Linguistic Code-Switching Evaluation) Spanish-English dataset.

The dataset contains Spanish-English code-switched sentences with token-level language identification labels.

### Dataset distribution

| Split | Sentences | Tokens |
|---|---:|---:|
| Training | 21,030 | 253,221 |
| Validation | 3,332 | 40,391 |
| Test | 8,289 | 97,341 |
| **Total** | **32,651** | **371,053** |

The training and validation splits contain token-level labels. The test split is unlabeled and is used to generate predictions rather than calculate accuracy or F1 scores.

### Classification categories

The model predicts one of eight labels:

| Label | Description |
|---|---|
| `ambiguous` | Words that may be associated with either language |
| `fw` | Foreign words |
| `lang1` | English |
| `lang2` | Spanish |
| `mixed` | Mixed-language tokens |
| `ne` | Named entities |
| `other` | Other or non-target language content |
| `unk` | Unknown or unclassified tokens |

## Model Architecture

The project uses **XLM-RoBERTa Base**, a multilingual transformer pretrained on text from multiple languages.

Rather than training a language model from scratch, I fine-tuned the pretrained model for token classification.

The implementation uses Hugging Face's `AutoModelForTokenClassification` with an eight-class classification head.

### Training configuration

| Parameter | Value |
|---|---|
| Base model | `xlm-roberta-base` |
| Task | Token classification |
| Maximum sequence length | 128 |
| Batch size | 16 |
| Epochs | 3 |
| Learning rate | 0.00002 |
| Optimizer | AdamW |
| Loss function | Cross-entropy |
| Hardware | NVIDIA GeForce RTX 4070 Ti SUPER |
| Training acceleration | CUDA |

### Token alignment

Because transformer tokenizers can divide individual words into multiple subword tokens, the implementation aligns the original dataset labels with the tokenizer's output using `word_ids()`.

Continuation subwords are assigned an ignore index (`-100`) so that they do not contribute independently to the training loss or token-level evaluation.

## Model Experiments

One of the main challenges encountered during development was class imbalance.

English and Spanish tokens made up most of the dataset, while categories such as ambiguous words, foreign words, and mixed tokens had significantly fewer examples.

I experimented with three approaches:

| Experiment | Validation Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| Original XLM-RoBERTa | 98.38% | 0.5058 | 0.9826 |
| Class-weighted XLM-RoBERTa | 98.24% | 0.5103 | 0.9821 |
| Sentence-level oversampling | 98.26% | **0.5884** | 0.9824 |

### Class weighting

The second experiment introduced class weights into the cross-entropy loss function to increase the training penalty associated with less frequent categories.

This produced a modest improvement in macro F1.

### Sentence-level oversampling

The final experiment used PyTorch's `WeightedRandomSampler` to increase the frequency of training sentences containing rare labels.

Sentences containing at least one of the following labels received a sampling weight of 3.0:

- `ambiguous`
- `fw`
- `mixed`
- `unk`

All other sentences received a weight of 1.0.

The sampler used replacement, allowing rare-label-containing sentences to appear more frequently during training.

This approach improved validation macro F1 from 0.5058 to 0.5884 while maintaining approximately 98% validation accuracy.

The oversampled checkpoint was selected as the final model.

## Final Model Evaluation

The final model was evaluated using the labeled validation dataset.

| Metric | Result |
|---|---:|
| Accuracy | 98.26% |
| Macro F1 | 0.5884 |
| Weighted F1 | 0.9824 |
| Incorrect predictions | 703 |
| Validation tokens | 40,391 |

### Classification report

| Label | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| ambiguous | 0.1111 | 0.0256 | 0.0417 | 39 |
| fw | 1.0000 | 0.5000 | 0.6667 | 2 |
| lang1 | 0.9839 | 0.9880 | 0.9860 | 16,712 |
| lang2 | 0.9873 | 0.9850 | 0.9861 | 14,955 |
| mixed | 0.0000 | 0.0000 | 0.0000 | 6 |
| ne | 0.7997 | 0.7497 | 0.7739 | 815 |
| other | 0.9969 | 0.9986 | 0.9978 | 7,830 |
| unk | 0.1857 | 0.4062 | 0.2549 | 32 |

### Evaluation observations

The model performs particularly well at identifying English, Spanish, and other-language tokens.

However, the results also demonstrate the difficulty of classifying underrepresented categories. The validation dataset contains only six mixed tokens and two foreign-word tokens, making those class-level measurements particularly sensitive to individual predictions.

The macro F1 score provides a more balanced view of performance across categories than accuracy alone, since it gives each class equal weight regardless of its frequency.

## Test Dataset Inference

After selecting the oversampled checkpoint, I ran inference on the unlabeled test dataset.

**Inference results:**

| Metric | Result |
|---|---:|
| Sentences processed | 8,289 |
| Tokens predicted | 97,341 |
| Words truncated | 0 |

### Prediction distribution

| Predicted category | Tokens |
|---|---:|
| ambiguous | 26 |
| fw | 0 |
| lang1 (English) | 32,064 |
| lang2 (Spanish) | 42,817 |
| mixed | 3 |
| ne | 1,950 |
| other | 20,341 |
| unk | 140 |

Predictions were exported to `results/test_predictions.csv`.

**Note:** The test dataset does not contain ground-truth labels. These results represent model predictions, not measured test accuracy or F1 performance.

## Streamlit Application

The project includes an interactive application that allows users to enter a sentence and analyze its language composition.

The application loads the final oversampled XLM-RoBERTa checkpoint and displays token-level predictions.

### Example input

```text
I went to the tienda yesterday because necesitaba comida.
```

The application displays:

- Identified languages
- Number of languages detected
- Number of language switches
- Total tokens analyzed
- Individual token predictions
- Model confidence for each prediction

### Running the application

From the project root directory:

```bash
python -m streamlit run src/app/app.py
```

Streamlit will provide a local URL, typically:

```text
http://localhost:8501
```

## Project Structure

```text
CSE486 AI Project/
│
├── data/
│   ├── raw/
│   └── processed/
│       ├── train.jsonl
│       ├── validation.jsonl
│       └── test.jsonl
│
├── models/
│   ├── xlm_roberta/
│   ├── xlm_roberta_weighted/
│   └── xlm_roberta_oversampled/
│
├── results/
│   ├── classification_report.txt
│   ├── confusion_matrix.csv
│   ├── incorrect_predictions.csv
│   ├── test_predictions.csv
│   └── token_predictions.csv
│
├── src/
│   ├── app/
│   │   └── app.py
│   │
│   ├── evaluation/
│   │   ├── evaluate_model.py
│   │   └── predict_test.py
│   │
│   └── models/
│       └── xlm_roberta_model.py
│
└── README.md
```

*The structure above highlights the main project components; additional preprocessing scripts and supporting files may also be present.*

## Setup

### 1. Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
cd "CSE486 AI Project"
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install torch transformers scikit-learn pandas streamlit
```

For GPU training, install a CUDA-compatible PyTorch build appropriate for your system using the official [PyTorch installation instructions](https://pytorch.org/get-started/locally/).

### 4. Prepare the dataset

Obtain the Spanish-English dataset from the LinCE project and place the raw files in the appropriate data directory.

Run the project's preprocessing scripts to generate the processed JSONL datasets.

### 5. Train the model

```bash
python src/models/xlm_roberta_model.py
```

### 6. Evaluate the model

```bash
python src/evaluation/evaluate_model.py
```

### 7. Generate test predictions

```bash
python src/evaluation/predict_test.py
```

### 8. Launch the application

```bash
python -m streamlit run src/app/app.py
```

## Limitations and Future Improvements

Although the model achieves strong overall validation performance, several areas could be improved:

- **Class imbalance:** Rare categories remain difficult to identify due to limited training examples.
- **Ambiguous vocabulary:** Words shared between English and Spanish can require additional linguistic context to classify correctly.
- **Named entities:** Proper nouns and other named entities can resemble ordinary words in either language.
- **Tokenization:** More advanced text preprocessing could improve punctuation and token-boundary handling.
- **Code-switching analysis:** Switch-counting logic could be refined to handle intervening non-English and non-Spanish tokens more consistently.
- **Dataset expansion:** Additional labeled code-switching data could improve performance on underrepresented categories.

Future experiments could explore additional sampling strategies, data augmentation, alternative multilingual transformer architectures, and more detailed linguistic context.

## Conclusion

This project combines computer science and computational linguistics to explore multilingual natural language processing.

Through preprocessing, transformer fine-tuning, evaluation, and experimentation with class imbalance, I developed a token-level language identification model capable of analyzing Spanish-English code-switching.

The final model achieved **98.26% validation accuracy and a 0.5884 validation macro F1 score**, with a measurable improvement in macro F1 following sentence-level oversampling.

The project also includes a working Streamlit application and batch inference pipeline, providing an interactive way to explore how multilingual language identification works at the token level.
