
import streamlit as st
import torch

from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification
)

# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models" / "xlm_roberta_oversampled"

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

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

st.set_page_config(
    page_title="CodeSwitch AI",
    page_icon="🌎",
    layout="wide"
)

# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_PATH)
    )

    model = AutoModelForTokenClassification.from_pretrained(
        str(MODEL_PATH)
    )

    model.to(DEVICE)
    model.eval()

    return tokenizer, model


tokenizer, model = load_model()

# ==========================================
# PREDICTION
# ==========================================

def predict_sentence(sentence):

    words = sentence.strip().split()

    encoding = tokenizer(
        words,
        is_split_into_words=True,
        truncation=True,
        max_length=128,
        return_tensors="pt"
    )

    word_ids = encoding.word_ids()

    inputs = {
        key: value.to(DEVICE)
        for key, value in encoding.items()
    }

    with torch.no_grad():

        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=-1
        )

    predictions = torch.argmax(
        probabilities,
        dim=-1
    )[0].cpu().tolist()

    probabilities = probabilities[0].cpu()

    results = []
    previous_word_id = None

    for token_index, word_id in enumerate(word_ids):

        if word_id is None:
            continue

        if word_id == previous_word_id:
            continue

        previous_word_id = word_id

        predicted_id = predictions[token_index]

        results.append({
            "word": words[word_id],
            "label": LABELS[predicted_id],
            "confidence": float(
                probabilities[token_index][predicted_id]
            )
        })

    return results


# ==========================================
# CODE-SWITCH ANALYSIS
# ==========================================

def analyze_switches(results):

    language_sequence = []

    for result in results:

        label = result["label"]

        if label == "lang1":
            language = "English"

        elif label == "lang2":
            language = "Spanish"

        else:
            continue

        language_sequence.append(language)

    switches = 0

    for i in range(1, len(language_sequence)):

        if language_sequence[i] != language_sequence[i - 1]:
            switches += 1

    languages = set(language_sequence)

    return languages, switches


# ==========================================
# USER INTERFACE
# ==========================================

st.title("🌎 CodeSwitch AI")

st.subheader(
    "Spanish-English Code-Switching Detection"
)

st.write(
    "Enter a sentence to identify its language composition "
    "using a fine-tuned XLM-RoBERTa model."
)

st.caption(
    f"Model device: {DEVICE}"
)

sentence = st.text_area(
    "Enter your sentence:",
    placeholder=(
        "I went to the tienda yesterday because "
        "necesitaba comida."
    ),
    height=120
)

if st.button("Analyze Sentence", type="primary"):

    if not sentence.strip():

        st.warning("Please enter a sentence.")

    else:

        results = predict_sentence(sentence)

        languages, switches = analyze_switches(results)

        st.divider()

        st.header("Analysis Results")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Detected Languages",
            len(languages)
        )

        col2.metric(
            "Language Switches",
            switches
        )

        col3.metric(
            "Tokens Analyzed",
            len(results)
        )

        st.subheader("Token Identification")

        for result in results:

            label = result["label"]

            if label == "lang1":
                color = "#2563EB"
                language = "English"

            elif label == "lang2":
                color = "#16A34A"
                language = "Spanish"

            elif label == "other":
                color = "#6B7280"
                language = "Other"

            elif label == "ne":
                color = "#D97706"
                language = "Named Entity"

            else:
                color = "#9333EA"
                language = label

            st.markdown(
                f"""
                <span style="
                    display:inline-block;
                    background:{color};
                    color:white;
                    padding:6px 10px;
                    margin:4px;
                    border-radius:7px;
                ">
                    <b>{result['word']}</b>
                    <br>
                    <small>{language}</small>
                    <br>
                    <small>{result['confidence']:.1%}</small>
                </span>
                """,
                unsafe_allow_html=True
            )

        st.divider()

        st.subheader("Language Distribution")

        distribution = {}

        for result in results:

            label = result["label"]

            if label == "lang1":
                name = "English"

            elif label == "lang2":
                name = "Spanish"

            else:
                name = "Other categories"

            distribution[name] = (
                distribution.get(name, 0) + 1
            )

        st.bar_chart(distribution)

        if switches > 0:

            st.success(
                f"Code-switching detected! "
                f"{switches} language transition(s) identified."
            )

        else:

            st.info(
                "No English-Spanish transition was identified."
            )
