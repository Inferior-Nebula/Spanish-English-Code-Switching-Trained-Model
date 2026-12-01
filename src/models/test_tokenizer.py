
from transformers import AutoTokenizer

print("Loading XLM-RoBERTa tokenizer...")

tokenizer = AutoTokenizer.from_pretrained("xlm-roberta-base")

print("Vocabulary size:", tokenizer.vocab_size)

sentence = ["I", "love", "comida", "mexicana"]

tokens = tokenizer(
    sentence,
    is_split_into_words=True
)

print("\nOriginal words:")
print(sentence)

print("\nTokenized output:")
print(tokenizer.convert_ids_to_tokens(tokens["input_ids"]))

print("\nWord ID mapping:")
print(tokens.word_ids())
