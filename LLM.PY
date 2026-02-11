from datasets import load_dataset
from transformers import AutoTokenizer
import re
dataset = load_dataset("imdb", split="train[:1000]")
print(dataset)
def clean_text(text):
    text = text.lower()                        # Lowercase
    text = re.sub(r"<.*?>", "", text)          # Remove HTML tags
    text = re.sub(r"[^a-zA-Z\s]", "", text)    # Remove punctuation & special chars
    text = re.sub(r"\s+", " ", text)           # Remove extra spaces
    return text.strip()
def preprocess(example):
    example["text"] = clean_text(example["text"])
    return example

cleaned_dataset = dataset.map(preprocess)
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
def tokenize_function(example):
    return tokenizer(
        example["text"],
        padding="max_length",
        truncation=True,
        max_length=128
    )

tokenized_dataset = cleaned_dataset.map(tokenize_function, batched=True)
for i in range(3):
    print(tokenized_dataset[i])
tokenized_dataset.save_to_disk("processed_imdb_dataset")




