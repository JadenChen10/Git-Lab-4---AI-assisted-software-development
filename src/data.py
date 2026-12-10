"""Dataset loading, preparation, and tokenization helpers."""

import json
from pathlib import Path

from . import config

LABELS = (
    "performance",
    "authentication",
    "database",
    "networking",
    "deployment",
    "configuration",
)


def format_prompt(text):
    """Build the prompt the model sees before it predicts a label."""
    return f"Issue: {text}\nLabel:"


def format_training_text(example):
    """Build the full training sequence: prompt followed by the label."""
    return f"{format_prompt(example['text'])} {example['label']}"


def load_dataset(path):
    """Load a JSON list of labeled issue examples."""
    with Path(path).open(encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{path} must contain a non-empty JSON list")
    return [prepare_example(example) for example in raw]


def prepare_example(example):
    """Validate and normalize one issue example."""
    if not isinstance(example, dict):
        raise ValueError("each example must be an object with text and label")
    prepared = {}
    for field in ("text", "label"):
        value = example.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"example field {field!r} must be a non-empty string")
        prepared[field] = value.strip()
    prepared["label"] = prepared["label"].lower()
    return prepared


def tokenize_dataset(dataset, tokenizer, max_length=config.MAX_LENGTH):
    """Tokenize prepared examples with a Hugging Face tokenizer.

    Each example becomes a dict with ``input_ids``, ``attention_mask`` and
    ``labels``. Padding positions in ``labels`` are set to -100 so the loss
    ignores them.
    """
    tokenized = []
    for example in dataset:
        example = prepare_example(example)
        encoded = tokenizer(
            format_training_text(example),
            truncation=True,
            max_length=max_length,
            padding="max_length",
        )
        input_ids = list(encoded["input_ids"])
        attention_mask = list(encoded.get("attention_mask", [1] * len(input_ids)))
        labels = [
            token if mask else -100 for token, mask in zip(input_ids, attention_mask)
        ]
        tokenized.append(
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
            }
        )
    return tokenized
