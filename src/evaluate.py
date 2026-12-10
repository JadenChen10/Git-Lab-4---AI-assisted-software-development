"""Evaluation helpers for base and fine-tuned models."""

from . import config
from .data import LABELS, format_prompt, load_dataset
from .model import load_base_model, load_tokenizer

MAX_NEW_TOKENS = 4


def load_finetuned_model(model_name, adapter_path):
    """Load a base model with a saved PEFT adapter."""
    from peft import PeftModel

    base_model = load_base_model(model_name)
    model = PeftModel.from_pretrained(base_model, adapter_path)
    model.eval()
    tokenizer = load_tokenizer(adapter_path)
    return model, tokenizer


def parse_label(generated):
    """Map generated text to a known label, or its first word if none match."""
    text = generated.strip().lower()
    for label in LABELS:
        if label in text:
            return label
    return text.split()[0] if text.split() else ""


def predict(model, tokenizer, text):
    """Generate a label prediction for one issue."""
    inputs = tokenizer(format_prompt(text), return_tensors="pt")
    prompt_length = len(inputs["input_ids"][0])
    output_ids = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        pad_token_id=getattr(tokenizer, "eos_token_id", None),
    )
    new_tokens = output_ids[0][prompt_length:]
    return parse_label(tokenizer.decode(new_tokens, skip_special_tokens=True))


def evaluate_model(model, tokenizer, test_data):
    """Calculate total examples, correct predictions, and accuracy.

    A prediction that raises an error is recorded as ``None`` and counted as
    incorrect, so one bad example does not stop the whole evaluation.
    """
    predictions = []
    correct = 0
    for example in test_data:
        try:
            predicted = predict(model, tokenizer, example["text"])
        except Exception as error:  # report and keep evaluating the rest
            print(f"Prediction failed for {example['text']!r}: {error}")
            predicted = None
        is_correct = predicted == example["label"]
        correct += int(is_correct)
        predictions.append(
            {
                "text": example["text"],
                "label": example["label"],
                "prediction": predicted,
                "correct": is_correct,
            }
        )

    total = len(test_data)
    return {
        "total_examples": total,
        "correct_predictions": correct,
        "accuracy": correct / total if total else 0.0,
        "predictions": predictions,
    }


def print_report(name, result):
    """Print a short accuracy summary and per-example predictions."""
    print(f"\n{name}")
    print(
        f"Accuracy: {result['accuracy']:.0%} "
        f"({result['correct_predictions']}/{result['total_examples']})"
    )
    for row in result["predictions"]:
        mark = "OK " if row["correct"] else "BAD"
        print(f"  [{mark}] {row['label']:<15} -> {row['prediction']!r}")


def compare_models():
    """Evaluate the base model and the fine-tuned adapter on the test set."""
    test_data = load_dataset(config.TEST_PATH)

    base_model = load_base_model(config.MODEL_NAME)
    base_model.eval()
    base_tokenizer = load_tokenizer(config.MODEL_NAME)
    base_result = evaluate_model(base_model, base_tokenizer, test_data)

    model, tokenizer = load_finetuned_model(config.MODEL_NAME, config.OUTPUT_DIR)
    tuned_result = evaluate_model(model, tokenizer, test_data)

    print_report("Base Model", base_result)
    print_report("Fine-Tuned Model", tuned_result)
    return {"base": base_result, "fine_tuned": tuned_result}


if __name__ == "__main__":
    compare_models()
