"""Base model and LoRA preparation helpers.

Hugging Face imports happen inside functions so importing this module stays
cheap and unit tests can substitute fakes.
"""


def load_tokenizer(model_name):
    """Load a tokenizer from Hugging Face."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # GPT-2 style tokenizers ship without a padding token; reuse end-of-text.
    if hasattr(tokenizer, "pad_token") and tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_base_model(model_name):
    """Load the base causal language model."""
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(model_name)


def create_lora_config():
    """Create the PEFT LoRA configuration."""
    from peft import LoraConfig, TaskType

    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        # GPT-2 fuses query/key/value into one Conv1D layer named c_attn.
        target_modules=["c_attn"],
        fan_in_fan_out=True,
        bias="none",
    )


def prepare_model_for_training(model, lora_config=None):
    """Prepare a base model for parameter-efficient training.

    Real PyTorch models are wrapped with LoRA adapters so only the adapter
    weights are trainable. The returned model is marked ``is_prepared``.
    """
    from torch import nn

    if isinstance(model, nn.Module):
        from peft import get_peft_model

        model = get_peft_model(model, lora_config or create_lora_config())
    model.is_prepared = True
    return model
