# LoRA Fine-Tuning Pipeline (ModelOps)

> **What this repo is:** a CSYE 7374 (LLMOps) assignment. The instructor provided the scaffold, the tests and the task description below. **I implemented every `# TODO` in `src/` and `tests/`, ran the experiment, and wrote the evaluation analysis.** All 15 tests and Ruff pass in CI.

## What I built

```text
JSON dataset -> validate -> tokenize -> LoRA adapter -> Trainer -> save adapter -> base vs fine-tuned evaluation
```

- **`src/model.py`:** LoRA config for GPT-2 (`r=8`, `alpha=16`, `dropout=0.05`). The target is `c_attn`, GPT-2's fused Q/K/V layer, which is a `Conv1D`, so `fan_in_fan_out=True` is required.
- **`src/train.py`:** Hugging Face `Trainer` setup; saves only the adapter weights and tokenizer, not the full model.
- **`src/evaluate.py`:** greedy decoding of the new tokens only (prompt excluded), mapping free text back to a known label, and accuracy. A failed prediction is recorded as incorrect instead of stopping the run.
- **Tests:** the model and trainer are replaced with fakes, so CI never downloads weights or trains.

## Result, read honestly

Base and fine-tuned models both scored **0/6**. Only 128 of 102,842 parameters (0.12%) were trainable, and loss stayed flat at about 10.82 over 3 steps. The instructor-mandated model (`sshleifer/tiny-gpt2`) has random weights and the dataset has six examples, so this run checks the **pipeline**, not model quality. The analysis below explains why and what I would change: more data per label, a validation split, and a constrained classification head instead of parsing free-form generation.

---
# LLMOps Assignment 2: ModelOps

Assignment 2 builds on PromptOps from Assignment 1 by adapting a lightweight Hugging Face language model with parameter-efficient LoRA fine-tuning.

## Objective

You will build the workflow:

```text
Dataset -> Prepare -> Tokenize -> Fine-Tune -> Save Model -> Evaluate -> Compare
```

The task is software issue classification using a small labeled dataset. The instructor-selected starter model is configured as `sshleifer/tiny-gpt2` in `src/config.py`. Do not replace it unless instructed.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
make install
```

## Test-Driven Workflow

Start by running the tests. The starter repository intentionally contains real failing tests because many functions contain `# TODO: STUDENT IMPLEMENT` placeholders.

```bash
make test
```

Then:

1. Read each failing test.
2. Find the associated TODO in `src/`.
3. Ask GitHub Copilot to explain or implement the missing behavior.
4. Implement and review the code.
5. Run `make test` again.
6. Run linting and the complete check.

Unit tests use small fakes and mocks where possible. They should not download a model or perform a training run.

## Required Commands

```bash
make install
make test
make lint
make check
make train
make evaluate
```

Run `make check` before submitting. All tests and Ruff checks must pass.

## Assignment Tasks

Complete the TODOs in:

- `src/config.py`: return training settings.
- `src/data.py`: load, validate, and tokenize examples.
- `src/model.py`: load the model and tokenizer, configure PEFT/LoRA, and prepare the model.
- `src/train.py`: create a Trainer, run training, and save adapter artifacts.
- `src/evaluate.py`: load the adapter, predict labels, and calculate evaluation results.
- `tests/`: complete or improve the tests marked with TODOs as part of your engineering work.

Use LoRA/PEFT rather than full-model fine-tuning. Keep the dataset and training settings small enough for modest hardware.

## Evaluation Report

After training and evaluation, record your results here:

```text
Base Model
Accuracy: 0% (0/6)

Fine-Tuned Model
Accuracy: 0% (0/6)
```

Training: LoRA (r=8, alpha=16, target `c_attn`), 1 epoch, learning rate 2e-4,
batch size 2, 6 training examples. Only 128 of 102,842 parameters (0.12%) were
trainable. Training loss stayed around 10.82 across the 3 steps.

Answer briefly:

1. Did fine-tuning improve the results?
   No. Both models scored 0/6 and produced the same outputs. Three optimizer
   steps on 128 adapter weights were not enough to change the model's
   greedy predictions.
2. Which examples were difficult?
   All of them. The models never generated a valid label; they repeated
   unrelated words such as "stairs" and "factors" for every class.
3. What effect did the training data have?
   Very little. Six examples with one example per label give the model almost
   no signal, and the near-flat training loss shows it barely learned.
4. What would you change in the dataset?
   Add many more examples per label (dozens at least), vary the wording, keep
   the label set balanced, and add a validation split to track progress.
5. What are the limitations of this experiment?
   `sshleifer/tiny-gpt2` is a test-sized model with random weights, so it
   cannot produce meaningful text. The test set has only 6 examples, so one
   prediction changes accuracy by about 17 points. Training is a single short
   epoch, and labels are read from free-form generation rather than from a
   constrained classifier.

The goal is to understand the ModelOps workflow, not to achieve a particular accuracy target.

## Copilot Policy

GitHub Copilot may help explain Hugging Face, datasets, PEFT/LoRA, Trainer, test failures, and Ruff errors. You remain responsible for reviewing, understanding, and validating the generated code.
