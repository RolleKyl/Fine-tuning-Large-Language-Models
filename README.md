# Fine-tuning Large Language Models

This repository contains materials and exercises for working with large language models, including fine-tuning and inference workflows.

## Files

### 1. `Finetuningmodel.py`
A complete implementation for fine-tuning GPT-2 using LoRA on custom datasets.

**Key Features:**
- Fine-tunes GPT-2 using the HuggingFace Transformers library
- Uses LoRA for parameter-efficient training
- Trains on the "Pageshift-Entertainment/LongPage" dataset
- Compares base model vs. fine-tuned model outputs
- Saves the fine-tuned adapter and tokenizer

### 2. `ollama_workflow.py`
A simple workflow for interacting with a local Ollama server
