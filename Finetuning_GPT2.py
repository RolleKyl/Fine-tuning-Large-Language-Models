import torch
import warnings
warnings.filterwarnings("ignore")

# =============================================================================
# CONFIGURATION
# =============================================================================
MODEL_NAME = "gpt2"
DATASET_NAME = "Pageshift-Entertainment/LongPage"
OUTPUT_DIR = "./finetuned_model"


# Data settings
MAX_SAMPLES = None 
MAX_SEQ_LENGTH = 1024

# Device
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# =============================================================================

# Load dataset
def load_data():
    from datasets import load_dataset
    
    dataset = load_dataset(DATASET_NAME, split="train")
    
    if MAX_SAMPLES is not None:
        dataset = dataset.select(range(min(MAX_SAMPLES, len(dataset))))
    
    def format_sample(sample):
        content = sample.get('content', sample.get('text', str(sample)))
        return {"text": content[:MAX_SEQ_LENGTH * 4]}
    
    return dataset.map(format_sample, remove_columns=dataset.column_names)

# Load model
def load_model():
    from transformers import GPT2Tokenizer, GPT2LMHeadModel
    from peft import LoraConfig, get_peft_model
    
    # Load tokenizer
    tokenizer = GPT2Tokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token
    
    model = GPT2LMHeadModel.from_pretrained(MODEL_NAME)
    model = model.to(DEVICE)
    
    # Setup LoRA config
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.1,
        target_modules=["c_attn", "c_proj", "c_fc"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    return model, tokenizer

# Load original GPT-2 for comparison
def load_base_model():
    from transformers import GPT2Tokenizer, GPT2LMHeadModel
    
    tokenizer = GPT2Tokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token
    model = GPT2LMHeadModel.from_pretrained(MODEL_NAME).to(DEVICE)
    
    return model, tokenizer


def train(model, tokenizer, dataset):
    from transformers import TrainingArguments, Trainer, DataCollatorForLanguageModeling
    
    # Set tokenizing function
    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=MAX_SEQ_LENGTH,
            padding="max_length"
        )
    # Apply tokenization to the dataset
    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=dataset.column_names
    )
    
    # Setup training args from huggingface transformers
    training_args = TrainingArguments(
        output_dir='./results',
        num_train_epochs=5,
        per_device_train_batch_size=16,
        gradient_accumulation_steps= 4,
        learning_rate=5e-5,
        lr_scheduler_type="cosine",
        warmup_ratio= 0.03,
        weight_decay= 0.01,
        logging_steps= 50,
        save_strategy="steps",
        save_total_limit=3,
        fp16= True,
    )
    
    # Setup default datacollator
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    
    # Setup trainer 
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=data_collator,
    )
    # Trainer
    trainer.train()
    return trainer


def generate(model, tokenizer, prompt):
    model.eval()
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=200,
            do_sample=True,
            temperature=0.7,
            pad_token_id=tokenizer.eos_token_id
        )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)


if __name__ == "__main__":
    print(f"Using device: {DEVICE}")
    
    # Load base model for comparison BEFORE training
    print("\n0. Loading base GPT-2 for comparison...")
    base_model, base_tokenizer = load_base_model()
    
    print("\n1. Loading dataset...")
    dataset = load_data()
    print(f"   Loaded {len(dataset)} samples")
    
    print("\n2. Loading model with LoRA...")
    model, tokenizer = load_model()
    
    print(f"\n3. Training...")
    train(model, tokenizer, dataset)
    
    print("\n4. Saving model...")
    model.save_pretrained(f"{OUTPUT_DIR}/adapter")
    tokenizer.save_pretrained(f"{OUTPUT_DIR}/tokenizer")
    
    test_prompt = "Once upon a time"
    with open(f"{OUTPUT_DIR}/test_output.txt", "w", encoding="utf-8") as f:
        f.write(f"Prompt: {test_prompt}\n\n")
        f.write("Base GPT-2 Output:\n")
        f.write(generate(base_model, base_tokenizer, test_prompt) + "\n\n")
        f.write("Fine-tuned Model Output:\n")
        f.write(generate(model, tokenizer, test_prompt) + "\n")
    

    print("\nDone!")
