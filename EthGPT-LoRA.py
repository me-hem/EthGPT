import torch
import json
from transformers import (
    T5ForConditionalGeneration, 
    T5Tokenizer, 
    Seq2SeqTrainer, 
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq
)
from peft import get_peft_model, LoraConfig, TaskType
import datasets
from torch.nn.utils.rnn import pad_sequence

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

base_model = "google/flan-t5-small"
tokenizer = T5Tokenizer.from_pretrained(base_model)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = T5ForConditionalGeneration.from_pretrained(base_model)
model = model.to(device)

lora_config = LoraConfig(
    task_type=TaskType.SEQ_2_SEQ_LM,
    r=16,
    lora_alpha=32,
    lora_dropout=0.1,
    target_modules=["q", "v"]
)
model = get_peft_model(model, lora_config)
print(base_model, " loaded with LoRA")

with open("../data/EthDataFinal.json", 'r') as file:
    dataset = json.load(file)

print(f"Loaded {len(dataset)} examples")

def preprocess_function(example):
    input_text = f"Question: {example['instruction']}"
    if example.get('input'):
        input_text += f" Context: {example['input']}"
    
    target_text = example['output']
    
    inputs = tokenizer(
        input_text,
        max_length=256,
        truncation=True,
        padding=False,
        return_tensors=None
    )
    
    targets = tokenizer(
        target_text,
        max_length=256,
        truncation=True,
        padding=False,
        return_tensors=None
    )
    
    return {
        "input_ids": inputs["input_ids"],
        "attention_mask": inputs["attention_mask"],
        "labels": targets["input_ids"]
    }

print("Processing dataset...")
processed_dataset = []
for example in dataset:
    try:
        processed = preprocess_function(example)
        processed_dataset.append(processed)
    except Exception as e:
        print(f"Error processing example: {e}")
        continue

print(f"Successfully processed {len(processed_dataset)} examples")

train_size = int(0.8 * len(processed_dataset))
train_data = processed_dataset[:train_size]
val_data = processed_dataset[train_size:]

print(f"Train: {len(train_data)}, Val: {len(val_data)}")

train_dataset = datasets.Dataset.from_list(train_data)
val_dataset = datasets.Dataset.from_list(val_data)

data_collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer,
    model=model,
    padding=True,
    return_tensors="pt"
)


training_args = Seq2SeqTrainingArguments(
    output_dir="./eth-model",
    overwrite_output_dir=True,
    num_train_epochs=5,
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    gradient_accumulation_steps=4,
    learning_rate=5e-4,
    weight_decay=0.01,
    logging_steps=10,
    eval_steps=50,
    save_steps=100,
    eval_strategy="steps",
    save_strategy="steps",
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    fp16=False,
    dataloader_pin_memory=False,
    remove_unused_columns=False,
    predict_with_generate=True,
    generation_max_length=128,
    warmup_ratio=0.1,
    report_to=None
)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    data_collator=data_collator,
    tokenizer=tokenizer
)

print("Starting training...")
print(f"Total training steps: {len(train_dataset) * training_args.num_train_epochs // (training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps)}")

try:
    trainer.train()
    
    print("Training completed successfully!")

    model.save_pretrained("./eth-model-final")
    tokenizer.save_pretrained("./eth-model-final")
    
    print("Model saved!")


except Exception as e:
    print(f"Training failed: {e}")
    import traceback
    traceback.print_exc()
    
    try:
        model.save_pretrained("./eth-model-interrupted")
        tokenizer.save_pretrained("./eth-model-interrupted")
        print("Saved interrupted training state")
    except:
        print("Could not save interrupted state")