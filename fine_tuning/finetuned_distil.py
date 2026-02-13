import os, sys
import torch
import numpy as np
import matplotlib.pyplot as plt
import random
from collections import Counter
from datasets import concatenate_datasets
from transformers import GPT2Tokenizer, GPT2LMHeadModel
from peft import get_peft_model, LoraConfig, TaskType
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from tqdm import tqdm  # <-- Added tqdm import

# Load custom library
if '__file__' in globals():
    base_path = os.path.dirname(__file__)
else:
    base_path = os.getcwd()

sys.path.append(os.path.abspath(os.path.join(base_path, '..')))
from lib.datapreparation import load_and_prepare_data

MAX_LENGTH = 512
BATCH_SIZE = 4
EPOCHS = 1
RANDOM_SEED = 42
TARGET_QUEUES = ["Technical Support", "Customer Service", "Billing and Payments", "Sales and Pre-Sales", "General Inquiry"]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

# Set random seeds
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

# Data loading and balancing functions 
def oversample_dataset(ds, seed=RANDOM_SEED):
    classCounts = Counter(ds["queue"])
    maxSize = max(classCounts.values())
    balanced = []
    
    for queue in classCounts:
        sub = ds.filter(lambda ex: ex["queue"] == queue)
        n_repeats = maxSize // len(sub)
        remainder = maxSize % len(sub)
        
        shards = [sub] * n_repeats
        if remainder > 0:
            shards.append(sub.shuffle(seed=seed).select(range(remainder)))
            
        balanced.append(concatenate_datasets(shards))
        
    return concatenate_datasets(balanced).shuffle(seed=seed)

def undersample_dataset(ds, seed=RANDOM_SEED):
    classCounts = Counter(ds["queue"])
    minSize = min(classCounts.values())
    balanced = []
    
    for queue in classCounts:
        sub = ds.filter(lambda ex: ex["queue"] == queue)
        balanced.append(sub.shuffle(seed=seed).select(range(minSize)))
        
    return concatenate_datasets(balanced).shuffle(seed=seed)

# DataLoader 
class EmailDataLoader:
    def __init__(self, dataset, tokenizer, batch_size, max_length, shuffle=True):
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.max_length = max_length
        self.shuffle = shuffle
        self.reset()
        
    def reset(self):
        self.current_position = 0
        self.indices = list(range(len(self.dataset)))
        if self.shuffle:
            random.shuffle(self.indices)
        
    def __len__(self):
        return len(self.dataset) // self.batch_size

    def next_batch(self):
        if self.current_position + self.batch_size > len(self.dataset):
            self.reset()
        
        batch_indices = self.indices[self.current_position : self.current_position + self.batch_size]
        self.current_position += self.batch_size
        
        batch_inputs = [] 
        batch_masks = []
        batch_labels = []
        
        for idx in batch_indices:
            item = self.dataset[idx]
            
            instruction_part = (
                f"Instruction: Classify this email into exactly one of the following categories: "
                f"Technical Support, Customer Service, Billing and Payments, Sales and Pre-Sales, General Inquiry.\n\n"
                f"Subject: {item['subject']}\n"
                f"Body: {item['body']}\n\n"
            )
            label_part = f"\n\nClass: {item['queue']}" + self.tokenizer.eos_token
            
            instruction_ids = self.tokenizer.encode(instruction_part, add_special_tokens = False)
            label_ids = self.tokenizer.encode(label_part, add_special_tokens = False)
            body_ids = self.tokenizer.encode(item['body'], add_special_tokens = False)
            
            max_body_len = max(0, self.max_length - len(instruction_ids) - len(label_ids))
            truncated_body_ids = body_ids[:max_body_len]
            
            input_ids = instruction_ids + truncated_body_ids + label_ids
            input_tensor = torch.tensor(input_ids, dtype = torch.long)
            
            pad_len = self.max_length - len(input_ids)
            if pad_len > 0:
                padding = torch.tensor([self.tokenizer.eos_token_id] * pad_len, dtype=torch.long)
                input_tensor = torch.cat([input_tensor, padding])
                attention_mask = torch.cat([torch.ones(len(input_ids), dtype=torch.long), torch.zeros(pad_len, dtype=torch.long)])
            else:
                input_tensor = input_tensor[:self.max_length]
                attention_mask = torch.ones(self.max_length, dtype=torch.long)

            labels = input_tensor.clone()
            label_start_idx = len(instruction_ids) + len(truncated_body_ids)
            labels[:label_start_idx] = -100 
            labels[attention_mask == 0] = -100 
            
            batch_inputs.append(input_tensor)
            batch_masks.append(attention_mask)
            batch_labels.append(labels)
            
        return torch.stack(batch_inputs), torch.stack(batch_masks), torch.stack(batch_labels)

# Training and Evaluation
def init_fresh_model():
    # Swapped from gpt2 to distilgpt2
    model = GPT2LMHeadModel.from_pretrained("distilgpt2")
    model.config.pad_token_id = model.config.eos_token_id

    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM, 
        inference_mode=False, 
        r=8, 
        lora_alpha=32,
        lora_dropout=0.1,
        target_modules=["c_attn"]
    )
    model = get_peft_model(model, peft_config)
    model.to(DEVICE)
    return model

def run_experiment(experiment_name, train_ds, val_ds, test_ds, tokenizer):
    print(f"\n{'='*50}\n> Starting Experiment: {experiment_name}\n{'='*50}")
    print(f"Training distribution: {Counter(train_ds['queue'])}")
    
    train_loader = EmailDataLoader(train_ds, tokenizer, BATCH_SIZE, MAX_LENGTH, shuffle=True)
    val_loader = EmailDataLoader(val_ds, tokenizer, BATCH_SIZE, MAX_LENGTH, shuffle=False)
    
    model = init_fresh_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    
    # Training Loop
    for epoch in range(EPOCHS):
        model.train()
        print(f"  > Epoch {epoch+1}/{EPOCHS}")
        train_loader.reset()
        
        # Added tqdm progress bar for training
        for i in tqdm(range(len(train_loader)), desc="Training"):
            x, mask, labels = train_loader.next_batch()
            x, mask, labels = x.to(DEVICE), mask.to(DEVICE), labels.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(input_ids=x, attention_mask=mask, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()

        # Validation loop
        model.eval()
        val_loss = 0
        with torch.no_grad():
            # Added tqdm progress bar for validation
            for i in tqdm(range(len(val_loader)), desc="Validating", leave=False):
                x_val, mask_val, labels_val = val_loader.next_batch()
                x_val, mask_val, labels_val = x_val.to(DEVICE), mask_val.to(DEVICE), labels_val.to(DEVICE)
                
                outputs = model(input_ids=x_val, attention_mask=mask_val, labels=labels_val)
                val_loss += outputs.loss.item()
                
        print(f"    > Validation Loss: {val_loss / len(val_loader):.4f}")

    # Evaluation Loop
    print("\n  > Evaluating on Test Set...")
    model.eval()
    y_true = []
    y_pred = []
    limit_eval = 200
    
    with torch.no_grad():
        # Added tqdm progress bar for evaluation
        for i in tqdm(range(min(len(test_ds), limit_eval)), desc="Evaluating"): 
            item = test_ds[i]
            prompt_text = (
                f"Instruction: Classify this email into exactly one of the following categories: "
                f"Technical Support, Customer Service, Billing and Payments, Sales and Pre-Sales, General Inquiry.\n\n"
                f"Subject: {item['subject']}\nBody: {item['body']}\n\nClass:"
            )
            
            inputs = tokenizer(prompt_text, return_tensors="pt", truncation=True, max_length=MAX_LENGTH-20).to(DEVICE)
            outputs = model.generate(
                **inputs, 
                max_new_tokens=10, 
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id, 
                num_return_sequences=1
            )
            
            generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
            answer = generated_text[len(prompt_text):].strip().lower()
            
            # Map generation to official class
            true_label = item['queue']
            predicted_label = "Unknown"
            for q in TARGET_QUEUES:
                if q.lower() in answer:
                    predicted_label = q
                    break
                    
            y_true.append(true_label)
            y_pred.append(predicted_label)

    # Calculate metrics
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, 
        y_pred, 
        labels=TARGET_QUEUES, 
        average='weighted', 
        zero_division=0
    )
    
    print(f"> Metrics for {experiment_name}:")
    print(f"Accuracy: {acc:.4f} | F1: {f1:.4f} | Recall: {recall:.4f} | Precision: {precision:.4f}")

    return {"accuracy": acc, "f1": f1, "recall": recall, "precision": precision, "support": support}

def plot_results(results):
    labels = list(results.keys())
    acc = [results[l]['accuracy'] for l in labels]
    f1 = [results[l]['f1'] for l in labels]
    recall = [results[l]['recall'] for l in labels]
    
    x = np.arange(len(labels))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - width, acc, width, label='Accuracy', color='#4C72B0')
    ax.bar(x, f1, width, label='F1 Score (Weighted)', color='#55A868')
    ax.bar(x + width, recall, width, label='Recall (Weighted)', color='#C44E52')
    
    ax.set_ylabel('Scores')
    # Updated chart title
    ax.set_title('DistilGPT-2 LoRA Performance by Data Balancing Strategy')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend(loc='lower right')
    ax.set_ylim(0, 1.1)
    
    for container in ax.containers:
        ax.bar_label(container, fmt='%.3f', padding=3)
        
    plt.tight_layout()
    # Updated output filename
    plt.savefig('distilgpt2_balancing_comparison.png')
    print("\n> Graph successfully saved as 'distilgpt2_balancing_comparison.png'")

# Main 
if __name__ == "__main__":
    print("> Loading raw data...")
    train_raw, val_ds, test_ds, _, _, _ = load_and_prepare_data()
    
    # Prepare data variants
    train_oversampled = oversample_dataset(train_raw)
    train_undersampled = undersample_dataset(train_raw)
    
    # Swapped from gpt2 to distilgpt2
    tokenizer = GPT2Tokenizer.from_pretrained("distilgpt2")
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.truncation_side = "right"
    
    experiments = {
        "Raw (Unbalanced)": train_raw,
        "Oversampled": train_oversampled,
        "Undersampled": train_undersampled
    }
    
    results = {}
    for name, train_data in experiments.items():
        results[name] = run_experiment(name, train_data, val_ds, test_ds, tokenizer)
        
    plot_results(results)