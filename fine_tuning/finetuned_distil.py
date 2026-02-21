import os, sys
import torch
import numpy as np
import matplotlib.pyplot as plt
import random
from collections import Counter
from transformers import GPT2Tokenizer, GPT2LMHeadModel
from peft import get_peft_model, LoraConfig, TaskType
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
from tqdm import tqdm

# Load custom library
if '__file__' in globals():
    base_path = os.path.dirname(__file__)
else:
    base_path = os.getcwd()

sys.path.append(os.path.abspath(os.path.join(base_path, '..')))
from lib.datapreparation import load_and_prepare_data
from lib.balancing import oversample_dataset, undersample_dataset

MAX_LENGTH = 512
BATCH_SIZE = 4
EPOCHS = 3
RANDOM_SEED = 42
TARGET_QUEUES = ["Technical Support", "Customer Service", "Billing and Payments", "Sales and Pre-Sales", "General Inquiry"]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

# Set random seeds
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)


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
    train_losses = []
    val_losses = []
    for epoch in range(EPOCHS):
        model.train()
        print(f"  > Epoch {epoch+1}/{EPOCHS}")
        train_loader.reset()
        running_train_loss = 0
        # Added tqdm progress bar for training
        for i in tqdm(range(len(train_loader)), desc="Training"):
            x, mask, labels = train_loader.next_batch()
            x, mask, labels = x.to(DEVICE), mask.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(input_ids=x, attention_mask=mask, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            running_train_loss += loss.item()
        avg_train_loss = running_train_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        # Validation loop with time/memory tracking
        import time, psutil
        val_start_time = time.time()
        val_process = psutil.Process(os.getpid())
        val_mem_before = val_process.memory_info().rss / (1024 ** 2)
        model.eval()
        val_loss = 0
        with torch.no_grad():
            # Added tqdm progress bar for validation
            for i in tqdm(range(len(val_loader)), desc="Validating", leave=False):
                x_val, mask_val, labels_val = val_loader.next_batch()
                x_val, mask_val, labels_val = x_val.to(DEVICE), mask_val.to(DEVICE), labels_val.to(DEVICE)
                outputs = model(input_ids=x_val, attention_mask=mask_val, labels=labels_val)
                val_loss += outputs.loss.item()
        avg_val_loss = val_loss / len(val_loader)
        val_losses.append(avg_val_loss)
        val_elapsed = time.time() - val_start_time
        val_mem_after = val_process.memory_info().rss / (1024 ** 2)
        print(f"    > Training Loss: {avg_train_loss:.4f} | Validation Loss: {avg_val_loss:.4f}")
        print(f"    [Resource Usage] Validation time: {val_elapsed:.2f} seconds")
        print(f"    [Resource Usage] Memory used: {val_mem_after - val_mem_before:.2f} MB (delta), {val_mem_after:.2f} MB (final)")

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
    
    print(f"\n{'-'*50}")
    print(f"> Classification Report: {experiment_name}")
    print(classification_report(y_true, y_pred, labels=TARGET_QUEUES, digits=4, zero_division=0))
    print(f"{'-'*50}")

    print(f"> Metrics for {experiment_name}:")
    print(f"Accuracy: {acc:.4f} | F1: {f1:.4f} | Recall: {recall:.4f} | Precision: {precision:.4f}")

    return {
        "accuracy": acc,
        "f1": f1,
        "recall": recall,
        "precision": precision,
        "support": support,
        "train_loss": train_losses,
        "val_loss": val_losses
    }

def plot_results(results):
    # Colors to match Bert's plot
    colors = ['#2ecc71', '#e74c3c', '#3498db']
    labels = list(results.keys())
    epochs = range(1, len(next(iter(results.values()))['train_loss']) + 1)

    fig = plt.figure(figsize=(16, 10))

    # Validation Loss Comparison
    ax1 = fig.add_subplot(221)
    markers = ['o', 's', '^']
    for idx, name in enumerate(labels):
        ax1.plot(epochs, results[name]['val_loss'], label=name, marker=markers[idx],
                 linewidth=2, markersize=8, color=colors[idx])
    ax1.set_title('Validation Loss Comparison', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Validation Loss', fontsize=12)
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # Training Loss Comparison
    ax2 = fig.add_subplot(222)
    for idx, name in enumerate(labels):
        ax2.plot(epochs, results[name]['train_loss'], label=name, marker=markers[idx],
                 linewidth=2, color=colors[idx])
    ax2.set_title('Training Loss Comparison', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Training Loss', fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    # Final Model Accuracy
    ax3 = fig.add_subplot(212)
    accuracies = [results[name]['accuracy'] * 100 for name in labels]
    bars = ax3.bar(labels, accuracies, color=colors, edgecolor='black', linewidth=1.5)
    ax3.set_title('Final Model Accuracy (%)', fontsize=14, fontweight='bold')
    ax3.set_ylim(0, 100)
    ax3.grid(True, axis='y', alpha=0.3)
    for bar in bars:
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{height:.2f}%', ha='center', va='bottom', fontweight='bold', fontsize=12)

    plt.tight_layout()
    plt.savefig('distilgpt2_metrics_visualization.png', dpi=300)
    print("\n> Visualization saved as 'distilgpt2_metrics_visualization.png'")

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