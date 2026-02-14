import os, sys
import torch
import numpy as np
import matplotlib.pyplot as plt
import random
from collections import Counter
from datasets import concatenate_datasets
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
from sklearn.metrics import accuracy_score
from tqdm import tqdm

# Updated imports for modern PyTorch mixed precision
from torch.amp import autocast
from torch.cuda.amp import GradScaler

# Load custom library
if '__file__' in globals():
    base_path = os.path.dirname(__file__)
else:
    base_path = os.getcwd()

sys.path.append(os.path.abspath(os.path.join(base_path, '..')))
from lib.datapreparation import load_and_prepare_data
from lib.balancing import oversample_dataset, undersample_dataset

MAX_LENGTH = 512
BATCH_SIZE = 16     # DistilBERT handles larger batches more efficiently than GPT-2
EPOCHS = 6          # Extended to 6 epochs to show progress over time instead of single epoch
RANDOM_SEED = 42

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"> Using device: {DEVICE}")

# Set random seeds
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

# --- DataLoader ---
class BertEmailDataLoader:
    def __init__(self, dataset, tokenizer, label2id, batch_size, max_length, shuffle=True):
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.label2id = label2id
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
        
        texts = []
        labels = []
        
        for idx in batch_indices:
            item = self.dataset[idx]
            # Concatenate subject and body as per requirements
            text = f"Subject: {item['subject']}\nBody: {item['body']}"
            texts.append(text)
            labels.append(self.label2id[item['queue']])
            
        encodings = self.tokenizer(
            texts, 
            truncation=True, 
            padding='max_length', 
            max_length=self.max_length, 
            return_tensors="pt"
        )
        
        return encodings['input_ids'], encodings['attention_mask'], torch.tensor(labels, dtype=torch.long)

# Training and evaluation
def run_experiment(experiment_name, train_ds, val_ds, test_ds, tokenizer, label2id, num_labels):
    print(f"\n{'='*50}\n> Starting Experiment: {experiment_name}\n{'='*50}")
    
    train_loader = BertEmailDataLoader(train_ds, tokenizer, label2id, BATCH_SIZE, MAX_LENGTH, shuffle=True)
    val_loader = BertEmailDataLoader(val_ds, tokenizer, label2id, BATCH_SIZE, MAX_LENGTH, shuffle=False)
    
    # Initialize DistilBERT for Sequence Classification
    model = DistilBertForSequenceClassification.from_pretrained(
        "distilbert-base-uncased", 
        num_labels=num_labels
    )
    model.to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    
    # Initialize GradScaler
    scaler = GradScaler()
    
    history = {'train_loss': [], 'val_loss': []}
    
    for epoch in range(EPOCHS):
        model.train()
        total_train_loss = 0
        train_loader.reset()
        
        for i in tqdm(range(len(train_loader)), desc=f"Epoch {epoch+1}/{EPOCHS} [Train]"):
            b_input_ids, b_mask, b_labels = train_loader.next_batch()
            b_input_ids, b_mask, b_labels = b_input_ids.to(DEVICE), b_mask.to(DEVICE), b_labels.to(DEVICE)
            
            optimizer.zero_grad()
            
            # --- Updated Mixed Precision Forward Pass ---
            with autocast(device_type=DEVICE):
                outputs = model(input_ids=b_input_ids, attention_mask=b_mask, labels=b_labels)
                loss = outputs.loss
            
            total_train_loss += loss.item()
            
            # --- Scaled Backward Pass ---
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
        avg_train_loss = total_train_loss / len(train_loader)
        history['train_loss'].append(avg_train_loss)

        # Validation
        model.eval()
        total_val_loss = 0
        with torch.no_grad():
            for i in tqdm(range(len(val_loader)), desc=f"Epoch {epoch+1}/{EPOCHS} [Val]", leave=False):
                b_input_ids, b_mask, b_labels = val_loader.next_batch()
                b_input_ids, b_mask, b_labels = b_input_ids.to(DEVICE), b_mask.to(DEVICE), b_labels.to(DEVICE)
                
                # --- Updated Mixed Precision Validation Forward Pass ---
                with autocast(device_type=DEVICE):
                    outputs = model(input_ids=b_input_ids, attention_mask=b_mask, labels=b_labels)
                
                total_val_loss += outputs.loss.item()
                
        avg_val_loss = total_val_loss / len(val_loader)
        history['val_loss'].append(avg_val_loss)
        print(f"    > Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

    # Test Evaluation
    print("\n  > Evaluating on Test Set...")
    model.eval()
    y_true, y_pred = [], []
    limit_eval = 500 
    
    with torch.no_grad():
        for i in tqdm(range(min(len(test_ds), limit_eval)), desc="Evaluating"): 
            item = test_ds[i]
            text = f"Subject: {item['subject']}\nBody: {item['body']}"
            inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_LENGTH).to(DEVICE)
            
            # --- Updated Autocast during inference ---
            with autocast(device_type=DEVICE):
                outputs = model(**inputs)
                
            prediction = torch.argmax(outputs.logits, dim=-1).item()
            
            y_true.append(label2id[item['queue']])
            y_pred.append(prediction)

    acc = accuracy_score(y_true, y_pred)
    print(f"> Accuracy for {experiment_name}: {acc:.4f}")
    history['final_accuracy'] = acc

    return history

# Visualization
def plot_comprehensive_metrics(results):
    fig = plt.figure(figsize=(16, 10))
    epochs = range(1, EPOCHS + 1)
    
    ax1 = fig.add_subplot(221)
    markers = ['o', 's', '^']
    for idx, (name, metrics) in enumerate(results.items()):
        ax1.plot(epochs, metrics['val_loss'], label=name, marker=markers[idx], linewidth=2, markersize=8)
    ax1.set_title('Validation Loss Comparison', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Validation Loss', fontsize=12)
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2 = fig.add_subplot(222)
    for idx, (name, metrics) in enumerate(results.items()):
        ax2.plot(epochs, metrics['train_loss'], label=name, marker=markers[idx], linewidth=2)
    ax2.set_title('Training Loss Comparison', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Training Loss', fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    ax3 = fig.add_subplot(212)
    names = list(results.keys())
    accuracies = [results[name]['final_accuracy'] * 100 for name in names]
    colors = ['#2ecc71', '#e74c3c', '#3498db']
    
    bars = ax3.bar(names, accuracies, color=colors, edgecolor='black', linewidth=1.5)
    ax3.set_title('Final Model Accuracy (%)', fontsize=14, fontweight='bold')
    ax3.set_ylim(0, 100)
    ax3.grid(True, axis='y', alpha=0.3)
    
    for bar in bars:
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{height:.2f}%', ha='center', va='bottom', fontweight='bold', fontsize=12)

    plt.tight_layout()
    plt.savefig('distilbert_metrics_visualization.png', dpi=300)
    print("\n> Visualization saved as 'distilbert_metrics_visualization.png'")

if __name__ == "__main__":
    print("> Loading raw data...")
    train_raw, val_ds, test_ds, label_list, label2id, id2label = load_and_prepare_data()
    num_labels = len(label_list)
    
    train_oversampled = oversample_dataset(train_raw)
    train_undersampled = undersample_dataset(train_raw)
    
    tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
    
    experiments = {
        "Raw (Imbalanced)": train_raw,
        "Oversampled": train_oversampled,
        "Undersampled": train_undersampled
    }
    
    results = {}
    for name, train_data in experiments.items():
        results[name] = run_experiment(name, train_data, val_ds, test_ds, tokenizer, label2id, num_labels)
        
    plot_comprehensive_metrics(results)