import sys
import os
import time
import psutil
import torch
import numpy as np
import random
import matplotlib.pyplot as plt
from collections import Counter
from tqdm import tqdm
from transformers import (
    GPT2Tokenizer, GPT2LMHeadModel,
    AutoTokenizer, AutoModelForSequenceClassification,
    Trainer, TrainingArguments, set_seed
)
from peft import get_peft_model, LoraConfig, TaskType
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from lib.datapreparation import load_and_prepare_data
from lib.balancing import balance_dataset_hybrid
from lib.visualization import plot_frozen_comparison

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_LENGTH = 512
BATCH_SIZE = 8
EPOCHS = 3
RANDOM_SEED = 42

# Set seed
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
set_seed(RANDOM_SEED)

print(f"> Using device: {DEVICE}")


# ============================================================================
# UTILITIES
# ============================================================================

def get_memory_usage():
    """Get current memory usage in MB"""
    process = psutil.Process(os.getpid())
    return ((process.memory_info().rss) / 1024) / 1024


def create_gpt_prompt(example, shot_type="zero", one_shot_ex=None, few_shot_exs=None):
    """Create prompt for GPT evaluation"""
    base = (
        "Classify the following email into one of these categories: "
        "General Inquiry, Technical Support, Customer Service, Billing and Payments, Sales and Pre-Sales.\n\n---\n\n"
    )
    
    examples = ""
    if shot_type == "one" and one_shot_ex:
        body = one_shot_ex['body'].replace('\n', ' ').strip()[:150]
        examples = f"Subject: {one_shot_ex['subject']}\nBody: {body}\nCategory: {one_shot_ex['queue']}\n\n---\n\n"
    elif shot_type == "few" and few_shot_exs:
        for ex in few_shot_exs:
            body = ex['body'].replace('\n', ' ').strip()[:150]
            examples += f"Subject: {ex['subject']}\nBody: {body}\nCategory: {ex['queue']}\n\n---\n\n"

    body = example['body'].replace('\n', ' ').strip()[:500]
    return base + examples + f"Subject: {example['subject']}\nBody: {body}\nCategory:"


# ============================================================================
# GPT2 FINE-TUNING
# ============================================================================

def train_gpt2_simple(train_ds, val_ds, dataset_name):
    """Train GPT2 with LoRA"""
    print(f"\n{'='*60}")
    print(f"> Training GPT2: {dataset_name}")
    print(f"{'='*60}")
    
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.truncation_side = "left"
    
    model = GPT2LMHeadModel.from_pretrained("gpt2")
    
    # Add LoRA
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=32,
        lora_dropout=0.1,
        target_modules=["c_attn"]
    )
    model = get_peft_model(model, peft_config)
    model.to(DEVICE)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    
    train_losses = []
    val_losses = []
    start_time = time.time()
    
    for epoch in range(EPOCHS):
        # Training
        model.train()
        train_loss = 0
        for i in tqdm(range(0, len(train_ds), BATCH_SIZE), desc=f"Epoch {epoch+1} - Train", leave=False):
            batch_end = min(i + BATCH_SIZE, len(train_ds))
            batch = train_ds[i:batch_end]
            
            texts = []
            for item in batch:
                text = f"Subject: {item['subject']}\nBody: {item['body']}\n\nClass: {item['queue']}" + tokenizer.eos_token
                texts.append(text)
            
            inputs = tokenizer(texts, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
            inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
            
            # Create labels
            labels = inputs['input_ids'].clone()
            for j in range(len(labels)):
                # Mask input tokens, only train on label
                labels[j, :inputs['input_ids'][j].ne(tokenizer.pad_token_id).sum()] = -100
            
            inputs['labels'] = labels
            
            optimizer.zero_grad()
            outputs = model(**inputs)
            outputs.loss.backward()
            optimizer.step()
            
            train_loss += outputs.loss.item()
        
        avg_train_loss = train_loss / (len(train_ds) // BATCH_SIZE + 1)
        train_losses.append(avg_train_loss)
        
        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for i in tqdm(range(0, len(val_ds), BATCH_SIZE), desc=f"Epoch {epoch+1} - Val", leave=False):
                batch_end = min(i + BATCH_SIZE, len(val_ds))
                batch = val_ds[i:batch_end]
                
                texts = []
                for item in batch:
                    text = f"Subject: {item['subject']}\nBody: {item['body']}\n\nClass: {item['queue']}" + tokenizer.eos_token
                    texts.append(text)
                
                inputs = tokenizer(texts, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
                inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
                
                labels = inputs['input_ids'].clone()
                for j in range(len(labels)):
                    labels[j, :inputs['input_ids'][j].ne(tokenizer.pad_token_id).sum()] = -100
                
                inputs['labels'] = labels
                
                outputs = model(**inputs)
                val_loss += outputs.loss.item()
        
        avg_val_loss = val_loss / (len(val_ds) // BATCH_SIZE + 1)
        val_losses.append(avg_val_loss)
        
        print(f"  Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
    
    total_time = time.time() - start_time
    
    return model, tokenizer, train_losses, val_losses, total_time


def evaluate_gpt2(model, tokenizer, test_ds, label_list, dataset_name):
    """Evaluate GPT2 zero/one/few shot"""
    print(f"\n{'='*60}")
    print(f"> GPT2 Zero/One/Few Shot: {dataset_name}")
    print(f"{'='*60}")
    
    one_shot_ex = test_ds[random.randint(0, len(test_ds) - 1)]
    
    few_shot_exs = []
    for cat in ["Technical Support", "Customer Service", "Billing and Payments", "Sales and Pre-Sales", "General Inquiry"]:
        for email in test_ds:
            if email['queue'] == cat:
                few_shot_exs.append(email)
                break
    
    model.eval()
    results = {}
    
    for shot_type in ["zero", "one", "few"]:
        preds = []
        true = []
        start_time = time.time()
        
        for example in tqdm(test_ds, desc=f"{shot_type.upper()}-SHOT", leave=False):
            prompt = create_gpt_prompt(example, shot_type=shot_type, 
                                      one_shot_ex=one_shot_ex, 
                                      few_shot_exs=few_shot_exs)
            
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
            inputs = inputs.to(DEVICE)
            
            with torch.no_grad():
                outputs = model.generate(
                    input_ids=inputs['input_ids'],
                    attention_mask=inputs['attention_mask'],
                    max_new_tokens=10,
                    pad_token_id=tokenizer.eos_token_id,
                    do_sample=False
                )
            
            text = tokenizer.decode(outputs[0], skip_special_tokens=True)
            prompt_text = tokenizer.decode(inputs['input_ids'][0], skip_special_tokens=True)
            answer = text[len(prompt_text):].strip().lower()
            
            pred = "Unknown"
            found = []
            for label in label_list:
                if label.lower() in answer:
                    found.append(label)
            
            if found:
                pred = max(found, key=len)
            
            preds.append(pred)
            true.append(example['queue'])
        
        elapsed = time.time() - start_time
        acc = accuracy_score(true, preds)
        precision, recall, f1, _ = precision_recall_fscore_support(
            true, preds, labels=label_list, average='weighted', zero_division=0
        )
        
        results[shot_type] = {
            'accuracy': acc,
            'f1': f1,
            'precision': precision,
            'recall': recall,
            'time': elapsed
        }
        
        print(f"\n{shot_type.upper()}-SHOT:")
        print(f"  Accuracy: {acc:.4f} | F1: {f1:.4f} | Precision: {precision:.4f} | Recall: {recall:.4f}")
        print(f"  Time: {elapsed:.2f}s")
    
    return results


# ============================================================================
# DISTILBERT FINE-TUNING & EVALUATION (Using Trainer for simplicity)
# ============================================================================

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average='weighted', zero_division=0
    )
    return {"accuracy": acc, "f1": f1, "precision": precision, "recall": recall}


def train_distilbert_simple(train_ds, val_ds, label2id, num_labels, dataset_name):
    """Train DistilBERT"""
    print(f"\n{'='*60}")
    print(f"> Training DistilBERT: {dataset_name}")
    print(f"{'='*60}")
    
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    
    # Tokenize
    def tokenize_fn(batch):
        texts = [f"Subject: {s}\nBody: {b}" for s, b in zip(batch["subject"], batch["body"])]
        encodings = tokenizer(texts, padding="max_length", truncation=True, max_length=MAX_LENGTH)
        encodings["labels"] = [label2id[q] for q in batch["queue"]]
        return encodings
    
    train_tok = train_ds.map(tokenize_fn, batched=True, remove_columns=train_ds.column_names)
    val_tok = val_ds.map(tokenize_fn, batched=True, remove_columns=val_ds.column_names)
    
    model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=num_labels)
    model.to(DEVICE)
    
    args = TrainingArguments(
        output_dir=f"./results_frozen_{dataset_name.replace(' ', '_')}",
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        learning_rate=2e-5,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        save_total_limit=1,
        seed=RANDOM_SEED,
        report_to="none"
    )
    
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_tok,
        eval_dataset=val_tok,
        compute_metrics=compute_metrics
    )
    
    start_time = time.time()
    trainer.train()
    total_time = time.time() - start_time
    
    # Extract loss history
    train_losses = []
    val_losses = []
    for log in trainer.state.log_history:
        if 'loss' in log:
            train_losses.append(log['loss'])
        if 'eval_loss' in log:
            val_losses.append(log['eval_loss'])
    
    # Test evaluation
    test_subset = val_ds.select(range(min(200, len(val_ds))))
    test_tok = test_subset.map(tokenize_fn, batched=True, remove_columns=test_subset.column_names)
    
    predictions_output = trainer.predict(test_tok)
    preds = np.argmax(predictions_output.predictions, axis=-1)
    true_labels = predictions_output.label_ids
    
    acc = accuracy_score(true_labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(true_labels, preds, average='weighted', zero_division=0)

    print(f"\nTest Results:")
    print(f"  Accuracy: {acc:.4f} | F1: {f1:.4f} | Precision: {precision:.4f} | Recall: {recall:.4f}")
    
    return {
        'train_loss': train_losses,
        'val_loss': val_losses,
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall,
        'train_time': total_time
    }


# ============================================================================
# VISUALIZATION
# ============================================================================
# (Visualization functions are in lib.visualization)


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("\n" + "="*60)
    print("FROZEN MODEL: GPT2 vs DistilBERT COMPARISON")
    print("="*60 + "\n")
    
    # Load data
    train_raw, val_ds, test_ds, label_list, label2id, id2label = load_and_prepare_data()
    num_labels = len(label_list)
    
    # Create balanced dataset
    train_balanced = balance_dataset_hybrid(train_raw, target_size=15000)
    
    datasets = {
        "Raw (Imbalanced)": train_raw,
        "Balanced (15K)": train_balanced
    }

    for dataset_name, train_ds in datasets.items():
        print(f"\n\n{'#'*60}")
        print(f"# Dataset: {dataset_name}")
        print(f"{'#'*60}")
        
        # Train and evaluate GPT2
        gpt_model, gpt_tokenizer, gpt_train_loss, gpt_val_loss, gpt_time = train_gpt2_simple(
            train_ds, val_ds, dataset_name
        )
        gpt_frozen_results = evaluate_gpt2(gpt_model, gpt_tokenizer, test_ds, label_list, dataset_name)
        
        gpt_results = {
            'train_loss': gpt_train_loss,
            'val_loss': gpt_val_loss,
            'train_time': gpt_time,
            'accuracy': gpt_frozen_results['zero']['accuracy'],
            'f1': gpt_frozen_results['zero']['f1'],
            'precision': gpt_frozen_results['zero']['precision'],
            'recall': gpt_frozen_results['zero']['recall']
        }
        
        # Train and evaluate DistilBERT
        distil_results = train_distilbert_simple(train_ds, val_ds, label2id, num_labels, dataset_name)
        
        # Plot comparison
        plot_frozen_comparison(gpt_results, distil_results, dataset_name, EPOCHS)
        
        # Print summary
        print(f"\n\n{'='*60}")
        print(f"SUMMARY: {dataset_name}")
        print(f"{'='*60}")
        
        print("\n> GPT2 Zero/One/Few Shot Results:")
        for shot_type in ["zero", "one", "few"]:
            r = gpt_frozen_results[shot_type]
            print(f"  {shot_type.upper()}-SHOT: Acc={r['accuracy']:.4f} | F1={r['f1']:.4f} | Precision={r['precision']:.4f} | Recall={r['recall']:.4f} | Time={r['time']:.2f}s")
        
        print("\n> DistilBERT Results:")
        print(f"  Accuracy: {distil_results['accuracy']:.4f} | F1: {distil_results['f1']:.4f}")
        print(f"  Precision: {distil_results['precision']:.4f} | Recall: {distil_results['recall']:.4f}")
        print(f"  Training Time: {distil_results['train_time']:.2f}s")


if __name__ == "__main__":
    main()

