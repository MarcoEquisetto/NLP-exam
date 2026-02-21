import os, sys
import torch
import numpy as np
import matplotlib.pyplot as plt
import random
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
    Trainer, 
    TrainingArguments, 
    set_seed
)
from sklearn.metrics import accuracy_score, classification_report

# Load custom library
if '__file__' in globals():
    base_path = os.path.dirname(__file__)
else:
    base_path = os.getcwd()

sys.path.append(os.path.abspath(os.path.join(base_path, '..')))
from lib.datapreparation import load_and_prepare_data
from lib.balancing import oversample_dataset, undersample_dataset

MAX_LENGTH = 512
BATCH_SIZE = 16
EPOCHS = 6
RANDOM_SEED = 42

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"> Using device: {DEVICE}")

# Set random seeds globally
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
set_seed(RANDOM_SEED)

# Metrics calculation for Trainer
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return {"accuracy": accuracy_score(labels, predictions)}

# Data Preparation helper
def prepare_dataset(dataset, tokenizer, label2id):
    def map_fn(elem):
        # Combine subject and body
        texts = [f"Subject: {s}\nBody: {b}" for s, b in zip(elem["subject"], elem["body"])]
        # Tokenize
        encodings = tokenizer(texts, padding="max_length", truncation=True, max_length=MAX_LENGTH)
        # Map labels
        encodings["labels"] = [label2id[q] for q in elem["queue"]]
        return encodings
    
    return dataset.map(map_fn, batched=True, remove_columns=dataset.column_names)

# Training and evaluation using HuggingFace Trainer
def run_experiment(experiment_name, train_ds, val_ds, test_ds, tokenizer, label2id, num_labels):
    print(f"\n{'='*50}\n> Starting Experiment: {experiment_name}\n{'='*50}")
    
    # Pre-tokenize datasets
    print("  > Tokenizing datasets...")
    train_tokenized = prepare_dataset(train_ds, tokenizer, label2id)
    val_tokenized = prepare_dataset(val_ds, tokenizer, label2id)
    
    # Limit test evaluation to 500 records as in the original script
    limit_eval = min(len(test_ds), 500)
    test_subset = test_ds.select(range(limit_eval))
    test_tokenized = prepare_dataset(test_subset, tokenizer, label2id)
    
    # Initialize Model
    model = AutoModelForSequenceClassification.from_pretrained(
        "distilbert-base-uncased", 
        num_labels=num_labels
    )
    model.to(DEVICE)
    
    # Set Training Arguments
    args = TrainingArguments(
        output_dir=f"./results_{experiment_name.replace(' ', '_')}",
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
        report_to="none" # Prevents clutter in the terminal from wandb/tensorboard
    )
    
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_tokenized,
        eval_dataset=val_tokenized,
        compute_metrics=compute_metrics
    )
    
    print("\n  > Training...")
    trainer.train()
    
    # Extract loss history for plotting
    train_losses, val_losses = {}, {}
    for log in trainer.state.log_history:
        epoch = round(log.get('epoch', 0))
        if 'loss' in log:
            train_losses[epoch] = log['loss']
        if 'eval_loss' in log:
            val_losses[epoch] = log['eval_loss']
            
    history = {'train_loss': [], 'val_loss': []}
    for epoch in range(1, EPOCHS + 1):
        # Fallback to 0 if a log is missing
        history['train_loss'].append(train_losses.get(epoch, 0))
        history['val_loss'].append(val_losses.get(epoch, 0))

    # Test Evaluation and Classification Report
    print("\n  > Evaluating on Test Set...")
    import time, psutil
    eval_start_time = time.time()
    eval_process = psutil.Process(os.getpid())
    eval_mem_before = eval_process.memory_info().rss / (1024 ** 2)
    predictions_output = trainer.predict(test_tokenized)
    eval_elapsed = time.time() - eval_start_time
    eval_mem_after = eval_process.memory_info().rss / (1024 ** 2)

    # Extract predictions and true labels
    preds = np.argmax(predictions_output.predictions, axis=-1)
    true_labels = predictions_output.label_ids

    acc = accuracy_score(true_labels, preds)
    from sklearn.metrics import precision_recall_fscore_support
    precision, recall, f1, support = precision_recall_fscore_support(
        true_labels, preds, average='weighted', zero_division=0
    )

    # Reconstruct target names in the correct ID order for the report
    target_names = [label for label, idx in sorted(label2id.items(), key=lambda item: item[1])]

    print(f"\n{'-'*50}")
    print(f"> Classification Report: {experiment_name}")
    print(f"{'-'*50}")
    print(classification_report(true_labels, preds, target_names=target_names, digits=4))

    print(f"> Metrics for {experiment_name}:")
    print(f"Accuracy: {acc:.4f} | F1: {f1:.4f} | Recall: {recall:.4f} | Precision: {precision:.4f}")
    print(f"    [Resource Usage] Evaluation time: {eval_elapsed:.2f} seconds")
    print(f"    [Resource Usage] Memory used: {eval_mem_after - eval_mem_before:.2f} MB (delta), {eval_mem_after:.2f} MB (final)")

    history['final_accuracy'] = acc
    history['final_f1'] = f1
    history['final_recall'] = recall
    history['final_precision'] = precision
    history['final_support'] = support

    return history

# Visualization
def plot_comprehensive_metrics(results):
    fig = plt.figure(figsize=(16, 10))
    epochs = range(1, EPOCHS + 1)
    
    # Define consistent colors: Green, Red, Blue
    colors = ['#2ecc71', '#e74c3c', '#3498db']
    
    ax1 = fig.add_subplot(221)
    markers = ['o', 's', '^']
    for idx, (name, metrics) in enumerate(results.items()):
        ax1.plot(epochs, metrics['val_loss'], label=name, marker=markers[idx], 
                 linewidth=2, markersize=8, color=colors[idx])
    ax1.set_title('Validation Loss Comparison', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Validation Loss', fontsize=12)
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2 = fig.add_subplot(222)
    for idx, (name, metrics) in enumerate(results.items()):
        ax2.plot(epochs, metrics['train_loss'], label=name, marker=markers[idx], 
                 linewidth=2, color=colors[idx])
    ax2.set_title('Training Loss Comparison', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Training Loss', fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    ax3 = fig.add_subplot(212)
    names = list(results.keys())
    accuracies = [results[name]['final_accuracy'] * 100 for name in names]
    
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
    
    print("> Balancing datasets...")
    train_oversampled = oversample_dataset(train_raw)
    train_undersampled = undersample_dataset(train_raw)
    
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    
    experiments = {
        "Raw (Imbalanced)": train_raw,
        "Oversampled": train_oversampled,
        "Undersampled": train_undersampled
    }
    
    results = {}
    for name, train_data in experiments.items():
        results[name] = run_experiment(name, train_data, val_ds, test_ds, tokenizer, label2id, num_labels)
        
    plot_comprehensive_metrics(results)