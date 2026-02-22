import matplotlib.pyplot as plt


# ============================================================================
# DISTILBERT VISUALIZATION
# ============================================================================

def plot_distilbert_metrics(results, epochs):
    """
    Visualization for DistilBERT experiments (Raw, Oversampled, Undersampled)
    
    Args:
        results: dict with experiment names as keys and metrics as values
        epochs: number of training epochs
    """
    fig = plt.figure(figsize=(16, 10))
    epoch_range = range(1, epochs + 1)
    
    # Define consistent colors: Green, Red, Blue
    colors = ['#2ecc71', '#e74c3c', '#3498db']
    
    # Validation Loss Comparison
    ax1 = fig.add_subplot(221)
    markers = ['o', 's', '^']
    for idx, (name, metrics) in enumerate(results.items()):
        ax1.plot(epoch_range, metrics['val_loss'], label=name, marker=markers[idx], 
                 linewidth=2, markersize=8, color=colors[idx])
    ax1.set_title('Validation Loss Comparison', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Validation Loss', fontsize=12)
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # Training Loss Comparison
    ax2 = fig.add_subplot(222)
    for idx, (name, metrics) in enumerate(results.items()):
        ax2.plot(epoch_range, metrics['train_loss'], label=name, marker=markers[idx], 
                 linewidth=2, color=colors[idx])
    ax2.set_title('Training Loss Comparison', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Training Loss', fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    # Final Model Accuracy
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
    plt.close()


# ============================================================================
# GPT2 LORA (FINE-TUNED) VISUALIZATION
# ============================================================================

def plot_finetuned_gpt_metrics(results, epochs):
    """
    Visualization for fine-tuned GPT2 experiments (Raw, Oversampled, Undersampled)
    
    Args:
        results: dict with experiment names as keys and metrics as values
        epochs: number of training epochs
    """
    # Colors to match DistilBERT's plot
    colors = ['#2ecc71', '#e74c3c', '#3498db']
    labels = list(results.keys())
    epoch_range = range(1, epochs + 1)

    fig = plt.figure(figsize=(16, 10))

    # Validation Loss Comparison
    ax1 = fig.add_subplot(221)
    markers = ['o', 's', '^']
    for idx, name in enumerate(labels):
        ax1.plot(epoch_range, results[name]['val_loss'], label=name, marker=markers[idx],
                 linewidth=2, markersize=8, color=colors[idx])
    ax1.set_title('Validation Loss Comparison', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Validation Loss', fontsize=12)
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # Training Loss Comparison
    ax2 = fig.add_subplot(222)
    for idx, name in enumerate(labels):
        ax2.plot(epoch_range, results[name]['train_loss'], label=name, marker=markers[idx],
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
    plt.savefig('gpt2lora_metrics_visualization.png', dpi=300)
    print("\n> Visualization saved as 'gpt2lora_metrics_visualization.png'")
    plt.close()


# ============================================================================
# DISTILGPT2 (FINE-TUNED) VISUALIZATION
# ============================================================================

def plot_finetuned_distilgpt_metrics(results, epochs):
    """
    Visualization for fine-tuned DistilGPT2 experiments (Raw, Oversampled, Undersampled)
    
    Args:
        results: dict with experiment names as keys and metrics as values
        epochs: number of training epochs
    """
    # Colors to match other plots
    colors = ['#2ecc71', '#e74c3c', '#3498db']
    labels = list(results.keys())
    epoch_range = range(1, epochs + 1)

    fig = plt.figure(figsize=(16, 10))

    # Validation Loss Comparison
    ax1 = fig.add_subplot(221)
    markers = ['o', 's', '^']
    for idx, name in enumerate(labels):
        ax1.plot(epoch_range, results[name]['val_loss'], label=name, marker=markers[idx],
                 linewidth=2, markersize=8, color=colors[idx])
    ax1.set_title('Validation Loss Comparison', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Validation Loss', fontsize=12)
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # Training Loss Comparison
    ax2 = fig.add_subplot(222)
    for idx, name in enumerate(labels):
        ax2.plot(epoch_range, results[name]['train_loss'], label=name, marker=markers[idx],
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
    plt.close()


# ============================================================================
# FROZEN MODEL VISUALIZATION
# ============================================================================

def plot_frozen_comparison(gpt_results, distil_results, dataset_name, epochs):
    """
    Visualization for frozen model comparison (GPT2 vs DistilBERT)
    
    Args:
        gpt_results: dict with GPT2 metrics (train_loss, val_loss, accuracy, f1, precision, recall, train_time)
        distil_results: dict with DistilBERT metrics (train_loss, val_loss, accuracy, f1, precision, recall, train_time)
        dataset_name: name of the dataset used
        epochs: number of training epochs
    """
    fig = plt.figure(figsize=(18, 12))
    epoch_range = range(1, epochs + 1)
    colors = {'GPT2': '#2ecc71', 'DistilBERT': '#e74c3c'}
    
    # Validation Loss
    ax1 = fig.add_subplot(331)
    ax1.plot(epoch_range, gpt_results.get('val_loss', [0]*epochs), 'o-', label='GPT2', color=colors['GPT2'], linewidth=2)
    ax1.plot(epoch_range, distil_results['val_loss'], 's-', label='DistilBERT', color=colors['DistilBERT'], linewidth=2)
    ax1.set_title('Validation Loss', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Training Loss
    ax2 = fig.add_subplot(332)
    ax2.plot(epoch_range, gpt_results.get('train_loss', [0]*epochs), 'o-', label='GPT2', color=colors['GPT2'], linewidth=2)
    ax2.plot(epoch_range, distil_results['train_loss'], 's-', label='DistilBERT', color=colors['DistilBERT'], linewidth=2)
    ax2.set_title('Training Loss', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Accuracy
    ax3 = fig.add_subplot(333)
    models = ['GPT2', 'DistilBERT']
    accs = [gpt_results.get('accuracy', 0), distil_results['accuracy']]
    bars = ax3.bar(models, accs, color=[colors[m] for m in models], edgecolor='black', linewidth=1.5)
    ax3.set_title('Test Accuracy', fontsize=12, fontweight='bold')
    ax3.set_ylim(0, 1)
    ax3.grid(True, axis='y', alpha=0.3)
    for bar in bars:
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height, f'{height:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # F1 Score
    ax4 = fig.add_subplot(334)
    f1s = [gpt_results.get('f1', 0), distil_results['f1']]
    bars = ax4.bar(models, f1s, color=[colors[m] for m in models], edgecolor='black', linewidth=1.5)
    ax4.set_title('F1 Score', fontsize=12, fontweight='bold')
    ax4.set_ylim(0, 1)
    ax4.grid(True, axis='y', alpha=0.3)
    for bar in bars:
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height, f'{height:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # Precision
    ax5 = fig.add_subplot(335)
    precs = [gpt_results.get('precision', 0), distil_results['precision']]
    bars = ax5.bar(models, precs, color=[colors[m] for m in models], edgecolor='black', linewidth=1.5)
    ax5.set_title('Precision', fontsize=12, fontweight='bold')
    ax5.set_ylim(0, 1)
    ax5.grid(True, axis='y', alpha=0.3)
    for bar in bars:
        height = bar.get_height()
        ax5.text(bar.get_x() + bar.get_width()/2., height, f'{height:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # Recall
    ax6 = fig.add_subplot(336)
    recs = [gpt_results.get('recall', 0), distil_results['recall']]
    bars = ax6.bar(models, recs, color=[colors[m] for m in models], edgecolor='black', linewidth=1.5)
    ax6.set_title('Recall', fontsize=12, fontweight='bold')
    ax6.set_ylim(0, 1)
    ax6.grid(True, axis='y', alpha=0.3)
    for bar in bars:
        height = bar.get_height()
        ax6.text(bar.get_x() + bar.get_width()/2., height, f'{height:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # Training Time
    ax7 = fig.add_subplot(337)
    times = [gpt_results.get('train_time', 0), distil_results.get('train_time', 0)]
    bars = ax7.bar(models, times, color=[colors[m] for m in models], edgecolor='black', linewidth=1.5)
    ax7.set_title('Training Time (s)', fontsize=12, fontweight='bold')
    ax7.grid(True, axis='y', alpha=0.3)
    for bar in bars:
        height = bar.get_height()
        ax7.text(bar.get_x() + bar.get_width()/2., height, f'{height:.2f}', ha='center', va='bottom', fontweight='bold')
    
    # Dataset info
    ax8 = fig.add_subplot(338)
    ax8.text(0.5, 0.5, f'Dataset: {dataset_name}', ha='center', va='center', fontsize=14, fontweight='bold')
    ax8.axis('off')
    
    ax9 = fig.add_subplot(339)
    ax9.axis('off')
    
    plt.suptitle(f'GPT2 vs DistilBERT Comparison', fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig(f'frozen_comparison_{dataset_name.replace(" ", "_").lower()}.png', dpi=300)
    print(f"\n> Saved: frozen_comparison_{dataset_name.replace(' ', '_').lower()}.png")
    plt.close()

# ============================================================================
# FROZEN MODEL ZERO/ONE/FEW-SHOT EVALUATION VISUALIZATION
# ============================================================================

def plot_frozen_gpt_shots(results, model_name="GPT-2"):
    """
    Visualization for frozen model zero-shot, one-shot, and few-shot evaluation metrics.
    
    Args:
        results: dict with shot modes ('zero', 'one', 'few') as keys and metrics dict as values
                 Each metric dict contains: 'accuracy', 'f1', 'precision', 'recall', 'time', 'memory'
        model_name: Name of the model for the title (e.g., "GPT-2", "DistilGPT-2")
    """
    modes = list(results.keys())
    colors = ['#2ecc71', '#3498db', '#e74c3c']  # Green, Blue, Red
    
    fig = plt.figure(figsize=(14, 10))
    
    # Accuracy
    ax1 = fig.add_subplot(221)
    accuracies = [results[mode]['accuracy'] * 100 for mode in modes]
    bars = ax1.bar(modes, accuracies, color=colors, edgecolor='black', linewidth=1.5)
    ax1.set_title('Accuracy (%)', fontsize=12, fontweight='bold')
    ax1.set_ylim(0, 100)
    ax1.grid(True, axis='y', alpha=0.3)
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{height:.2f}%', ha='center', va='bottom', fontweight='bold', fontsize=10)
    
    # F1 Score
    ax2 = fig.add_subplot(222)
    f1_scores = [results[mode]['f1'] * 100 for mode in modes]
    bars = ax2.bar(modes, f1_scores, color=colors, edgecolor='black', linewidth=1.5)
    ax2.set_title('F1 Score (%)', fontsize=12, fontweight='bold')
    ax2.set_ylim(0, 100)
    ax2.grid(True, axis='y', alpha=0.3)
    for bar in bars:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{height:.2f}%', ha='center', va='bottom', fontweight='bold', fontsize=10)
    
    # Execution Time
    ax3 = fig.add_subplot(223)
    times = [results[mode]['time'] for mode in modes]
    bars = ax3.bar(modes, times, color=colors, edgecolor='black', linewidth=1.5)
    ax3.set_title('Execution Time (s)', fontsize=12, fontweight='bold')
    ax3.grid(True, axis='y', alpha=0.3)
    for bar in bars:
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}s', ha='center', va='bottom', fontweight='bold', fontsize=10)
    
    # Memory Usage
    ax4 = fig.add_subplot(224)
    memory = [results[mode]['memory'] for mode in modes]
    bars = ax4.bar(modes, memory, color=colors, edgecolor='black', linewidth=1.5)
    ax4.set_title('Memory Usage (MB)', fontsize=12, fontweight='bold')
    ax4.grid(True, axis='y', alpha=0.3)
    for bar in bars:
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}', ha='center', va='bottom', fontweight='bold', fontsize=10)
    
    filename = f"frozen_{model_name.lower().replace('-', '').replace(' ', '')}_shots_comparison.png"
    plt.suptitle(f'Frozen {model_name}: Zero-Shot vs One-Shot vs Few-Shot Evaluation', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    print(f"\n> Visualization saved as '{filename}'")
    plt.close()


def plot_frozen_model_comparison(gpt2_results, distilgpt_results):
    """
    Visualization comparing frozen GPT2 vs DistilGPT2 models across shot types.
    
    Args:
        gpt2_results: dict with shot modes as keys (zero, one, few) and metrics as values
        distilgpt_results: dict with shot modes as keys (zero, one, few) and metrics as values
    """
    modes = list(gpt2_results.keys())
    colors = {'GPT-2': '#2ecc71', 'DistilGPT-2': '#3498db'}
    
    fig = plt.figure(figsize=(14, 10))
    
    # Accuracy Comparison
    ax1 = fig.add_subplot(221)
    x = range(len(modes))
    width = 0.35
    gpt2_acc = [gpt2_results[mode]['accuracy'] * 100 for mode in modes]
    distil_acc = [distilgpt_results[mode]['accuracy'] * 100 for mode in modes]
    ax1.bar([i - width/2 for i in x], gpt2_acc, width, label='GPT-2', color=colors['GPT-2'], edgecolor='black', linewidth=1.5)
    ax1.bar([i + width/2 for i in x], distil_acc, width, label='DistilGPT-2', color=colors['DistilGPT-2'], edgecolor='black', linewidth=1.5)
    ax1.set_title('Accuracy (%)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Accuracy (%)')
    ax1.set_xticks(x)
    ax1.set_xticklabels(modes)
    ax1.set_ylim(0, 100)
    ax1.legend()
    ax1.grid(True, axis='y', alpha=0.3)
    
    # F1 Score Comparison
    ax2 = fig.add_subplot(222)
    gpt2_f1 = [gpt2_results[mode]['f1'] * 100 for mode in modes]
    distil_f1 = [distilgpt_results[mode]['f1'] * 100 for mode in modes]
    ax2.bar([i - width/2 for i in x], gpt2_f1, width, label='GPT-2', color=colors['GPT-2'], edgecolor='black', linewidth=1.5)
    ax2.bar([i + width/2 for i in x], distil_f1, width, label='DistilGPT-2', color=colors['DistilGPT-2'], edgecolor='black', linewidth=1.5)
    ax2.set_title('F1 Score (%)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('F1 Score (%)')
    ax2.set_xticks(x)
    ax2.set_xticklabels(modes)
    ax2.set_ylim(0, 100)
    ax2.legend()
    ax2.grid(True, axis='y', alpha=0.3)
    
    # Time Comparison
    ax3 = fig.add_subplot(223)
    gpt2_time = [gpt2_results[mode]['time'] for mode in modes]
    distil_time = [distilgpt_results[mode]['time'] for mode in modes]
    ax3.bar([i - width/2 for i in x], gpt2_time, width, label='GPT-2', color=colors['GPT-2'], edgecolor='black', linewidth=1.5)
    ax3.bar([i + width/2 for i in x], distil_time, width, label='DistilGPT-2', color=colors['DistilGPT-2'], edgecolor='black', linewidth=1.5)
    ax3.set_title('Execution Time (s)', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Time (s)')
    ax3.set_xticks(x)
    ax3.set_xticklabels(modes)
    ax3.legend()
    ax3.grid(True, axis='y', alpha=0.3)
    
    # Memory Comparison
    ax4 = fig.add_subplot(224)
    gpt2_mem = [gpt2_results[mode]['memory'] for mode in modes]
    distil_mem = [distilgpt_results[mode]['memory'] for mode in modes]
    ax4.bar([i - width/2 for i in x], gpt2_mem, width, label='GPT-2', color=colors['GPT-2'], edgecolor='black', linewidth=1.5)
    ax4.bar([i + width/2 for i in x], distil_mem, width, label='DistilGPT-2', color=colors['DistilGPT-2'], edgecolor='black', linewidth=1.5)
    ax4.set_title('Memory Usage (MB)', fontsize=12, fontweight='bold')
    ax4.set_ylabel('Memory (MB)')
    ax4.set_xticks(x)
    ax4.set_xticklabels(modes)
    ax4.legend()
    ax4.grid(True, axis='y', alpha=0.3)
    
    plt.suptitle('Frozen Model Comparison: GPT-2 vs DistilGPT-2', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('frozen_models_comparison.png', dpi=300)
    print("\n> Visualization saved as 'frozen_models_comparison.png'")
    plt.close()


def plot_dataset_comparison(raw_results, balanced_results, model_name="GPT-2"):
    """
    Visualization comparing performance between raw and balanced datasets.
    
    Args:
        raw_results: dict with shot modes as keys and metrics as values (raw dataset results)
        balanced_results: dict with shot modes as keys and metrics as values (balanced dataset results)
        model_name: Name of the model for the title (e.g., "GPT-2", "DistilGPT-2")
    """
    modes = list(raw_results.keys())
    colors = {'Raw': '#e74c3c', 'Balanced': '#2ecc71'}
    
    fig = plt.figure(figsize=(18, 12))
    
    # Accuracy Comparison
    ax1 = fig.add_subplot(231)
    x = range(len(modes))
    width = 0.35
    raw_acc = [raw_results[mode]['accuracy'] * 100 for mode in modes]
    balanced_acc = [balanced_results[mode]['accuracy'] * 100 for mode in modes]
    ax1.bar([i - width/2 for i in x], raw_acc, width, label='Raw', color=colors['Raw'], edgecolor='black', linewidth=1.5)
    ax1.bar([i + width/2 for i in x], balanced_acc, width, label='Balanced', color=colors['Balanced'], edgecolor='black', linewidth=1.5)
    ax1.set_title('Accuracy (%)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Accuracy (%)')
    ax1.set_xticks(x)
    ax1.set_xticklabels(modes)
    ax1.set_ylim(0, 100)
    ax1.legend()
    ax1.grid(True, axis='y', alpha=0.3)
    
    # F1 Score Comparison
    ax2 = fig.add_subplot(232)
    raw_f1 = [raw_results[mode]['f1'] * 100 for mode in modes]
    balanced_f1 = [balanced_results[mode]['f1'] * 100 for mode in modes]
    ax2.bar([i - width/2 for i in x], raw_f1, width, label='Raw', color=colors['Raw'], edgecolor='black', linewidth=1.5)
    ax2.bar([i + width/2 for i in x], balanced_f1, width, label='Balanced', color=colors['Balanced'], edgecolor='black', linewidth=1.5)
    ax2.set_title('F1 Score (%)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('F1 Score (%)')
    ax2.set_xticks(x)
    ax2.set_xticklabels(modes)
    ax2.set_ylim(0, 100)
    ax2.legend()
    ax2.grid(True, axis='y', alpha=0.3)
    
    # Precision Comparison
    ax3 = fig.add_subplot(233)
    raw_prec = [raw_results[mode]['precision'] * 100 for mode in modes]
    balanced_prec = [balanced_results[mode]['precision'] * 100 for mode in modes]
    ax3.bar([i - width/2 for i in x], raw_prec, width, label='Raw', color=colors['Raw'], edgecolor='black', linewidth=1.5)
    ax3.bar([i + width/2 for i in x], balanced_prec, width, label='Balanced', color=colors['Balanced'], edgecolor='black', linewidth=1.5)
    ax3.set_title('Precision (%)', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Precision (%)')
    ax3.set_xticks(x)
    ax3.set_xticklabels(modes)
    ax3.set_ylim(0, 100)
    ax3.legend()
    ax3.grid(True, axis='y', alpha=0.3)
    
    # Recall Comparison
    ax4 = fig.add_subplot(234)
    raw_rec = [raw_results[mode]['recall'] * 100 for mode in modes]
    balanced_rec = [balanced_results[mode]['recall'] * 100 for mode in modes]
    ax4.bar([i - width/2 for i in x], raw_rec, width, label='Raw', color=colors['Raw'], edgecolor='black', linewidth=1.5)
    ax4.bar([i + width/2 for i in x], balanced_rec, width, label='Balanced', color=colors['Balanced'], edgecolor='black', linewidth=1.5)
    ax4.set_title('Recall (%)', fontsize=12, fontweight='bold')
    ax4.set_ylabel('Recall (%)')
    ax4.set_xticks(x)
    ax4.set_xticklabels(modes)
    ax4.set_ylim(0, 100)
    ax4.legend()
    ax4.grid(True, axis='y', alpha=0.3)
    
    # Time Comparison
    ax5 = fig.add_subplot(235)
    raw_time = [raw_results[mode]['time'] for mode in modes]
    balanced_time = [balanced_results[mode]['time'] for mode in modes]
    ax5.bar([i - width/2 for i in x], raw_time, width, label='Raw', color=colors['Raw'], edgecolor='black', linewidth=1.5)
    ax5.bar([i + width/2 for i in x], balanced_time, width, label='Balanced', color=colors['Balanced'], edgecolor='black', linewidth=1.5)
    ax5.set_title('Execution Time (s)', fontsize=12, fontweight='bold')
    ax5.set_ylabel('Time (s)')
    ax5.set_xticks(x)
    ax5.set_xticklabels(modes)
    ax5.legend()
    ax5.grid(True, axis='y', alpha=0.3)
    
    # Memory Comparison
    ax6 = fig.add_subplot(236)
    raw_mem = [raw_results[mode]['memory'] for mode in modes]
    balanced_mem = [balanced_results[mode]['memory'] for mode in modes]
    ax6.bar([i - width/2 for i in x], raw_mem, width, label='Raw', color=colors['Raw'], edgecolor='black', linewidth=1.5)
    ax6.bar([i + width/2 for i in x], balanced_mem, width, label='Balanced', color=colors['Balanced'], edgecolor='black', linewidth=1.5)
    ax6.set_title('Memory Usage (MB)', fontsize=12, fontweight='bold')
    ax6.set_ylabel('Memory (MB)')
    ax6.set_xticks(x)
    ax6.set_xticklabels(modes)
    ax6.legend()
    ax6.grid(True, axis='y', alpha=0.3)
    
    plt.suptitle(f'Dataset Comparison ({model_name}): Raw vs Balanced Dataset Performance', fontsize=16, fontweight='bold')
    plt.tight_layout()
    filename = f"dataset_comparison_{model_name.lower().replace('-', '')}.png"
    plt.savefig(filename, dpi=300)
    print(f"\n> Visualization saved as '{filename}'")
    plt.close()