import sys
import os
import time
import psutil
import torch
import random
from transformers import GPT2Tokenizer, GPT2LMHeadModel
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from lib.datapreparation import load_and_prepare_data
from lib.balancing import balance_dataset_hybrid
from lib.visualization import plot_frozen_gpt_shots, plot_frozen_model_comparison, plot_dataset_comparison

# Returns the current memory (in MB) used by the process
def get_memory_usage():
    process = psutil.Process(os.getpid())
    mem = ((process.memory_info().rss)/1024)/1024
    return mem

# Creation of the prompt used by the model
def create_prompt(example, shot_type="zero", one_shot_ex=None, few_shot_exs=None):
    
    base_instruction = (
        "Classify the following email into one of these categories: "
        "General Inquiry, Technical Support, Customer Service, Billing and Payments, Sales and Pre-Sales.\n\n"
        "---\n\n"
    )
    
    examples_text = ""
    # Random pre-extracted example from the training set
    if shot_type == "one" and one_shot_ex:
        clean_ex_body = one_shot_ex['body'].replace('\n', ' ').strip()[:150]
        examples_text = f"Subject: {one_shot_ex['subject']}\nBody: {clean_ex_body}\nCategory: {one_shot_ex['queue']}\n\n---\n\n"

    # 5 pre-extracted examples for each category, so the model understands the differences better
    elif shot_type == "few" and few_shot_exs:
        for ex in few_shot_exs:
           clean_ex_body = ex['body'].replace('\n', ' ').strip()[:150]
           examples_text += f"Subject: {ex['subject']}\nBody: {clean_ex_body}\nCategory: {ex['queue']}\n\n---\n\n"

    clean_body = example['body'].replace('\n', ' ').strip()[:500]
    target_text = f"Subject: {example['subject']}\nBody: {clean_body}\nCategory:"
    
    return base_instruction + examples_text + target_text

def evaluate_model(model_name, test_ds, label_list, one_shot_example, few_shot_examples):
    """
    Evaluate a frozen model with zero-shot, one-shot, and few-shot prompts.
    
    Args:
        model_name: Name of the model ('gpt2' or 'distilgpt2')
        test_ds: Test dataset
        label_list: List of classification labels
        one_shot_example: Example for one-shot learning
        few_shot_examples: Examples for few-shot learning
        
    Returns:
        Dictionary with results for each shot type
    """
    
    # Load tokenizer and model
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    model = GPT2LMHeadModel.from_pretrained(model_name)
    
    # Fill empty spaces and ignore them
    tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = model.config.eos_token_id

    # Cuts right if it passes the tokens, in order to preserve the request
    tokenizer.truncation_side = 'right'

    # Put the model in evaluation mode
    model.eval()
   
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    result_table = {}
         
    for mode in ["zero", "one", "few"]:
        print(f"\n> {model_name.upper()} {mode.upper()}-SHOT")
        predictions, true_labels = [], []
        
        start_time = time.time()
        start_mem = get_memory_usage()

        for example in tqdm(test_ds, desc=f"Evaluating {mode}-shot"):
                prompt = create_prompt(example, shot_type=mode, one_shot_ex=one_shot_example, few_shot_exs=few_shot_examples)
                inputs = tokenizer(prompt, return_tensors = "pt", truncation = True, max_length = 1024)
                inputs = inputs.to(device)

                # Disable gradient calculation because we don't have to update the weights
                with torch.no_grad():
                   output_sequences = model.generate(
                   input_ids=inputs['input_ids'],
                   attention_mask=inputs['attention_mask'],
                   max_new_tokens=10,
                   pad_token_id=tokenizer.eos_token_id,
                   do_sample=False, # Disable sampling
                   temperature=1.0
                )

                generated_text = tokenizer.decode(output_sequences[0], skip_special_tokens=True)
                
                prompt_decoded = tokenizer.decode(inputs['input_ids'][0], skip_special_tokens=True)
                answer_part = generated_text[len(prompt_decoded):].strip()

                predicted_label = "Unknown" 
        
                found_labels = []
                # Check if the labels are present in the model answers
                for label in label_list:
                     if label.lower() in answer_part.lower():
                         found_labels.append(label)
        
                if found_labels:
                    # If it finds more than one label, it takes the longest one (it prefers "Sales and Pre-Sales" to "Sales")
                    predicted_label = max(found_labels, key=len)
        
                predictions.append(predicted_label)
                true_labels.append(example['queue'])

        # Result
        end_time = time.time()
        total_time = end_time - start_time
        accuracy = accuracy_score(true_labels, predictions)
        f1 = f1_score(true_labels, predictions, average='weighted', zero_division=0)
        precision = precision_score(true_labels, predictions, average='weighted', zero_division=0)
        recall = recall_score(true_labels, predictions, average='weighted', zero_division=0)

        # Total memory
        if device == "cuda":
            # Memory used by GPU 
            total_mem = torch.cuda.max_memory_allocated() / (1024 * 1024)
            torch.cuda.reset_peak_memory_stats() # Reset
        else:
            # Memory used by RAM
            total_mem = get_memory_usage()

        # Record performance
        result_table[mode] = {
            "accuracy": accuracy, 
            "f1": f1, 
            "precision": precision, 
            "recall": recall,
            "time": total_time, 
            "memory": total_mem
        }
        
        # Print detailed classification report for this mode
        print(f"\n{mode.upper()}-SHOT Classification Report:")
        print(classification_report(true_labels, predictions, zero_division=0))

    return result_table

def main():
    # Data loading
    print("Upload data")
    train_ds, val_ds, test_ds, label_list, label2id, id2label = load_and_prepare_data()
    
    # Load balanced dataset for comparison
    print("\n> Loading balanced dataset for comparison...")
    test_ds_balanced = balance_dataset_hybrid(test_ds)

    print("\n> Pre-extracting examples for One-Shot and Few-Shot")

    # 1 random example for One-Shot
    random_idx = random.randint(0, len(train_ds) - 1)
    one_shot_example = train_ds[random_idx]
    
    # 5 examples for Few-Shot, one per categories
    few_shot_examples = []
    target_categories = ["Technical Support", "Customer Service", "Billing and Payments", "Sales and Pre-Sales", "General Inquiry"]
    
    for cat in target_categories:
        for email in train_ds:
            if email['queue'] == cat:
                few_shot_examples.append(email)
                break
        
    print("> Extraction complete!\n")

    # Evaluate GPT-2
    print("\n" + "="*80)
    print("EVALUATING GPT-2 FROZEN MODEL (RAW DATASET)")
    print("="*80)
    gpt2_results_raw = evaluate_model("gpt2", test_ds, label_list, one_shot_example, few_shot_examples)
    
    print("\n" + "="*80)
    print("EVALUATING GPT-2 FROZEN MODEL (BALANCED DATASET)")
    print("="*80)
    gpt2_results_balanced = evaluate_model("gpt2", test_ds_balanced, label_list, one_shot_example, few_shot_examples)
    
    # Evaluate DistilGPT-2
    print("\n" + "="*80)
    print("EVALUATING DISTILGPT-2 FROZEN MODEL (RAW DATASET)")
    print("="*80)
    distilgpt_results_raw = evaluate_model("distilgpt2", test_ds, label_list, one_shot_example, few_shot_examples)
    
    print("\n" + "="*80)
    print("EVALUATING DISTILGPT-2 FROZEN MODEL (BALANCED DATASET)")
    print("="*80)
    distilgpt_results_balanced = evaluate_model("distilgpt2", test_ds_balanced, label_list, one_shot_example, few_shot_examples)
    
    # Print GPT-2 Results (Raw)
    print("\n\n FINAL RESULTS (GPT-2 Frozen - Raw Dataset)")
    print("\n" + "="*100)
    print(f"{'Mode':<10} | {'Accuracy':<12} | {'F1 Score':<12} | {'Precision':<12} | {'Recall':<12} | {'Time (s)':<10} | {'Memory (MB)':<12}")
    print("="*100)
    for m, mtr in gpt2_results_raw.items():
        print(f"{m:<10} | {mtr['accuracy']:<12.4f} | {mtr['f1']:<12.4f} | {mtr['precision']:<12.4f} | {mtr['recall']:<12.4f} | {mtr['time']:<10.2f} | {mtr['memory']:<12.2f}")
    print("="*100)
    
    # Print GPT-2 Results (Balanced)
    print("\n\n FINAL RESULTS (GPT-2 Frozen - Balanced Dataset)")
    print("\n" + "="*100)
    print(f"{'Mode':<10} | {'Accuracy':<12} | {'F1 Score':<12} | {'Precision':<12} | {'Recall':<12} | {'Time (s)':<10} | {'Memory (MB)':<12}")
    print("="*100)
    for m, mtr in gpt2_results_balanced.items():
        print(f"{m:<10} | {mtr['accuracy']:<12.4f} | {mtr['f1']:<12.4f} | {mtr['precision']:<12.4f} | {mtr['recall']:<12.4f} | {mtr['time']:<10.2f} | {mtr['memory']:<12.2f}")
    print("="*100)
    
    # Print DistilGPT-2 Results (Raw)
    print("\n\n FINAL RESULTS (DistilGPT-2 Frozen - Raw Dataset)")
    print("\n" + "="*100)
    print(f"{'Mode':<10} | {'Accuracy':<12} | {'F1 Score':<12} | {'Precision':<12} | {'Recall':<12} | {'Time (s)':<10} | {'Memory (MB)':<12}")
    print("="*100)
    for m, mtr in distilgpt_results_raw.items():
        print(f"{m:<10} | {mtr['accuracy']:<12.4f} | {mtr['f1']:<12.4f} | {mtr['precision']:<12.4f} | {mtr['recall']:<12.4f} | {mtr['time']:<10.2f} | {mtr['memory']:<12.2f}")
    print("="*100)
    
    # Print DistilGPT-2 Results (Balanced)
    print("\n\n FINAL RESULTS (DistilGPT-2 Frozen - Balanced Dataset)")
    print("\n" + "="*100)
    print(f"{'Mode':<10} | {'Accuracy':<12} | {'F1 Score':<12} | {'Precision':<12} | {'Recall':<12} | {'Time (s)':<10} | {'Memory (MB)':<12}")
    print("="*100)
    for m, mtr in distilgpt_results_balanced.items():
        print(f"{m:<10} | {mtr['accuracy']:<12.4f} | {mtr['f1']:<12.4f} | {mtr['precision']:<12.4f} | {mtr['recall']:<12.4f} | {mtr['time']:<10.2f} | {mtr['memory']:<12.2f}")
    print("="*100)
    
    # Generate visualizations
    print("\n> Generating visualizations...")
    
    # Model comparison per shot type
    plot_frozen_gpt_shots(gpt2_results_raw, "GPT-2 (Raw)")
    plot_frozen_gpt_shots(gpt2_results_balanced, "GPT-2 (Balanced)")
    plot_frozen_gpt_shots(distilgpt_results_raw, "DistilGPT-2 (Raw)")
    plot_frozen_gpt_shots(distilgpt_results_balanced, "DistilGPT-2 (Balanced)")
    
    # Model to model comparison
    plot_frozen_model_comparison(gpt2_results_raw, distilgpt_results_raw)
    
    # Dataset comparison for both models
    plot_dataset_comparison(gpt2_results_raw, gpt2_results_balanced, "GPT-2")
    plot_dataset_comparison(distilgpt_results_raw, distilgpt_results_balanced, "DistilGPT-2")


if __name__ == "__main__":
    main()
