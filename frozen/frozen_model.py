import sys
import os
import time
import psutil
import torch
import random
from transformers import GPT2Tokenizer, GPT2LMHeadModel
from tqdm import tqdm
from sklearn.metrics import accuracy_score, classification_report

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from lib.databalanced import load_and_prepare_data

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

def main():

    # Data loading
    print("Upload data")
    train_ds, val_ds, test_ds, label_list, label2id, id2label = load_and_prepare_data()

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

    # Upload the model
    model_name = "gpt2"
    
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    model = GPT2LMHeadModel.from_pretrained(model_name)
    
    #Fill empty spaces and ignore them
    tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = model.config.eos_token_id

    # Cuts left if it passes the tokens, in order to preserve the request
    tokenizer.truncation_side= 'left'

    # Put the model in evaluation mode
    model.eval()
   
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    result_table={}
         
    for mode in ["zero", "one", "few"]:
        print(f"\n> GPT-2 {mode.upper()}-SHOT")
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
                    #If it finds more than one label, it takes the longest one (it prefers "Sales and Pre-Sales" to "Sales")
                    predicted_label = max(found_labels, key=len)
        
                predictions.append(predicted_label)
                true_labels.append(example['queue'])

    
        # Result
        end_time = time.time()
        total_time = end_time - start_time
        accuracy = accuracy_score(true_labels, predictions)

        # Total memory
        if device == "cuda":
            # Memory used by GPU 
            total_mem = torch.cuda.max_memory_allocated() / (1024 * 1024)
            torch.cuda.reset_peak_memory_stats() # Reset
        else:
            # Memory used by RAM
            total_mem = get_memory_usage()

        # Record performance
        result_table[mode] = {"acc": accuracy, "time": total_time, "mem": total_mem}

    print(" FINAL RESULTS (GPT-2 Frozen)")
    print("\n" + "="*60)
    print(f"{'Mode':<10} | {'Accuracy':<10} | {'Time (s)':<10} | {'Memory (MB)':<10}")
    print("="*60)
    for m, mtr in result_table.items():
        print(f"{m:<10} | {mtr['acc']:<10.4f} | {mtr['time']:<10.2f} | {mtr['mem']:<10.2f}")
    

if __name__ == "__main__":
    main()
