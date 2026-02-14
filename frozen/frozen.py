import sys
import os
import time
import psutil
import torch
import numpy as np
import matplotlib.pyplot as plt
from transformers import GPT2Tokenizer, GPT2LMHeadModel
from tqdm import tqdm
from sklearn.metrics import accuracy_score, classification_report

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from lib.datapreparation import load_and_prepare_data

#Returns the current memory (in MB) used by the process
def get_memory_usage():
    process = psutil.Process(os.getpid())
    mem = ((process.memory_info().rss)/1024)/1024
    return mem

def main():

    print("Upload data")   
    train_ds, val_ds, test_ds, label_list, label2id, id2label = load_and_prepare_data()

    # Upload the model
    model_name = "gpt2"
    
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    model = GPT2LMHeadModel.from_pretrained(model_name)
    
    #Fill empty spaces and ignore them
    tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = model.config.eos_token_id

    #Mode evaluation
    model.eval()
   
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    
    def create_prompt(subject, body):
    
        clean_body = body.replace('\n', ' ').strip()
        clean_body = clean_body[:500]

        prompt = (
            "Classify the following email into one of these categories: "
            "General Inquiry,Technical Support, Customer Service, Billing and Payments, Sales and Pre-Sales.\n\n"
            f"Subject: {subject}\n"
            f"Body: {clean_body}\n\n"
            "Category:"
        )
        return prompt

    print(f"\n Classification with {model_name} ---")
    predictions = []
    true_labels = []
    
    start_time = time.time()
    start_mem = get_memory_usage()             

    for example in tqdm(test_ds, desc="Processing"):
        prompt = create_prompt(example['subject'], example['body'])
        
        inputs = tokenizer(prompt, return_tensors = "pt", truncation = True, max_length = 1024)
        inputs = inputs.to(device)

        with torch.no_grad():
            output_sequences = model.generate(
                input_ids=inputs['input_ids'],
                attention_mask=inputs['attention_mask'],
                max_new_tokens=10,
                pad_token_id=tokenizer.eos_token_id,
                do_sample=False,
                temperature=1.0
            )

        generated_text = tokenizer.decode(output_sequences[0], skip_special_tokens=True)
        answer_part = generated_text[len(prompt):].strip()

        predicted_label = "Unknown" 
        
        found_labels = []
        for label in label_list:
            if label.lower() in answer_part.lower():
                found_labels.append(label)
        
        if found_labels:
            #If it finds more than one label, it takes the longest one (it prefers "Sales and Pre-Sales" to "Sales")
            predicted_label = max(found_labels, key=len)
        
        predictions.append(predicted_label)
        true_labels.append(example['queue'])

    
    # result
    end_time = time.time()
    end_mem = get_memory_usage()

    total_time = end_time - start_time
    mem_increment = end_mem - start_mem
    accuracy = accuracy_score(true_labels, predictions)


    print("\n" + "="*60)
    print(" FINAL RESULTS (GPT-2 Frozen)")
    print("="*60)
    print(f"Accuracy:           {accuracy:.4f}")
    print(f"Total time:       {total_time:.2f} sec")
    print(f"Time for email:    {total_time/len(test_ds):.4f} sec")
    print(f"Used memory: {end_mem:.2f} MB (Delta: {mem_increment:+.2f} MB)")
    

    # ACCURACY CHART

    accuracy_history=[]
    correct=0
    #Total number of processed emails
    total_emails = len(true_labels) 

    for i in range(total_emails):
        
        true_val = true_labels[i]
        pred_val = predictions[i]
        
        if true_val == pred_val:
            correct += 1
        
        #Current average
        current_average = correct / (i + 1)
        accuracy_history.append(current_average)

    
    filename = "accuracy_chart.png"
    plt.figure(figsize=(10, 6)) 
    
    #Blu line
    plt.plot(accuracy_history, label='Accuracy Chart', color='blue')
    
    #Red line for the final average
    plt.axhline(y=accuracy, color='red', linestyle='--', label=f'Final Average ({accuracy:.2f})')
    
    plt.title('Accuracy Chart')
    plt.xlabel('Email Number')
    plt.ylabel('Accuracy')
    plt.legend()       
    plt.grid(True) 
    
    # Save the file
    plt.savefig(filename)
    print(f"Chart saved as image: {filename}")

if __name__ == "__main__":
    main()