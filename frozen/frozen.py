import sys
import os
import time
import psutil
import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel
from tqdm import tqdm
from sklearn.metrics import accuracy_score, classification_report

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from lib.datapreparation import load_and_prepare_data

def main():

    process = psutil.Process(os.getpid())
    print("Upload data")
    
    train_ds, val_ds, test_ds, label_list, label2id, id2label = load_and_prepare_data()

    # Upload the model
    model_name = "gpt2"
    
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    model = GPT2LMHeadModel.from_pretrained(model_name)
    
    tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = model.config.eos_token_id

    model.eval()
   
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    print(f"Dispositivo in uso: {device}")
    
    def create_prompt(subject, body):
    
        body_short = body[:200].replace('\n', ' ')
        
        prompt = (
            f"Instruction: Assign the email to one of these departments: "
            f"Technical Support, General Inquiry, Customer Service, Billing and Payments, Sales and Pre-Sales.\n\n"
            f"Subject: {subject}\n"
            f"Body: {body_short}\n\n"
            f"Department:"
        )
        return prompt

    print(f"\n Classification with {model_name} ---")
    predictions = []
    true_labels = []
    
    dataset_to_eval = test_ds              

    print(f"Sto analizzando {len(dataset_to_eval)} email...")

    for example in tqdm(dataset_to_eval, desc="Classificando"):
        prompt = create_prompt(example['subject'], example['body'])
        
        inputs = tokenizer(prompt, return_tensors = "pt", truncation = True, max_length = 1024)
        inputs = inputs.to(device)

        with torch.no_grad():
            output_sequences = model.generate(
                input_ids=inputs['input_ids'],
                attention_mask=inputs['attention_mask'],
                max_new_tokens=5, # pochi token per velocizzare
                pad_token_id=tokenizer.eos_token_id,
                do_sample=False 
            )

        generated_text = tokenizer.decode(output_sequences[0], skip_special_tokens=True)
        answer_part = generated_text.replace(prompt, "").strip()

        predicted_label = "Unknown"
        for label in label_list:
            if label.lower() in answer_part.lower():
                predicted_label = label
                break
        
        predictions.append(predicted_label)
        true_labels.append(example['queue'])

    # result
    print("\n Final result ---")
    acc = accuracy_score(true_labels, predictions)
    print(f"Accuracy ({model_name} Frozen): {acc:.4f}")
    
    print("\nReport:")
    print(classification_report(true_labels, predictions, zero_division=0))

if __name__ == "__main__":
    main()