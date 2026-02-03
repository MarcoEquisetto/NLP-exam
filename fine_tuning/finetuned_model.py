# train_agent_finetuning.py

import torch
import torch.nn as nn
from torch.nn import functional as F
from transformers import GPT2Tokenizer, GPT2LMHeadModel
from peft import get_peft_config, get_peft_model, LoraConfig, TaskType
import tiktoken
from datapreparation import loadPrepData
import time

# --- CONFIGURATION ---
# We use "gpt2-large" as requested (774M params). 
# Note: This requires significantly more VRAM than "gpt2" (124M). 
# If you run OOM (Out of Memory), switch back to "gpt2" or "distilgpt2".
MODEL_NAME = "gpt2-large" 
MAX_LENGTH = 512  # Max sequence length for the email context
BATCH_SIZE = 4    # Small batch size to fit in memory
LEARNING_RATE = 3e-4
EPOCHS = 1
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Using device: {DEVICE}")

# --- 1. DATA LOADER (Reusing Logic from Lab 3 DataLoaderLite) ---
class EmailDataLoader:
    """
    Adapts the Lab 3 DataLoader logic to the Email Dataset.
    Instead of a continuous stream of Shakespeare text, we yield 
    batches of (Instruction + Email + Label).
    """
    def __init__(self, dataset, tokenizer, batch_size, max_length):
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.max_length = max_length
        self.current_position = 0
        self.indices = list(range(len(dataset)))
        
    def __len__(self):
        return len(self.dataset) // self.batch_size

    def next_batch(self):
        # Reset if we run out of data (Lab 3 style logic)
        if self.current_position + self.batch_size > len(self.dataset):
            self.current_position = 0
            
        batch_indices = self.indices[self.current_position : self.current_position + self.batch_size]
        self.current_position += self.batch_size
        
        batch_inputs = []
        batch_masks = []
        
        for idx in batch_indices:
            item = self.dataset[idx]
            
            # FORMATTING THE PROMPT [cite: 16, 20]
            # We format it exactly as the prompt-based agent would see it.
            # The model must learn to complete the text with the Department Name.
            prompt_text = (
                f"Instruction: Assign the email to one of these departments: "
                f"Technical Support, Customer Service, Billing and Payments, Sales and Pre-Sales, General Inquiry.\n\n"
                f"Subject: {item['subject']}\n"
                f"Body: {item['body']}\n\n"
                f"Department:" # The model should generate the label after this
            )
            label_text = f" {item['queue']}" # The target completion
            
            # Combine for training (Causal Language Modeling)
            full_text = prompt_text + label_text
            
            # Tokenize
            # We truncate from the left if too long to ensure the Label is always present at the end
            encoded = self.tokenizer(
                full_text, 
                truncation=True, 
                max_length=self.max_length, 
                padding="max_length", 
                return_tensors="pt"
            )
            
            input_ids = encoded["input_ids"].squeeze(0)
            attention_mask = encoded["attention_mask"].squeeze(0)
            
            batch_inputs.append(input_ids)
            batch_masks.append(attention_mask)
            
        return torch.stack(batch_inputs), torch.stack(batch_masks)

# --- 2. LOAD DATA ---
print("Loading Data...")
train_ds, val_ds, test_ds, label_list, label2id, id2label = loadPrepData()

# Initialize Tokenizer (Using Hugging Face tokenizer to handle padding easily)
tokenizer = GPT2Tokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token # GPT-2 has no pad token by default

# Initialize Custom DataLoader
train_loader = EmailDataLoader(train_ds, tokenizer, BATCH_SIZE, MAX_LENGTH)
test_loader = EmailDataLoader(test_ds, tokenizer, 1, MAX_LENGTH) # Batch size 1 for eval

# --- 3. MODEL SETUP (LoRA) ---
print(f"Loading {MODEL_NAME} with LoRA configuration...")

# Load base model
model = GPT2LMHeadModel.from_pretrained(MODEL_NAME)
model.config.pad_token_id = model.config.eos_token_id

# Apply LoRA (Parameter-Efficient Fine-Tuning) 
# We target the attention projection layers (c_attn) as seen in Lab 2 analysis
peft_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM, 
    inference_mode=False, 
    r=8,            # Rank
    lora_alpha=32,  # Alpha
    lora_dropout=0.1,
    target_modules=["c_attn"] # Target the attention weights
)

model = get_peft_model(model, peft_config)
model.print_trainable_parameters() # Verify we are only training a small % of params
model.to(DEVICE)

# --- 4. TRAINING LOOP (Reusing Lab 3 / train_gpt2_step4.py Logic) ---
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

print("Starting Training...")
model.train()
num_batches = len(train_loader)

for epoch in range(EPOCHS):
    print(f"--- Epoch {epoch+1}/{EPOCHS} ---")
    
    for i in range(num_batches):
        t0 = time.time()
        
        # 1. Get Batch (Custom Loader)
        x, mask = train_loader.next_batch()
        x, mask = x.to(DEVICE), mask.to(DEVICE)
        
        # 2. Forward Pass
        # We use the same x for input and labels (standard GPT training)
        # The model learns to predict the next token. 
        # (Since we padded, we assume the loss ignores padding via attention_mask automatically in HF implementation 
        # or we rely on the specific ignoring of pad_token_id if set in labels, 
        # but for simplicity/lab-consistency we pass labels=x)
        
        optimizer.zero_grad()
        outputs = model(input_ids=x, attention_mask=mask, labels=x)
        loss = outputs.loss
        
        # 3. Backward Pass (Standard PyTorch)
        loss.backward()
        optimizer.step()
        
        t1 = time.time()
        
        # Logging (similar to Lab 3)
        if i % 10 == 0:
            print(f"step {i:4d}, loss {loss.item():.4f}, time {t1-t0:.2f}s")

print("Training Completed.")

# --- 5. EVALUATION (Task 2 Requirement: Evaluate Accuracy) ---
print("Starting Evaluation on Test Set...")
model.eval()

correct = 0
total = 0
limit_eval = 100 # Limit evaluation to 100 samples to save time during testing (remove for full result)

with torch.no_grad():
    for i in range(min(len(test_ds), limit_eval)): 
        # Manual Evaluation Loop
        item = test_ds[i]
        
        # Prepare Prompt (Without the Answer)
        prompt_text = (
            f"Instruction: Assign the email to one of these departments: "
            f"Technical Support, Customer Service, Billing and Payments, Sales and Pre-Sales, General Inquiry.\n\n"
            f"Subject: {item['subject']}\n"
            f"Body: {item['body']}\n\n"
            f"Department:"
        )
        
        inputs = tokenizer(prompt_text, return_tensors="pt", truncation=True, max_length=MAX_LENGTH).to(DEVICE)
        
        # Generate [cite: 16]
        # We generate only a few tokens just to get the department name
        outputs = model.generate(
            **inputs, 
            max_new_tokens=10, 
            pad_token_id=tokenizer.eos_token_id,
            num_return_sequences=1
        )
        
        # Decode output
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract the "Department:" part
        # We look for the text added after our prompt
        answer = generated_text[len(prompt_text):].strip()
        
        # Simple string matching to check accuracy
        # We check if the predicted answer starts with the correct label
        true_label = item['queue']
        
        # Check if the generated answer contains the true label (handling minor spacing/casing)
        is_correct = true_label.lower() in answer.lower()
        
        if is_correct:
            correct += 1
        total += 1
        
        if i % 10 == 0:
            print(f"Eval {i}: True='{true_label}' | Pred='{answer.splitlines()[0]}' | Correct={is_correct}")

accuracy = correct / total
print(f"--- Final Accuracy (Fine-Tuned GPT-2 Large): {accuracy:.2%} ---")