import os, sys
import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel
from peft import get_peft_model, LoraConfig, TaskType
import time

# Load custom library
if '__file__' in globals():
    base_path = os.path.dirname(__file__)
else:
    base_path = os.getcwd() # Use current directory in Jupyter

sys.path.append(os.path.abspath(os.path.join(base_path, '..')))
from lib.datapreparation import load_and_prepare_data


if torch.cuda.is_available():
    DEVICE = "cuda"
    print(f"GPU Detected: {torch.cuda.get_device_name(0)}")
    print(f"Memory Usage: {torch.cuda.memory_allocated(0)/1024**3:.2f} GB")
else:
    print("No GPU detected")
    DEVICE = "cpu"

MAX_LENGTH = 512
BATCH_SIZE = 4

# Training iterations (low for testing, higher for better performance)
EPOCHS = 1

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

# Data Loader (Same Logic as Lab 3 DataLoaderLite)
# # Instead of a continuous stream of Shakespeare text, yields batches of (Instruction + Email + Label).
class EmailDataLoader:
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
        if self.current_position + self.batch_size > len(self.dataset):
            self.current_position = 0
        
        batch_indices = self.indices[self.current_position : self.current_position + self.batch_size]
        self.current_position += self.batch_size
        
        batch_inputs = []
        batch_masks = []
        batch_labels = []
        
        for idx in batch_indices:
            item = self.dataset[idx]
            
            # Define the static prompt
            # "Class:" as a strong separator to distinguish from email signatures
            instruction_part = (
                f"Instruction: Classify this email into exactly one of the following categories: "
                f"Technical Support, Customer Service, Billing and Payments, Sales and Pre-Sales, General Inquiry.\n\n"
                f"Subject: {item['subject']}\n"
                f"Body: "
            )
            # The prediction part
            label_part = f"\n\nClass: {item['queue']}" + self.tokenizer.eos_token
            
            # Tokenize parts separately
            instruction_ids = self.tokenizer.encode(instruction_part, add_special_tokens=False)
            label_ids = self.tokenizer.encode(label_part, add_special_tokens=False)
            body_ids = self.tokenizer.encode(item['body'], add_special_tokens=False)
            
            # Reserve space for instruction, label, and potential overhead
            max_body_len = self.max_length - len(instruction_ids) - len(label_ids)
            
            # If prompt + label is already too big, truncate the body completely
            if max_body_len <= 0:
                max_body_len = 0
            
            # Truncate body tokens
            truncated_body_ids = body_ids[:max_body_len]
            
            # Final input sequence: Format: [Instruction] + [Truncated Body] + [Label]
            input_ids = instruction_ids + truncated_body_ids + label_ids
            input_tensor = torch.tensor(input_ids, dtype=torch.long)
            
            # Create masking and padding: need to pad manually since tensor was built manually
            pad_len = self.max_length - len(input_ids)
            
            if pad_len > 0:
                # Pad with EOS token (GPT-2 standard)
                padding = torch.tensor([self.tokenizer.eos_token_id] * pad_len, dtype=torch.long)
                input_tensor = torch.cat([input_tensor, padding])
                attention_mask = torch.cat([torch.ones(len(input_ids), dtype=torch.long), torch.zeros(pad_len, dtype=torch.long)])
            else:
                # safety check
                input_tensor = input_tensor[:self.max_length]
                attention_mask = torch.ones(self.max_length, dtype=torch.long)

            # Create Labels (mask out the Instruction and Body, keep only the Label)
            labels = input_tensor.clone()
            
            # Determine where the Label starts (Length of instruction + truncated body)
            label_start_idx = len(instruction_ids) + len(truncated_body_ids)
            
            # Mask everything before the label
            labels[:label_start_idx] = -100 
            
            # Mask padding
            labels[attention_mask == 0] = -100 
            
            batch_inputs.append(input_tensor)
            batch_masks.append(attention_mask)
            batch_labels.append(labels)
            
        return torch.stack(batch_inputs), torch.stack(batch_masks), torch.stack(batch_labels)

# Data loadind phase
print("> Loading data...")
train_ds, val_ds, test_ds, label_list, label2id, id2label = load_and_prepare_data()

# Initialize Tokenizer (Using Hugging Face tokenizer to handle padding easily)
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token # GPT-2 has no pad token by default
tokenizer.truncation_side = "right"

# Initialize custom DataLoader
train_loader = EmailDataLoader(train_ds, tokenizer, BATCH_SIZE, MAX_LENGTH)
test_loader = EmailDataLoader(test_ds, tokenizer, BATCH_SIZE, MAX_LENGTH)
val_loader = EmailDataLoader(val_ds, tokenizer, BATCH_SIZE, MAX_LENGTH)

# LoRA (Low-Rank Adaptation) setup
print(f"> Loading gpt2 with LoRA configuration...")

# Load base model
model = GPT2LMHeadModel.from_pretrained("gpt2")
model.config.pad_token_id = model.config.eos_token_id

# Apply LoRA (Parameter-Efficient Fine-Tuning) 
# We target the attention projection layers (c_attn) as seen in Lab 2 analysis
peft_config = LoraConfig(
    task_type = TaskType.CAUSAL_LM, 
    inference_mode = False, 
    r = 8, # Rank of the low-rank decomposition (smaller r means fewer trainable parameters)
    lora_alpha = 32,
    lora_dropout = 0.1,
    target_modules = ["c_attn"]
)

model = get_peft_model(model, peft_config)
model.print_trainable_parameters()
model.to(DEVICE)

# Training loop (Reusing Lab 3 | train_gpt2_step4.py logic)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

print("\n> Starting Training...")
model.train()
num_batches = len(train_loader)
best_val_loss = float('inf')

for epoch in range(EPOCHS):
    print(f"> Epoch {epoch+1}/{EPOCHS}")
    
    for i in range(num_batches):
        t0 = time.time()
        
        # Get batch from custom loader
        x, mask, labels = train_loader.next_batch()
        x, mask, labels = x.to(DEVICE), mask.to(DEVICE), labels.to(DEVICE)
        
        # Forward Pass
        optimizer.zero_grad()
        outputs = model(input_ids = x, attention_mask = mask, labels = labels)
        loss = outputs.loss
        
        # Backward Pass (Standard PyTorch)
        loss.backward()
        optimizer.step()
        
        t1 = time.time()
        
        # Logging (taken from Lab 3)
        if i % 10 == 0:
            print(f"\tstep {i:4d}, loss {loss.item():.4f}, time {t1-t0:.2f}s")


    print("> Running Validation...")
    model.eval() # Turn off dropout for consistent evaluation
    val_loss_accum = 0
    num_val_batches = len(val_loader)
    
    with torch.no_grad():
        for _ in range(num_val_batches):
            v_x, v_mask, v_labels = val_loader.next_batch()
            v_x, v_mask, v_labels = v_x.to(DEVICE), v_mask.to(DEVICE), v_labels.to(DEVICE)
            
            # Forward pass only
            v_outputs = model(input_ids = v_x, attention_mask = v_mask, labels = v_labels)
            val_loss_accum += v_outputs.loss.item()
    
    avg_val_loss = val_loss_accum / num_val_batches
    print(f"> Epoch {epoch+1} Completed | Validation Loss: {avg_val_loss:.4f}")


print("\n> Training Completed. Starting Evaluation on Test Set...")
model.eval()

correct = 0
total = 0
limit_eval = 200

# Manual evaluation loop
with torch.no_grad():
    for i in range(min(len(test_ds), limit_eval)): 
        item = test_ds[i]
        
        # Prepare prompt (without the answer)
        prompt_text = (
            f"Instruction: Classify this email into exactly one of the following categories: "
            f"Technical Support, Customer Service, Billing and Payments, Sales and Pre-Sales, General Inquiry.\n\n"
            f"Subject: {item['subject']}\n"
            f"Body: {item['body']}\n\n"
            f"Class:"
        )
        
        inputs = tokenizer(prompt_text, return_tensors = "pt", truncation = True, max_length = MAX_LENGTH - 20).to(DEVICE)

        # Generate only a few tokens just to get the department name
        outputs = model.generate(
            **inputs, 
            max_new_tokens = 10, 
            pad_token_id = tokenizer.eos_token_id,
            eos_token_id = tokenizer.eos_token_id,
            repetition_penalty = 1,
            num_return_sequences = 1
        )
        
        # Decode output
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens = True)
        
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
print(f"> Final Accuracy (Fine-Tuned GPT-2): {accuracy:.2%}")