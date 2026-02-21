import torch
from datasets import load_dataset, concatenate_datasets
from collections import Counter
import numpy as np

RANDOM_SEED = 42

def load_and_prepare_data(target_per_label=3000):
    print(f"> Upload dataset")
    dataset = load_dataset("Tobi-Bueck/customer-support-tickets")
    ds = dataset["train"].filter(lambda ex: ex["language"] == "en")
    
    target_queues = [
        "Technical Support", 
        "Customer Service", 
        "Billing and Payments", 
        "Sales and Pre-Sales", 
        "General Inquiry"
    ]
    ds = ds.filter(lambda ex: ex["queue"] in target_queues)
    
    train_test = ds.train_test_split(test_size=0.2, seed=RANDOM_SEED)
    test_valid = train_test["test"].train_test_split(test_size=0.5, seed=RANDOM_SEED)

    train_ds_raw= train_test["train"]
    val_ds = test_valid["train"]
    test_ds = test_valid["test"]

    print(f"> {target_per_label} entry per label")
    balanced_shards = []
    
    for queue in target_queues:
        sub = train_ds_raw.filter(lambda ex: ex["queue"] == queue)
        current_size = len(sub)
        
        if current_size >= target_per_label:
            # UNDERSAMPLING
            sub_balanced = sub.shuffle(seed=RANDOM_SEED).select(range(target_per_label))
        else:
            # OVERSAMPLING
            n_repeats = target_per_label // current_size
            remainder = target_per_label % current_size
            shards = [sub] * n_repeats
            if remainder > 0:
                shards.append(sub.shuffle(seed=RANDOM_SEED).select(range(remainder)))
            sub_balanced = concatenate_datasets(shards)
        
        balanced_shards.append(sub_balanced)

    # Total dataset of 15.000 entry
    train_ds = concatenate_datasets(balanced_shards).shuffle(seed=RANDOM_SEED)
    
    label_list = sorted(target_queues)
    label2id = {lab: i for i, lab in enumerate(label_list)}
    id2label = {i: lab for lab, i in label2id.items()}
    
    print(f"Final Dataset: Total={len(train_ds)} | Test Set={len(test_ds)}")
    return train_ds, val_ds, test_ds, label_list, label2id, id2label