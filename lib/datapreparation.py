# datapreparation.py
import torch
from datasets import load_dataset, concatenate_datasets
from collections import Counter
import numpy as np

RANDOM_SEED = 42

def load_and_prepare_data():
    # Load dataset
    dataset = load_dataset("Tobi-Bueck/customer-support-tickets")
    ds = dataset["train"]
    
    
    # Filtering only English tickets
    ds = ds.filter(lambda ex: ex["language"] == "en")

    
    # Select target departments given by the assignment
    target_queues = [
        "Technical Support",
        "Customer Service",
        "Billing and Payments",
        "Sales and Pre-Sales",
        "General Inquiry"
    ]
    ds = ds.filter(lambda ex: ex["queue"] in target_queues)
    

    # Balacing dataset 
    classCounts = Counter(ds["queue"])
    maxSize = max(classCounts.values())

    balanced = []
    for queue in classCounts:
        sub = ds.filter(lambda ex: ex["queue"] == queue)
        
        n_repeats = maxSize // len(sub)
        remainder = maxSize % len(sub)

        shards = [sub] * n_repeats

        if remainder > 0:
            shards.append(sub.select(range(remainder)))

        balanced.append(concatenate_datasets(shards))

    ds = concatenate_datasets(balanced)
    

    # Shuffle and split train/val/test
    ds = ds.shuffle(seed = RANDOM_SEED)
    train_test = ds.train_test_split(test_size = 0.2, seed = RANDOM_SEED)
    test_valid = train_test["test"].train_test_split(test_size = 0.5, seed = RANDOM_SEED)
    
    train_ds = train_test["train"]
    val_ds = test_valid["train"]
    test_ds = test_valid["test"]
    
    
    # Label mapping
    label_list = sorted(list(set(train_ds["queue"])))
    label2id = {lab: i for i, lab in enumerate(label_list)}
    id2label = {i: lab for lab, i in label2id.items()}
    
    print("Label distribution (train):")
    print(Counter(train_ds["queue"]))
    
    return train_ds, val_ds, test_ds, label_list, label2id, id2label