import torch
import numpy as np
from datasets import concatenate_datasets
from collections import Counter

RANDOM_SEED = 42

def oversample_dataset(ds, seed=RANDOM_SEED):
    print("\n> Performing oversampling to balance classes...")
    classCounts = Counter(ds["queue"])
    maxSize = max(classCounts.values())
    balanced = []
    
    for queue in classCounts:
        sub = ds.filter(lambda ex: ex["queue"] == queue)
        n_repeats = maxSize // len(sub)
        remainder = maxSize % len(sub)
        
        shards = [sub] * n_repeats
        if remainder > 0:
            shards.append(sub.shuffle(seed=seed).select(range(remainder)))
            
        balanced.append(concatenate_datasets(shards))
        
    return concatenate_datasets(balanced).shuffle(seed=seed)


def undersample_dataset(ds, seed=RANDOM_SEED):
    print("\n> Performing undersampling to balance classes...")
    classCounts = Counter(ds["queue"])
    minSize = min(classCounts.values())
    balanced = []
    
    for queue in classCounts:
        sub = ds.filter(lambda ex: ex["queue"] == queue)
        balanced.append(sub.shuffle(seed=seed).select(range(minSize)))
        
    return concatenate_datasets(balanced).shuffle(seed=seed)


def balance_dataset_hybrid(ds, target_size=15000, seed=RANDOM_SEED):
    """
    Balances dataset by combining over and undersampling to reach approximately target_size total samples.
    Each class will have target_size/num_classes samples.
    """
    print(f"\n> Performing hybrid balancing (over+under) to ~{target_size} total samples...")
    classCounts = Counter(ds["queue"])
    num_classes = len(classCounts)
    samples_per_class = target_size // num_classes
    
    print(f"  > Target: {samples_per_class} samples per class ({num_classes} classes)")
    
    balanced = []
    for queue in classCounts:
        sub = ds.filter(lambda ex: ex["queue"] == queue)
        current_size = len(sub)
        
        if current_size < samples_per_class:
            # Oversample this class
            n_repeats = samples_per_class // current_size
            remainder = samples_per_class % current_size
            shards = [sub] * n_repeats
            if remainder > 0:
                shards.append(sub.shuffle(seed=seed).select(range(remainder)))
            balanced_sub = concatenate_datasets(shards)
        else:
            # Undersample this class
            balanced_sub = sub.shuffle(seed=seed).select(range(samples_per_class))
        
        balanced.append(balanced_sub)
        print(f"  > {queue}: {len(balanced_sub)} samples")
    
    result = concatenate_datasets(balanced).shuffle(seed=seed)
    print(f"  > Total balanced dataset size: {len(result)}")
    return result