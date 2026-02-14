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