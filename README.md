# Implementation of Three LLM Agents for Email Routing

[cite_start]This repository contains the source code and research findings for an automated customer email routing system, developed for the **Natural Language Processing** course (A.Y. 2025/26)[cite: 2]. [cite_start]The project evaluates the trade-offs between generative (GPT-2) and discriminative (DistilBERT) architectures using various training strategies[cite: 3].

## Project Overview
[cite_start]The system classifies customer support emails into five departmental categories using the `Tobi-Bueck/customer-support-tickets` dataset[cite: 4, 11]. [cite_start]We implemented and compared three distinct approaches to determine the most robust solution for production-ready email routing[cite: 9, 50].

## Architectures Implemented

### 1. Frozen Models (Prompt Engineering)
* [cite_start]**Models:** GPT-2 (124M parameters) and DistilGPT-2[cite: 7, 14].
* [cite_start]**Configurations:** Evaluated using Zero-Shot, One-Shot, and Few-Shot (5 examples) prompting[cite: 17, 18, 19].
* [cite_start]**Key Finding:** Standard GPT-2 peaked in the few-shot configuration, significantly outperforming DistilGPT-2 in reasoning tasks without weight updates[cite: 22, 23].

### 2. Fine-Tuning with LoRA
* [cite_start]**Method:** Low-Rank Adaptation (LoRA) was used for Parameter-Efficient Fine-Tuning[cite: 30].
* [cite_start]**Setup:** Models were fine-tuned for 3 epochs with a batch size of 4[cite: 31].
* [cite_start]**Key Finding:** GPT-2 achieved its highest accuracy (0.73) on the raw unbalanced dataset, providing a strong middle ground between frozen models and full classifiers[cite: 33, 38].

### 3. BERT-like Discriminative Classifier
* [cite_start]**Model:** `distilbert-base-uncased`[cite: 40].
* [cite_start]**Strategy:** Evaluated across Imbalanced, Oversampled, and Undersampled data[cite: 42].
* [cite_start]**Key Finding:** **This approach achieved the highest overall performance.** The oversampled configuration reached an accuracy of 0.84 and a Macro F1-score of 0.8241[cite: 45, 49, 50].

---

## Data Balancing Strategies
[cite_start]To handle class imbalances, three dataset variants were generated using `balancing.py`[cite: 11]:
* [cite_start]**Oversampled:** ~30,000 entries (evenly distributed)[cite: 11].
* [cite_start]**Undersampled:** ~1,700 entries (evenly distributed)[cite: 12].
* [cite_start]**Hybrid:** ~15,000 entries[cite: 13].

## Performance Summary

| Model | Strategy | Accuracy | Macro F1 |
| :--- | :--- | :--- | :--- |
| **DistilBERT** | Oversampled | **0.8400** | **0.8241** |
| **GPT-2** | LoRA (Unbalanced) | 0.7300 | 0.7020 |
| **GPT-2** | Frozen (Few-Shot) | 0.4581 | 0.3871 |

[cite_start][cite: 28, 38, 49]

## Repository Structure
* [cite_start]`datapreparation.py`: Handles dataset splits[cite: 11].
* [cite_start]`balancing.py`: Script for generating oversampled, undersampled, and hybrid datasets[cite: 11].
* [cite_start]`visualization.py`: Library for generating evaluation graphs and metrics[cite: 14].
* `report.tex`: Technical documentation of the implementation and results.

---
[cite_start]**Author:** Marco Equisetto (VR535007) [cite: 2]