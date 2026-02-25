# Implementation of Three LLM Agents for Email Routing

This repository contains the source code and research findings for an automated customer email routing system, developed for the **Natural Language Processing** course (A.Y. 2025/26). The project evaluates the trade-offs between generative (GPT-2) and discriminative (DistilBERT) architectures using various training strategies.

## Project Overview
The system classifies customer support emails into five departmental categories using the `Tobi-Bueck/customer-support-tickets` dataset. We implemented and compared three distinct approaches to determine the most robust solution for production-ready email routing.

## Architectures Implemented

### 1. Frozen Models (Prompt Engineering)
* **Models:** GPT-2 (124M parameters) and DistilGPT-2.
* **Configurations:** Evaluated using Zero-Shot, One-Shot, and Few-Shot (5 examples) prompting.
* **Key Finding:** Standard GPT-2 peaked in the few-shot configuration, significantly outperforming DistilGPT-2 in reasoning tasks without weight updates.

### 2. Fine-Tuning with LoRA
* **Method:** Low-Rank Adaptation (LoRA) was used for Parameter-Efficient Fine-Tuning.
* **Setup:** Models were fine-tuned for 3 epochs with a batch size of 4.
* **Key Finding:** GPT-2 achieved its highest accuracy (0.73) on the raw unbalanced dataset, providing a strong middle ground between frozen models and full classifiers.

### 3. BERT-like Discriminative Classifier
* **Model:** `distilbert-base-uncased`.
* **Strategy:** Evaluated across Imbalanced, Oversampled, and Undersampled data.
* **Key Finding:** **This approach achieved the highest overall performance.** The oversampled configuration reached an accuracy of 0.84 and a Macro F1-score of 0.8241.

---

## Data Balancing Strategies
To handle class imbalances, three dataset variants were generated using `balancing.py`:
* **Oversampled:** ~30,000 entries (evenly distributed).
* **Undersampled:** ~1,700 entries (evenly distributed).
* **Hybrid:** ~15,000 entries.

## Performance Summary

| Model | Strategy | Accuracy | Macro F1 |
| :--- | :--- | :--- | :--- |
| **DistilBERT** | Oversampled | **0.8400** | **0.8241** |
| **GPT-2** | LoRA (Unbalanced) | 0.7300 | 0.7020 |
| **GPT-2** | Frozen (Few-Shot) | 0.4581 | 0.3871 |


## Repository Structure
* `datapreparation.py`: Handles dataset splits.
* `balancing.py`: Script for generating oversampled, undersampled, and hybrid datasets.
* `visualization.py`: Library for generating evaluation graphs and metrics.
* `report.tex`: Technical documentation of the implementation and results.

---
**Author:** Marco Equisetto (VR535007)