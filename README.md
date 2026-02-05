# NLP 2025-26 - Exam: LLM Project

This project, part of the Natural Language Processing course at the University of Verona , aims to develop three distinct types of Large Language Model (LLM) agents. These agents are designed to automatically route incoming customer support emails to the correct department based on message content.

## Routing Agents
The project involves implementing and comparing three different architectural approaches using Python and PyTorch:

1. Prompting with Frozen GPT-2: * Uses a pretrained gpt2 or distilgpt2 model without weight updates.
Relies on instruction-style prompts to output department names.

2. Fine-tuned GPT-2 (PEFT/LoRA): * Uses gpt2 or distilgpt2 with Parameter-Efficient Fine-Tuning (LoRA).
Trained on a specific dataset of company emails.

3. BERT-like Discriminative Classifier: * Uses distilbert-base-uncased fine-tuned for text classification.
Outputs a probability distribution over labels to select the most likely department.