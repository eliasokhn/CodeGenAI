---
base_model: Qwen/Qwen2.5-Coder-1.5B-Instruct
library_name: peft
pipeline_tag: text-generation
tags:
- peft
- lora
- code
---

# CodeGenAI Python adapter

This folder contains the LoRA adapter and tokenizer used by CodeGenAI Studio. Load the adapter on [Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct) at revision 2e1fd397ee46e1388853d2af2c993145b0f1098a. The Windows launcher handles this automatically.

The [training project](https://github.com/eliasokhn/CodeGenAI) used supervised fine-tuning with 4-bit QLoRA. The rank-16 adapter targets query and value projections with alpha 32 and dropout 0.05. Training updated 2,179,072 parameters over three epochs. The trainer selected step 1,700 from 1,860 steps by validation loss.

The 5,000-example KodCode experiment retained 4,959 training examples and 299 validation examples after the 1,024-token length cutoff. Preparation used static filtering. The local execution audit was skipped. See the top-level README for dataset attribution and noncommercial-use details.

In a paired BF16 comparison on the 299 validation examples, enabling this adapter improved next-token accuracy from 89.80% to 91.61%. This is a teacher-forced metric across 49,626 target tokens. Generated programs can still fail task requirements or include errors. Check outputs before using them.
