# LoRA Rank vs. Generalization: A Small Empirical Study

## What this is
A small, honest experiment comparing how LoRA rank affects generalization when
fine-tuning DistilBERT on a sentiment classification task.

## Setup
- **Model:** distilbert-base-uncased
- **Task:** Binary sentiment classification, NLTK movie_reviews dataset (2,000 reviews)
- **Method:** LoRA fine-tuning via Hugging Face `peft`, targeting `q_lin`/`v_lin`
- **Compared:** LoRA rank 4 vs. rank 16, alpha = 2x rank, 3 epochs each
- **Hardware:** Google Colab, T4 GPU

## Results

| LoRA Rank | Trainable Params | Eval Accuracy | Eval F1 | Eval Loss |
|-----------|-------------------|----------------|---------|-----------|
| 4         | 665,858 (0.98%)    | 70.75%         | 0.704   | 0.587     |
| 16        | 887,042 (1.31%)    | 71.25%         | 0.712   | 0.575     |

![results](lora_rank_comparison.png)

## What I found
Rank 16 slightly outperformed rank 4 (+0.5 accuracy, +0.008 F1), despite using
about 33% more trainable parameters. The difference is small — this suggests
that for this task and dataset size, rank 4 already captures most of what's
learnable, and the added capacity from rank 16 gives limited additional benefit.

## What I'd do next
- Extend to a distributed (multi-GPU) training setup to see if the pattern
  holds at larger scale.
- Try a harder task where rank differences might matter more.

## How to reproduce
See `lora_rank_comparison.py` for the full training script.
