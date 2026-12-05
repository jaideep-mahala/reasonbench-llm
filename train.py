#!/usr/bin/env python3
"""
LoRA fine-tuning for the letter-counting task.

Takes the JSONL produced by generate_data.py and trains a LoRA adapter on an
open source model. Designed to finish in ~30 minutes on a single H100-class
GPU (e.g. an on-demand Crusoe VM) for a 2B-parameter model and ~2k examples,
costing well under a dollar of GPU time.

What LoRA does, in one paragraph: instead of updating all W weights of the
model, we freeze the base weights and learn two small low-rank matrices A and
B per targeted layer, so the weight update is W + B@A. With rank r << hidden
size, that is a tiny fraction of the parameters (<1% here), which means:
  - a few GB of adapter instead of the whole model,
  - one phase of training that fits on a single GPU,
  - adapters that hot-swap into vLLM at serving time.

Usage (on the GPU VM):
    pip install -r requirements.txt
    python3 train.py --model Qwen/Qwen3.5-2B --epochs 3
"""

import argparse
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

DEFAULT_MODEL = "Qwen/Qwen3.5-2B"  # any Qwen-family instruct model works


def format_example(example: dict, tokenizer) -> str:
    """Render one chat row with thinking disabled -- we want instant answers,
    so the training target must not contain a reasoning section."""
    return tokenizer.apply_chat_template(
        example["messages"],
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,  # Qwen-family chat template flag
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="HF model id")
    parser.add_argument("--train-file", default="data/train_data.jsonl")
    parser.add_argument("--output-dir", default="output", help="where the adapter lands")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--rank", type=int, default=16, help="LoRA rank r")
    parser.add_argument("--alpha", type=int, default=32, help="LoRA scaling alpha")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)

    dataset = load_dataset("json", data_files=args.train_file, split="train")
    dataset = dataset.map(
        lambda ex: {"text": format_example(ex, tokenizer)},
        remove_columns=dataset.column_names,
        desc="Applying chat template",
    )
    print(dataset[0]["text"])

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
    )

    peft_config = LoraConfig(
        task_type="CAUSAL_LM",
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=0.05,
        bias="none",
        # all attention + MLP projections: the standard "everything linear" recipe
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )

    config = SFTConfig(
        output_dir=str(Path(args.output_dir) / "lora-adapter"),
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=True,
        bf16=True,
        logging_steps=10,
        save_strategy="no",
        report_to=[],  # no external trackers, plain stdout logs
        max_length=512,
        packing=False,
        completion_only=True,  # loss on the assistant answer only
    )

    trainer = SFTTrainer(
        model=model,
        args=config,
        train_dataset=dataset,
        peft_config=peft_config,
    )

    trainer.train()
    trainer.save_model()
    tokenizer.save_pretrained(config.output_dir)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"adapter saved to {config.output_dir}")
    print(f"trainable params: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")


if __name__ == "__main__":
    main()
