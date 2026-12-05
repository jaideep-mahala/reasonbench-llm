#!/usr/bin/env python3
"""
Serverless fine-tuning on Crusoe Intelligence Foundry.

The no-GPU-ops alternative to train.py: Crusoe runs the LoRA training job on
serverless capacity and hands you back an adapter. The API is OpenAI-compatible,
so this is the standard OpenAI fine-tuning flow pointed at the Crusoe base URL.

Prereqs:
    pip install openai
    export CRUSOE_API_KEY=...   # generate in Crusoe Console -> Intelligence Foundry

Steps here:
    1. upload data/train_data.jsonl and data/test_data.jsonl
    2. create a supervised fine-tuning job (LoRA rank 16)
    3. poll until the job reaches a terminal state
    4. list checkpoints and their validation loss
    5. the registered fine-tuned model id is immediately usable for inference
       (chat.completions with model=ftmodel-...) or deployable from the Console.

Usage:
    python3 serverless_finetune.py --model model-qwen-qwen3-5-2b-9ffa090d
"""

import argparse
import time

from openai import OpenAI

CRUSOE_BASE_URL = "https://api.intelligence.crusoecloud.com/v1"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="model-qwen-qwen3-5-2b-9ffa090d",
                        help="a real model id from client.models.list()")
    parser.add_argument("--train-file", default="data/train_data.jsonl")
    parser.add_argument("--validation-file", default="data/test_data.jsonl")
    parser.add_argument("--suffix", default="letter-counter")
    parser.add_argument("--lora-rank", type=int, default=16)
    args = parser.parse_args()

    client = OpenAI(base_url=CRUSOE_BASE_URL)  # reads CRUSOE_API_KEY from env

    # 1. upload the dataset files
    train = client.files.create(
        file=open(args.train_file, "rb"), purpose="fine-tune"
    )
    val = client.files.create(
        file=open(args.validation_file, "rb"), purpose="fine-tune"
    )
    print(f"uploaded files: {train.id}, {val.id}")

    # 2. launch the supervised LoRA job
    job = client.fine_tuning.jobs.create(
        model=args.model,
        training_file=train.id,
        validation_file=val.id,
        suffix=args.suffix,
        method={
            "type": "supervised",
            "supervised": {
                "hyperparameters": {
                    "n_epochs": "auto",
                    "batch_size": "auto",
                    "learning_rate_multiplier": "auto",
                    "lora_rank": args.lora_rank,
                }
            },
        },
    )
    print(f"job {job.id} queued ({job.status})")

    # 3. poll until done; the job runs server-side, Ctrl-C is safe
    while True:
        job = client.fine_tuning.jobs.retrieve(job.id)
        print(f"  status: {job.status}")
        if job.status in {"succeeded", "failed", "cancelled"}:
            break
        time.sleep(10)

    if job.status != "succeeded":
        raise SystemExit(f"job did not succeed: {job}")

    # 4. checkpoints carry their own metrics and model ids
    for cp in client.fine_tuning.jobs.checkpoints.list(job.id).data:
        print(
            f"  step {cp.step_number}: {cp.fine_tuned_model_id} "
            f"(train_loss={cp.metrics.train_loss}, valid_loss={cp.metrics.valid_loss})"
        )

    # 5. the registered model answers chat requests right away
    fine_tuned = client.fine_tuning.jobs.retrieve(job.id).fine_tuned_model
    print(f"\nready to serve: {fine_tuned}")
    print("point benchmark.py at it:  python3 benchmark.py --model "
          f"{fine_tuned} --base-url {CRUSOE_BASE_URL}")


if __name__ == "__main__":
    main()
