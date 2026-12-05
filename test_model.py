#!/usr/bin/env python3
"""
Quick manual testing against a vLLM OpenAI-compatible endpoint.

Checks the base model and the fine-tuned adapter on a handful of prompts,
with and without reasoning, so you can see the difference live:
  - base model + reasoning ON:  long thinking, then often a WRONG count
  - base model + reasoning OFF: instant, usually wrong ("2 r's")
  - fine-tuned adapter:         instant and correct

Prereq: the model is being served (see serve.sh) and the endpoint is reachable.
On a Crusoe VM that means port 8000 is opened in the firewall.

Usage:
    python3 test_model.py --model Qwen/Qwen2.5-0.5B-Instruct
    python3 test_model.py --model strawberry-lora   # adapter name from deploy.sh
"""

import argparse

from openai import OpenAI

PROMPTS = [
    "How many times does the letter 'r' appear in the word 'strawberry'?",
    "How many times does the letter 'a' appear in the word 'banana'?",
    "How many times does the letter 'l' appear in the word 'yellow'?",
    "How many times does the letter 'e' appear in the word 'excellent'?",
]


def ask(client: OpenAI, model: str, prompt: str, reasoning: bool) -> str:
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "user", "content": prompt},
        ],
        extra_body={
            # Qwen-family chat template: toggle the thinking section at runtime
            "chat_template_kwargs": {"enable_thinking": reasoning},
        },
    )
    return response.choices[0].message.content.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--api-key", default="EMPTY")  # vLLM ignores the key
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    args = parser.parse_args()

    client = OpenAI(base_url=args.base_url, api_key=args.api_key)

    for reasoning in (True, False):
        mode = "WITH reasoning" if reasoning else "WITHOUT reasoning"
        print(f"\n=== {args.model} {mode} ===")
        for prompt in PROMPTS:
            answer = ask(client, args.model, prompt, reasoning)
            expected = prompt.split("'")[3]  # rough eyeball aid, benchmark.py is exact
            print(f"  {prompt.split('the word ')[1].rstrip('?'):<30} -> {answer!r}")


if __name__ == "__main__":
    main()
