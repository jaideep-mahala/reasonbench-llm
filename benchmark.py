#!/usr/bin/env python3
"""
Benchmark: run the held-out 100 test cases against a served model and score it.

Each test row from data/test_data.jsonl is sent to the OpenAI-compatible
endpoint with reasoning disabled (the fine-tuned model must answer instantly,
with no reasoning and no code). The reply must contain exactly the right
digit to count as a pass.

Usage:
    python3 benchmark.py --model Qwen/Qwen2.5-0.5B-Instruct  # base model
    python3 benchmark.py --model strawberry-lora      # fine-tuned adapter
"""

import argparse
import json
import re
from pathlib import Path

from openai import OpenAI


def expected_answer(row: dict) -> str:
    return row["messages"][-1]["content"].strip()


def user_prompt(row: dict) -> str:
    return row["messages"][1]["content"]


def extract_number(text: str) -> str | None:
    """First standalone digit in the reply, ignoring any stray words."""
    match = re.search(r"\d+", text)
    return match.group(0) if match else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--file", default="data/test_data.jsonl")
    parser.add_argument("--limit", type=int, default=0, help="0 = run all rows")
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in Path(args.file).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit:
        rows = rows[: args.limit]

    client = OpenAI(base_url=args.base_url, api_key=args.api_key)

    correct = 0
    failures = []
    for i, row in enumerate(rows):
        try:
            response = client.chat.completions.create(
                model=args.model,
                messages=[{"role": "user", "content": user_prompt(row)}],
                extra_body={
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            reply = response.choices[0].message.content.strip()
        except Exception as exc:  # endpoint hiccup: count as a miss, keep going
            reply = f"<error: {exc}>"

        got = extract_number(reply)
        want = expected_answer(row)
        ok = got == want
        correct += ok
        if not ok:
            failures.append((user_prompt(row), want, reply))
        if (i + 1) % 20 == 0:
            print(f"  [{i + 1}/{len(rows)}] running score: {correct}")

    total = len(rows)
    print(f"\nRESULT: {correct}/{total} correct ({100 * correct / total:.1f}%)")
    if failures:
        print(f"\n{len(failures)} failures (first 10):")
        for prompt, want, reply in failures[:10]:
            print(f"  {prompt}  expected={want}  got={reply!r}")


if __name__ == "__main__":
    main()
