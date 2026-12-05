#!/usr/bin/env python3
"""
Generate the fine-tuning dataset.

Builds a chat-format JSONL dataset that teaches an LLM to count how many
times a given letter appears in a word -- the classic "strawberry" problem
that open source (and frontier) models famously get wrong, because the
tokens a word is split into don't line up 1:1 with its letters.

Outputs (OpenAI-compatible chat format, one JSON object per line):
  data/train_data.jsonl   -- training split (default 2000 examples)
  data/test_data.jsonl    -- held-out benchmark split (default 100 test cases)

The assistant answer is deliberately INSTANT: just the digit, no reasoning,
no code. That is the behavior we want to reinforce with LoRA fine-tuning.

Usage:
    python3 generate_data.py --train-size 2000 --test-size 100
"""

import argparse
import json
import random
from pathlib import Path

SYSTEM_PROMPT = (
    "You are a letter-counting assistant. When asked how many times a letter "
    "appears in a word, reply with only the number. No explanation, no reasoning."
)

# A pool of everyday English words. The benchmark split uses words that do NOT
# appear in the training split, so we can measure generalization, not memory.
TRAIN_WORDS = [
    "strawberry", "raspberry", "blueberry", "banana", "apple", "grape",
    "orange", "melon", "cherry", "peach", "lemon", "lime", "mango",
    "papaya", "guava", "lychee", "kiwi", "fig", "date", "plum",
    "apricot", "coconut", "pineapple", "watermelon", "pomegranate",
    "computer", "keyboard", "monitor", "printer", "laptop", "server",
    "network", "router", "packet", "socket", "thread", "process",
    "memory", "storage", "kernel", "driver", "terminal", "console",
    "window", "button", "slider", "canvas", "border", "margin",
    "padding", "header", "footer", "layout", "widget", "screen",
    "teacher", "student", "school", "college", "university", "library",
    "hospital", "station", "airport", "market", "village", "city",
    "morning", "evening", "night", "weekend", "holiday", "vacation",
    "mountain", "river", "forest", "desert", "island", "beach",
    "weather", "summer", "winter", "spring", "autumn", "season",
    "friend", "family", "parent", "brother", "sister", "cousin",
    "kitchen", "bedroom", "garden", "garage", "balcony", "stairs",
    "bottle", "spoon", "plate", "napkin", "kettle", "teapot",
    "sandwich", "pancake", "noodle", "dumpling", "porridge", "salad",
    "guitar", "piano", "violin", "drummer", "singer", "melody",
    "picture", "camera", "cinema", "theater", "museum", "gallery",
    "jacket", "sweater", "trousers", "sandals", "sneaker", "scarf",
    "engine", "bicycle", "scooter", "tractor", "airplane", "subway",
    "planet", "galaxy", "meteor", "comet", "nebula", "orbit",
    "battery", "circuit", "voltage", "current", "resistor", "antenna",
    "pencil", "eraser", "notebook", "folder", "stapler", "scissors",
    "doctor", "lawyer", "engineer", "designer", "developer", "manager",
    "turtle", "rabbit", "monkey", "parrot", "pigeon", "sparrow",
    "garden", "flower", "orchid", "tulip", "daffodil", "jasmine",
    "coffee", "juice", "smoothie", "espresso", "latte", "cappuccino",
]

TEST_WORDS = [
    "elephant", "giraffe", "chimpanzee", "kangaroo", "alligator",
    "pinecone", "seashell", "snowflake", "rainbow", "thunder",
    "accordion", "saxophone", "harmonica", "trombone", "xylophone",
    "helicopter", "motorcycle", "ambulance", "firetruck", "spaceship",
    "telescope", "microscope", "satellite", "observatory", "laboratory",
    "lighthouse", "skyscraper", "pyramid", "monastery", "cathedral",
    "algorithm", "compiler", "database", "protocol", "framework",
    "mountains", "waterfall", "volcano", "glacier", "peninsula",
    "campaign", "champion", "tournament", "stadium", "marathon",
    "tradition", "ceremony", "festival", "carnival", "parade",
    "discovery", "invention", "experiment", "prototype", "blueprint",
    "paragraph", "sentence", "syllable", "alphabet", "dictionary",
    "breakfast", "restaurant", "buffet", "barbecue", "chocolate",
    "vacuum", "dishwasher", "microwave", "refrigerator", "toaster",
    "wardrobe", "cupboard", "drawers", "bookshelf", "armchair",
    "basketball", "football", "baseball", "volleyball", "badminton",
    "swimsuit", "raincoat", "umbrella", "slipper", "sunglasses",
    "passport", "suitcase", "backpack", "wallet", "sunglass",
    "birthday", "wedding", "anniversary", "graduation", "reunion",
    "sunshine", "moonlight", "starlight", "daybreak", "sunset",
    "happiness", "kindness", "curiosity", "patience", "courage",
]


def count_letter(word: str, letter: str) -> int:
    return word.lower().count(letter.lower())


def make_example(word: str, letter: str) -> dict:
    """One chat-format training/test row."""
    n = count_letter(word, letter)
    user = f"How many times does the letter '{letter}' appear in the word '{word}'?"
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
            {"role": "assistant", "content": str(n)},
        ]
    }


def build_split(words: list, size: int, rng: random.Random) -> list:
    """Sample (word, letter) pairs. Letters are drawn from the word itself so
    every answer is >= 1, mixing easy (1-2) and hard (3+) counts."""
    rows = []
    for _ in range(size):
        word = rng.choice(words)
        letters = sorted(set(ch for ch in word.lower() if ch.isalpha()))
        letter = rng.choice(letters)
        rows.append(make_example(word, letter))
    return rows


def write_jsonl(path: Path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-size", type=int, default=2000)
    parser.add_argument("--test-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).parent / "data")
    args = parser.parse_args()

    rng = random.Random(args.seed)

    train_rows = build_split(TRAIN_WORDS, args.train_size, rng)
    test_rows = build_split(TEST_WORDS, args.test_size, rng)

    write_jsonl(args.out_dir / "train_data.jsonl", train_rows)
    write_jsonl(args.out_dir / "test_data.jsonl", test_rows)

    # sanity print: the problem that started it all
    n = count_letter("strawberry", "r")
    print(f"sanity check: 'r' in 'strawberry' -> {n} (expected 3)")
    print(f"wrote {len(train_rows)} training rows  -> {args.out_dir / 'train_data.jsonl'}")
    print(f"wrote {len(test_rows)} test rows      -> {args.out_dir / 'test_data.jsonl'}")


if __name__ == "__main__":
    main()
