# strawberry-finetune

Fine-tune an open source LLM end to end so it can count letters in a word —
the famous "how many r's in strawberry" problem that models get wrong because
their tokenizer splits words into chunks that don't line up with letters.

The pipeline: generate a dataset, LoRA fine-tune on a rented GPU in ~30
minutes for under a dollar, benchmark on 100 held-out test cases, and deploy
the adapter behind an OpenAI-compatible API. A serverless variant (no GPU to
manage) is included as well.

> **Provenance note.** This project follows the flow of the video
> "I Trained an Open Source Model in 30 Minutes" (Harkirat Singh,
> https://www.youtube.com/watch?v=b3rI9rCKaU0). `train.py` is named in the
> video's official chapter list; the remaining file names follow the same
> chapter flow (dataset generation, benchmarking, serving, serverless
> fine-tuning, deployment). The video's screen code could not be copied
> verbatim from this environment (YouTube playback/transcripts are
> IP-blocked, and no public repository was published for this video), so the
> implementation here is a faithful, runnable reconstruction built from the
> video's documented steps, not a frame-by-frame copy.

## Files

| File | What it does |
| --- | --- |
| `generate_data.py` | builds `data/train_data.jsonl` (~2000 rows) and `data/test_data.jsonl` (100 held-out test cases) in OpenAI chat format |
| `train.py` | LoRA fine-tuning (transformers + peft + trl) on a single GPU; writes the adapter to `output/lora-adapter` |
| `serve.sh` | serves the **base** model with vLLM in Docker on port 8000 |
| `test_model.py` | quick manual checks with and without reasoning |
| `benchmark.py` | runs the 100 test cases and prints the pass rate |
| `deploy.sh` | serves the base model **with the LoRA adapter** hot-loaded |
| `serverless_finetune.py` | same task via Crusoe Intelligence Foundry's OpenAI-compatible serverless fine-tuning API |
| `requirements.txt` | Python dependencies for the training side |

## Flow

### 1. Dataset

```bash
python3 generate_data.py          # writes data/train_data.jsonl + data/test_data.jsonl
```

Training rows look like:

```json
{"messages": [
  {"role": "system", "content": "You are a letter-counting assistant. ..."},
  {"role": "user", "content": "How many times does the letter 'r' appear in the word 'strawberry'?"},
  {"role": "assistant", "content": "3"}
]}
```

The target is deliberately instant — just the digit, no reasoning, no code.
That is the behavior the fine-tune has to lock in.

### 2. GPU VM + base model serving

Spin up an on-demand GPU VM (an H100 class card; the training run costs well
under a dollar of GPU time), then serve the base model:

```bash
BASE_MODEL=Qwen/Qwen3.5-2B bash serve.sh
```

Open TCP/8000 in the VM's firewall so your laptop can call the API.

### 3. See the problem before fixing it

```bash
python3 test_model.py  --model Qwen/Qwen3.5-2B   # wrong answers, instantly
python3 benchmark.py   --model Qwen/Qwen3.5-2B   # fails most of the 100 tests
```

With reasoning enabled the base model thinks for a long time and still often
miscounts; with `enable_thinking: false` it answers instantly and wrongly.
This is exactly the gap LoRA fine-tuning will close.

### 4. Train

```bash
pip install -r requirements.txt
python3 train.py --model Qwen/Qwen3.5-2B --epochs 3
```

Defaults: LoRA rank 16 / alpha 32 / dropout 0.05 on all attention + MLP
projections, lr 2e-4 cosine, bf16, loss on the assistant completion only.
Roughly 30 minutes for a 2B model and ~2k examples on one H100. The adapter
lands in `output/lora-adapter`.

### 5. Benchmark the fine-tuned model

```bash
bash deploy.sh                                   # serves base + adapter
python3 benchmark.py --model strawberry-lora     # expected: 97/100 and above
```

The benchmark always runs with reasoning disabled — the whole point is that
the model now answers instantly and correctly, with no reasoning and no code.

### 6. Serverless alternative (no GPU VM)

```bash
export CRUSOE_API_KEY=...
python3 serverless_finetune.py
```

Uploads the same JSONL files, launches a supervised LoRA job, polls it, and
prints the registered model id you can serve or benchmark.
