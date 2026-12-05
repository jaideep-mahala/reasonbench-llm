# Letter Counter Fine-Tuning

This project fine-tunes **`Qwen/Qwen2.5-0.5B-Instruct`** to count letter
occurrences in words. The goal is a direct, numeric answer: for example,
`jargerry` contains `3` occurrences of the letter `r`.

The repository provides:

- OpenAI-chat-format dataset generation.
- LoRA fine-tuning with Transformers, PEFT, TRL, and Accelerate.
- Base-model and fine-tuned-model serving through vLLM.
- Manual testing and held-out benchmarking.
- LoRA adapter merging.
- A smaller standalone implementation in [`work/`](./work).
- An optional Crusoe Intelligence Foundry serverless fine-tuning workflow.

## Project layout

| Path | Purpose |
| --- | --- |
| `generate_data.py` | Generates `data/train_data.jsonl` and `data/test_data.jsonl` |
| `train.py` | Trains an adapter and saves it to `output/lora-adapter/` |
| `benchmark.py` | Scores a served model on the held-out test JSONL |
| `test_model.py` | Sends a small set of prompts to a served model |
| `serve.sh` | Starts the base model in a vLLM Docker container |
| `deploy.sh` | Starts the base model and hot-loads the LoRA adapter |
| `serverless_finetune.py` | Runs fine-tuning through the Crusoe OpenAI-compatible API |
| `data/` | Generated training and test datasets |
| `work/train.py` | Standalone CPU-oriented LoRA training example |
| `work/gen_data.py` | Generates the sentence/count datasets used by `work/` |
| `work/eval.py` | Compares base and LoRA accuracy on `work/test.json` |
| `work/merge.py` | Merges the LoRA adapter into `work/merged-model/` |
| `work/server.py` | FastAPI server for base or LoRA responses |
| `work/lora-adapter/` | Existing LoRA adapter checkpoint for `Qwen2.5-0.5B-Instruct` |

## Requirements

- Python 3.10 or newer
- NVIDIA GPU and CUDA for the main GPU training workflow
- Docker and NVIDIA Container Toolkit for the vLLM scripts
- Hugging Face access for model downloads

Install the Python dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Dataset generation

Generate 2,000 training rows and 100 held-out test rows:

```bash
python3 generate_data.py
```

Custom sizes and output directory:

```bash
python3 generate_data.py --train-size 2000 --test-size 100 --seed 42 --out-dir data
```

Each row is an OpenAI-style chat object:

```json
{"messages":[
  {"role":"system","content":"You are a letter-counting assistant. ..."},
  {"role":"user","content":"How many times does the letter 'r' appear in the word 'strawberry'?"},
  {"role":"assistant","content":"3"}
]}
```

The training split and test split use different word sets, so the benchmark
measures generalization rather than memorization of `strawberry`.

## Main training and deployment workflow

### 1. Generate the data

```bash
python3 generate_data.py
```

### 2. Serve the base model

Run this on a GPU host:

```bash
bash serve.sh
```

To select another port or model:

```bash
PORT=8001 BASE_MODEL=Qwen/Qwen2.5-0.5B-Instruct bash serve.sh
```

The endpoint is served at `http://localhost:8000/v1`. Open port `8000` or your
selected port when the server runs on a remote VM.

### 3. Check the base model

```bash
python3 test_model.py --model Qwen/Qwen2.5-0.5B-Instruct
python3 benchmark.py --model Qwen/Qwen2.5-0.5B-Instruct
```

The benchmark disables reasoning and asks for one numeric answer.

### 4. Train the LoRA adapter

```bash
python3 train.py \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --train-file data/train_data.jsonl \
  --output-dir output \
  --epochs 3
```

Default training configuration:

- LoRA rank: `16`
- LoRA alpha: `32`
- LoRA dropout: `0.05`
- Learning rate: `2e-4`
- Cosine scheduler
- Batch size: `8`
- Gradient accumulation: `2`
- BF16 precision
- Assistant-completion-only loss

The adapter is written to:

```text
output/lora-adapter/
```

Useful overrides:

```bash
python3 train.py --epochs 5 --rank 32 --alpha 64 --batch-size 4 --lr 1e-4
```

### 5. Deploy and benchmark the adapter

Start vLLM with the LoRA adapter hot-loaded:

```bash
ADAPTER_DIR=output/lora-adapter bash deploy.sh
```

In another terminal:

```bash
python3 benchmark.py --model strawberry-lora --base-url http://localhost:8000/v1
```

The named LoRA model can be changed when starting vLLM:

```bash
ADAPTER_NAME=letter-counter ADAPTER_DIR=output/lora-adapter bash deploy.sh
python3 benchmark.py --model letter-counter
```

## Standalone `work/` workflow

The [`work/`](./work) directory is a compact, self-contained example built
around `Qwen/Qwen2.5-0.5B-Instruct` and simple sentence datasets.

Run it from the project root:

```bash
cd work
python3 gen_data.py
python3 train.py
python3 eval.py lora-adapter
python3 merge.py
python3 server.py lora-adapter
```

The scripts create the following outputs:

- `work/train.json`: generated training examples
- `work/test.json`: generated held-out examples
- `work/lora-adapter/`: trained LoRA checkpoint
- `work/merged-model/`: base model and adapter weights merged together

The existing `work/lora-adapter/` checkpoint uses LoRA rank `16`, LoRA alpha
`32`, and the following target modules:

```text
q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
```

`work/server.py` exposes `POST /v1/chat/completions` on port `8000`. To request
the LoRA model or the frozen base model:

```json
{"model":"tuned","messages":[{"role":"user","content":"How many r letters are in strawberry?"}]}
```

Use `"model":"base"` to disable the adapter for that request.

## Serverless fine-tuning

The serverless script uses Crusoe Intelligence Foundry's OpenAI-compatible
fine-tuning API:

```bash
export CRUSOE_API_KEY="..."
python3 serverless_finetune.py --model <FOUNDRY_BASE_MODEL_ID>
```

Replace `<FOUNDRY_BASE_MODEL_ID>` with a real model ID from
`client.models.list()` or the Foundry console. The script uploads the data,
creates a supervised LoRA job, polls for completion, and prints the returned
fine-tuned model ID.

Benchmark the returned model:

```bash
python3 benchmark.py \
  --model <FINE_TUNED_MODEL_ID> \
  --base-url https://api.intelligence.crusoecloud.com/v1 \
  --api-key "$CRUSOE_API_KEY"
```

## Docker

The included `Dockerfile` creates a general Python environment for development:

```bash
docker build -t strawberry-finetune .
docker run --rm -it -v "$(pwd):/workspace" strawberry-finetune
```
