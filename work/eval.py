import json, re, sys, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE = "Qwen/Qwen2.5-0.5B-Instruct"
adapter = sys.argv[1] if len(sys.argv) > 1 else None

tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16)
if adapter:
    model = PeftModel.from_pretrained(model, adapter)
model.eval()

test = json.load(open("test.json"))
correct = 0
for i, ex in enumerate(test):
    msgs = [{"role": "user", "content": ex["q"]}]
    prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=8, do_sample=False)
    pred = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
    m = re.search(r"\d+", pred)
    ok = bool(m) and m.group() == ex["a"]
    correct += ok
    if i < 10:
        print(f"{ex['a']} vs {pred!r} -> {ok}")

print(f"\nACCURACY ({'LoRA' if adapter else 'BASE'}): {correct}/{len(test)} = {100*correct/len(test):.1f}%")
