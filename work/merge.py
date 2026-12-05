import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16)
model = PeftModel.from_pretrained(model, "lora-adapter")
model = model.merge_and_unload()      # folds A and B into the weights
model.save_pretrained("merged-model")
tok.save_pretrained("merged-model")
print("saved merged-model")
