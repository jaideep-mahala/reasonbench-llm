import sys, time, threading, torch, uvicorn
from typing import List
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(BASE)
model = PeftModel.from_pretrained(
    AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16), sys.argv[1]).eval()
lock = threading.Lock()
app = FastAPI()

class Msg(BaseModel):
    role: str
    content: str

class Req(BaseModel):
    model: str = "tuned"
    messages: List[Msg]
    max_tokens: int = 256
    temperature: float = 0.0

@app.post("/v1/chat/completions")
def chat(r: Req):
    text = tok.apply_chat_template([m.dict() for m in r.messages], tokenize=False, add_generation_prompt=True)
    x = tok(text, return_tensors="pt")
    kw = dict(max_new_tokens=min(r.max_tokens, 1024), do_sample=r.temperature > 0)
    if r.temperature > 0:
        kw["temperature"] = r.temperature
    with lock, torch.no_grad():
        if r.model == "base":
            with model.disable_adapter():
                o = model.generate(**x, **kw)
        else:
            o = model.generate(**x, **kw)
    out = tok.decode(o[0][x["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    return {"id": "chatcmpl-1", "object": "chat.completion", "created": int(time.time()),
            "model": r.model,
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": out}}]}

uvicorn.run(app, host="0.0.0.0", port=8000)
