"""
Generator wrapper（HuggingFace Transformers）：把 query + retrieved chunks 拼成输入文本并调用 seq2seq 生成。
"""
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
from typing import List

class Generator:
    def __init__(self, model_name: str, device: str = "cuda", max_input_len=512, max_target_len=128, fp16=False):
        self.device = device
        self.fp16 = fp16 and torch.cuda.is_available()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)
        self.max_input_len = max_input_len
        self.max_target_len = max_target_len

    def build_input(self, query: str, hits: List[dict]):
        parts = [f"Q: {query}"]
        for h in hits:
            parts.append(f"[SRC={h['source']}] {h['text']}")
        return "\n\n".join(parts)

    def generate(self, inputs: List[str], num_beams=4, max_new_tokens=128):
        enc = self.tokenizer(inputs, truncation=True, padding=True, max_length=self.max_input_len, return_tensors="pt")
        enc = {k:v.to(self.device) for k,v in enc.items()}
        with torch.cuda.amp.autocast(enabled=self.fp16):
            gen_ids = self.model.generate(**enc, num_beams=num_beams, max_new_tokens=max_new_tokens)
        return [self.tokenizer.decode(g, skip_special_tokens=True, clean_up_tokenization_spaces=True) for g in gen_ids]
