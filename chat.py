"""Talk to the trained model in the terminal.
Usage: python chat.py        (type 'exit' to quit)
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer
import config as C

dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(C.OUTPUT_DIR)
model = AutoModelForCausalLM.from_pretrained(C.OUTPUT_DIR).to(dev).eval()
streamer = TextStreamer(tok, skip_special_tokens=True)

print("Model loaded. It continues your text (try: 'Once upon a time there was a')")
print("Type 'exit' to quit.\n")

while True:
    try:
        prompt = input("You > ").strip()
    except (EOFError, KeyboardInterrupt):
        break
    if prompt.lower() in ("exit", "quit"):
        break
    if not prompt:
        continue
    inputs = tok(prompt, return_tensors="pt").to(dev)
    print("Model > ", end="", flush=True)
    with torch.no_grad():
        model.generate(**inputs, max_new_tokens=C.MAX_NEW_TOKENS, do_sample=True,
                       temperature=C.TEMPERATURE, top_p=0.95, repetition_penalty=1.1,
                       pad_token_id=tok.eos_token_id, streamer=streamer)
    print()
