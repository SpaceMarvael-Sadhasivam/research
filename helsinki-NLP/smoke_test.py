"""Quick smoke test: load opus-mt-en-hi, translate one sentence, verify CUDA works."""
import torch, time
from transformers import MarianMTModel, MarianTokenizer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

t0 = time.time()
tok = MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-hi")
mdl = MarianMTModel.from_pretrained(
    "Helsinki-NLP/opus-mt-en-hi",
    torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
).to(DEVICE).eval()
print(f"Loaded in {time.time()-t0:.2f}s")

src = "Hello class, today we will learn the fundamentals of self-introduction."
inp = tok(src, return_tensors="pt").to(DEVICE)

t0 = time.time()
with torch.no_grad():
    out = mdl.generate(**inp, num_beams=4, max_length=128, early_stopping=True)
if DEVICE == "cuda":
    torch.cuda.synchronize()
print(f"Translate latency: {time.time()-t0:.3f}s")
print(f"EN: {src}")
print(f"HI: {tok.decode(out[0], skip_special_tokens=True)}")
print(f"VRAM peak: {torch.cuda.max_memory_allocated()/1024/1024:.1f} MB" if DEVICE=='cuda' else '')
print("OK")
