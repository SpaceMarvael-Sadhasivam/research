import librosa
import torch
from transformers import AutoProcessor, AutoModelForCTC

model_name = "ai4bharat/indicwav2vec-hindi"

processor = AutoProcessor.from_pretrained(model_name)
model = AutoModelForCTC.from_pretrained(model_name)

audio, sr = librosa.load("test.wav", sr=16000)

inputs = processor(audio, sampling_rate=16000, return_tensors="pt").input_values

with torch.no_grad():
    logits = model(inputs).logits

pred_ids = torch.argmax(logits, dim=-1)
text = processor.batch_decode(pred_ids)[0]

print("TRANSCRIPTION:", text)