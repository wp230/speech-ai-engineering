"""Compare two pinned Korean-capable recognizers on one short utterance."""
import argparse
import json
from math import gcd
from pathlib import Path

import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import AutoModelForCTC, AutoProcessor, WhisperForConditionalGeneration

CTC = ("kresnik/wav2vec2-large-xlsr-korean", "629c9a3501c10ba128bf3fa1eebb12af3be03f61")
WHISPER = ("openai/whisper-tiny", "169d4a4341b33bc18d8881c4b69c2e104e1cc0af")


@torch.inference_mode()
def transcribe_ctc(audio):
    name, revision = CTC
    processor = AutoProcessor.from_pretrained(name, revision=revision)
    model = AutoModelForCTC.from_pretrained(name, revision=revision).eval()
    inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
    logits = model(**inputs).logits
    ids = logits.argmax(dim=-1)
    return {"frames": ids.shape[1], "text": processor.batch_decode(ids)[0]}


@torch.inference_mode()
def transcribe_whisper(audio):
    name, revision = WHISPER
    processor = AutoProcessor.from_pretrained(name, revision=revision)
    model = WhisperForConditionalGeneration.from_pretrained(name, revision=revision).eval()
    inputs = processor(audio, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
    outputs = {}
    for beams in (1, 3):
        ids = model.generate(**inputs, language="ko", task="transcribe", num_beams=beams,
                             do_sample=False, max_new_tokens=128)
        outputs[f"beam_{beams}"] = processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    args = parser.parse_args()
    samples, rate = sf.read(args.audio, dtype="float32", always_2d=True)
    if not 0 < len(samples) <= 30 * rate:
        parser.error("Use one non-empty utterance of at most 30 seconds")
    mono = samples.mean(axis=1)
    factor = gcd(rate, 16000)
    audio = resample_poly(mono, 16000 // factor, rate // factor)
    torch.set_num_threads(2)
    result = {"sample_rate": 16000, "duration": len(audio)/16000,
              "ctc": transcribe_ctc(audio), "whisper": transcribe_whisper(audio)}
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
