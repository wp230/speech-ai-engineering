"""One CPU precision condition per fresh process. See chapter 27."""
import argparse
import json
import statistics
import threading
import time
import unicodedata
from math import gcd

import psutil
import soundfile as sf
from scipy.signal import resample_poly
import torch
from torch import nn
from transformers import AutoProcessor, WhisperForConditionalGeneration

from compare_asr import WHISPER


def normalized(text):
    return "".join(c.lower() for c in unicodedata.normalize("NFC", text) if c.isalnum())


def error_count(reference, hypothesis):
    prev = list(range(len(hypothesis)+1))
    for i, a in enumerate(reference, 1):
        row = [i]
        for j, b in enumerate(hypothesis, 1):
            row.append(min(row[-1]+1, prev[j]+1, prev[j-1]+(a != b)))
        prev = row
    return prev[-1]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav")
    parser.add_argument("--precision", choices=["fp32","int8"], required=True)
    parser.add_argument("--reference", required=True)
    args = parser.parse_args()
    reference = normalized(args.reference)
    if not reference:
        parser.error("Reference must contain at least one scored character.")
    torch.set_num_threads(2)
    name, revision = WHISPER
    processor = AutoProcessor.from_pretrained(name, revision=revision)
    model = WhisperForConditionalGeneration.from_pretrained(name, revision=revision).eval()
    if args.precision == "int8":
        torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8, inplace=True)
    x, sr = sf.read(args.wav, dtype="float32", always_2d=True)
    if not 0 < len(x) <= 30*sr:
        parser.error("Use up to 30 seconds of speech")
    factor = gcd(sr,16000)
    audio = resample_poly(x.mean(axis=1),16000//factor,sr//factor)
    inputs = processor(audio,sampling_rate=16000,return_tensors="pt",return_attention_mask=True)
    def decode():
        tokens = model.generate(**inputs, language="ko", task="transcribe", do_sample=False, num_beams=1, max_new_tokens=128)
        return processor.batch_decode(tokens, skip_special_tokens=True)[0].strip()
    decode()
    process = psutil.Process()
    rss = [process.memory_info().rss]
    stop = threading.Event()
    def sample():
        while not stop.wait(.01):
            rss.append(process.memory_info().rss)
    monitor = threading.Thread(target=sample)
    monitor.start()
    times = []
    try:
        for _ in range(5):
            start = time.perf_counter()
            text = decode()
            times.append(1000*(time.perf_counter()-start))
    finally:
        stop.set()
        monitor.join()
    errors = error_count(reference,normalized(text))
    print(json.dumps(dict(precision=args.precision,text=text,edits=errors,chars=len(reference),
                    median_ms=round(statistics.median(times)),sampled_peak_rss_mib=round(max(rss)/2**20)),
                    ensure_ascii=False))


if __name__ == "__main__":
    main()
