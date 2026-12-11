"""One CPU precision condition per fresh process. See chapter 27."""
import argparse
import json
import statistics
import threading
import time
from math import gcd

import psutil
import soundfile as sf
from scipy.signal import resample_poly
import torch
from torch import nn
from transformers import AutoProcessor, WhisperForConditionalGeneration

from compare_asr import WHISPER
from text_scoring import error_count, normalized


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav")
    parser.add_argument("--precision", choices=["fp32","int8"], required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--trace", action="store_true", help="After timing, record the two leading scores at each decoding step")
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
    generation = dict(language="ko", task="transcribe", do_sample=False, num_beams=1, max_new_tokens=128)
    def decode():
        tokens = model.generate(**inputs, **generation)
        return processor.batch_decode(tokens, skip_special_tokens=True)[0].strip(), tokens.shape[-1]
    baseline = decode()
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
            text, token_count = decode()
            times.append(1000*(time.perf_counter()-start))
            if (text, token_count) != baseline:
                raise RuntimeError("Repeated decoding changed the transcript or sequence length")
    finally:
        stop.set()
        monitor.join()
    errors = error_count(reference,normalized(text))
    result = dict(precision=args.precision,text=text,edits=errors,chars=len(reference),
                    decoder_sequence_length=token_count, trials_ms=[round(t, 1) for t in times],
                    median_ms=round(statistics.median(times)),sampled_peak_rss_mib=round(max(rss)/2**20))
    if args.trace:
        traced = model.generate(**inputs, **generation, return_dict_in_generate=True, output_scores=True)
        if processor.batch_decode(traced.sequences, skip_special_tokens=True)[0].strip() != text:
            raise RuntimeError("Score trace differs from the timed transcript")
        result["top_two"] = []
        for scores in traced.scores:
            values, indices = scores[0].topk(2)
            result["top_two"].append(dict(ids=indices.tolist(), scores=values.tolist()))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
