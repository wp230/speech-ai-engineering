"""Locate target syllables in a recording and separately measure signal activity."""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import AutoProcessor, AutoModelForCTC

from compare_asr import CTC
from ctc_path import best_path


def segments(indices):
    return [part for part in np.split(indices, np.where(np.diff(indices) != 1)[0] + 1) if part.size]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("transcript")
    args = parser.parse_args()
    data, sr = sf.read(args.recording, dtype="float32", always_2d=True)
    audio = data.mean(axis=1)
    factor = int(np.gcd(sr, 16000))
    audio = resample_poly(audio, 16000//factor, sr//factor)
    if not 400 <= len(audio) <= 30*16000:
        parser.error("Use a recording between 25 ms and 30 seconds")
    name, rev = CTC
    torch.set_num_threads(2)
    processor = AutoProcessor.from_pretrained(name, revision=rev)
    model = AutoModelForCTC.from_pretrained(name, revision=rev).eval()
    tokens = processor.tokenizer(args.transcript, add_special_tokens=False).input_ids
    if processor.tokenizer.unk_token_id in tokens:
        parser.error("At least one target syllable is outside this model's vocabulary")
    logits = model(**processor(audio, sampling_rate=16000, return_tensors="pt")).logits[0]
    path = best_path(logits.log_softmax(-1).numpy(), tokens, model.config.pad_token_id)
    hop, width = 1, 1
    for k, s in zip(model.config.conv_kernel, model.config.conv_stride):
        width += (k-1)*hop
        hop *= s
    rows = []
    for i, symbol in enumerate(processor.tokenizer.convert_ids_to_tokens(tokens)):
        frames = np.flatnonzero(path == 2*i+1)
        rows.append([symbol, int(frames[0])*hop/16000, (int(frames[-1])*hop+width)/16000])
    windows = np.lib.stride_tricks.sliding_window_view(audio, 400)[::160]
    rms = np.sqrt(np.mean(windows**2, axis=1))
    active = np.flatnonzero((rms > 1e-6) & (rms >= rms.max()*0.05))
    times = [[int(part[0])*.01, int(part[-1])*.01+.025] for part in segments(active)]
    print(json.dumps({"energy_regions": times, "target_frame_support": rows}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
