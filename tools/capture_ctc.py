"""Save whole-vocabulary-normalized CTC emissions for a short list of candidate texts."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCTC, AutoProcessor

from compare_asr import CTC, read_mono_16k
from ctc_candidates import evaluate


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("text", nargs="+")
    parser.add_argument("--mute-samples", nargs=2, type=int, metavar=("START", "STOP"),
                        help="Zero this half-open range in the 16 kHz input before feature normalization")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    try:
        audio = read_mono_16k(args.wav)
    except ValueError as error:
        parser.error(str(error))
    if args.mute_samples:
        start, stop = args.mute_samples
        if not 0 <= start < stop <= len(audio):
            parser.error("Mute range must be inside the resampled input")
        audio[start:stop] = 0
    name, revision = CTC
    torch.set_num_threads(2)
    processor = AutoProcessor.from_pretrained(name, revision=revision)
    model = AutoModelForCTC.from_pretrained(name, revision=revision).eval()
    blank = model.config.pad_token_id
    targets = []
    for text in args.text:
        ids = processor.tokenizer(text, add_special_tokens=False).input_ids
        if any(i in (blank, processor.tokenizer.unk_token_id) for i in ids):
            parser.error(f"Unsupported target token in {text!r}")
        targets.append({"text": text, "ids": ids})
    retained = sorted({blank} | {i for target in targets for i in target["ids"]})
    output = model(**processor(audio, sampling_rate=16000, return_tensors="pt"))
    logp = output.logits[0].double().log_softmax(-1)
    hop, width = 1, 1
    for k, stride in zip(model.config.conv_kernel, model.config.conv_stride):
        width += (k - 1) * hop
        hop *= stride
    trace = {"model": name, "revision": revision,
             "wav_sha256": hashlib.sha256(args.wav.read_bytes()).hexdigest(),
             "rate": 16000, "input_samples": len(audio), "mute_samples": args.mute_samples,
             "frame_stride": hop, "frame_width": width, "vocabulary_size": logp.shape[1],
             "blank_id": blank, "ids": retained, "candidates": targets,
             "greedy": processor.decode(logp.argmax(-1)), "log_probs": logp[:, retained].tolist()}
    _, _, _, scores = evaluate(trace)
    for target, computed in zip(targets, scores):
        ids = torch.tensor(target["ids"], dtype=torch.long)
        loss = torch.nn.functional.ctc_loss(logp[:, None, :], ids,
                                            (len(logp),), (len(ids),), blank=blank, reduction="sum")
        np.testing.assert_allclose(computed, -float(loss), rtol=1e-9, atol=1e-9)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(trace, out, ensure_ascii=False, allow_nan=False, indent=2)
        out.write("\n")
    print(len(logp), "frames;", len(retained), "columns; full-vocabulary CTCLoss matched")


if __name__ == "__main__":
    main()
