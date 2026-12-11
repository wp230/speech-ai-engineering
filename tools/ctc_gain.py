"""Measure how gain and clipping propagate through the chapter 15 Korean CTC recognizer."""
import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCTC, AutoProcessor

from compare_asr import CTC, read_mono_16k


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    args = parser.parse_args()
    audio = read_mono_16k(args.wav)
    torch.set_num_threads(2)
    name, rev = CTC
    processor = AutoProcessor.from_pretrained(name, revision=rev)
    model = AutoModelForCTC.from_pretrained(name, revision=rev).eval()
    reference = None
    for condition, gain, clip in [("original",1.,False), ("half",.5,False),
                                  ("hundredth",.01,False), ("linear16",16.,False),
                                  ("clipped",16.,True)]:
        scaled = audio * gain
        changed = int(np.sum(abs(scaled) > 1)) if clip else 0
        sample = np.clip(scaled,-1,1) if clip else scaled
        value = processor(sample, sampling_rate=16000, return_tensors="pt")
        prepared = value.input_values[0].numpy()
        direct = (sample-sample.mean()) / np.sqrt(sample.var()+1e-7)
        np.testing.assert_allclose(prepared, direct, rtol=1e-6, atol=1e-6)
        logits = model(**value).logits[0]
        ids = logits.argmax(-1)
        if reference is None:
            reference = prepared, ids
        print(condition, "RMS", round(np.sqrt(np.mean(sample**2)),6),
              "normalized_std", round(prepared.std(),6),
              "normalized_max_delta", round(abs(prepared-reference[0]).max(),6),
              "clipped", changed, "changed_frames", int((ids != reference[1]).sum()),
              "text", processor.decode(ids))


if __name__ == "__main__":
    main()
