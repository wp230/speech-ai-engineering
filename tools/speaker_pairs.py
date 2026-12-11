"""Compare enrollment and test utterances with an optional simulated channel."""
import argparse
from math import gcd

import numpy as np
import soundfile as sf
import torch
from scipy.signal import butter, resample_poly, sosfilt
from transformers import AutoFeatureExtractor, WavLMForXVector


def signal(path):
    data, rate = sf.read(path, dtype="float32", always_2d=True)
    factor = gcd(rate, 16000)
    return resample_poly(data.mean(axis=1), 16000//factor, rate//factor)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("enroll", "same", "different"):
        parser.add_argument(key)
    args = parser.parse_args()
    model = "microsoft/wavlm-base-plus-sv"
    revision = "feb593a6c23c1cc3d9510425c29b0a14d2b07b1e"
    extractor = AutoFeatureExtractor.from_pretrained(model, revision=revision)
    encoder = WavLMForXVector.from_pretrained(model, revision=revision).eval()
    torch.set_num_threads(2)
    enroll, same, different = [signal(p) for p in (args.enroll, args.same, args.different)]
    channel = butter(4, [350, 2000], btype="bandpass", fs=16000, output="sos")
    vectors = []
    for sample in (enroll, same, different, sosfilt(channel, same).astype(np.float32)):
        if len(sample) < 6400:
            parser.error("Use at least 0.4 seconds of speech per sample.")
        value = extractor(sample, sampling_rate=16000, return_tensors="pt")
        embedding = encoder(**value).embeddings
        vectors.append(torch.nn.functional.normalize(embedding, dim=1))
    for name, vector in zip(("same", "different", "same_filtered"), vectors[1:]):
        print(name, round(float((vectors[0]*vector).sum()), 4))


if __name__ == "__main__":
    main()
