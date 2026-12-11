"""Compare a speaker pair across a simulated and optionally a recorded channel."""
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


def load_encoder():
    model = "microsoft/wavlm-base-plus-sv"
    revision = "feb593a6c23c1cc3d9510425c29b0a14d2b07b1e"
    extractor = AutoFeatureExtractor.from_pretrained(model, revision=revision)
    encoder = WavLMForXVector.from_pretrained(model, revision=revision).eval()
    return extractor, encoder


def normalized_embedding(sample, extractor, encoder):
    value = extractor(sample, sampling_rate=16000, return_tensors="pt")
    return torch.nn.functional.normalize(encoder(**value).embeddings, dim=1)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("enroll", "same", "different"):
        parser.add_argument(key)
    parser.add_argument("--other-mic", help="Same test utterance recorded by the second microphone")
    args = parser.parse_args()
    extractor, encoder = load_encoder()
    torch.set_num_threads(2)
    enroll, same, different = [signal(p) for p in (args.enroll, args.same, args.different)]
    channel = butter(4, [350, 2000], btype="bandpass", fs=16000, output="sos")
    signals = {"enroll": enroll, "same": same, "different": different,
               "same_filtered": sosfilt(channel, same).astype(np.float32)}
    if args.other_mic:
        signals["other_mic"] = signal(args.other_mic)
    vectors = {}
    for label, sample in signals.items():
        if len(sample) < 6400:
            parser.error("Use at least 0.4 seconds of speech per sample.")
        vectors[label] = normalized_embedding(sample, extractor, encoder)
    enrollment = vectors.pop("enroll")
    for name, vector in vectors.items():
        print(name, round(float((enrollment*vector).sum()), 4))


if __name__ == "__main__":
    main()
