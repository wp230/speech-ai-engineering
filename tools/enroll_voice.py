# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = [
#   "torch==2.8.0", "torchaudio==2.8.0", "speechbrain==1.1.2",
#   "soundfile==0.14.0", "huggingface-hub==0.36.0",
# ]
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# [tool.uv.sources]
# torch = [{ index = "pytorch-cpu", marker = "sys_platform == 'win32' or sys_platform == 'linux'" }]
# torchaudio = [{ index = "pytorch-cpu", marker = "sys_platform == 'win32' or sys_platform == 'linux'" }]
# ///
"""Create a local SpeechT5 speaker condition from a recording authorized for synthesis."""
import argparse
from math import gcd
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download
import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
from speechbrain.inference.classifiers import EncoderClassifier
from speechbrain.utils.fetching import LocalStrategy
import torch


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("output", type=Path, help="New .npy speaker vector")
    args = parser.parse_args()
    samples, sr = sf.read(args.wav, dtype="float32", always_2d=True)
    mono = samples.mean(axis=1)
    if not len(mono) or not np.isfinite(mono).all() or np.ptp(mono) == 0:
        parser.error("The reference has no usable signal")
    divisor = gcd(sr, 16000)
    signal = resample_poly(mono, 16000 // divisor, sr // divisor)
    if len(signal) < 8000:
        parser.error("Use at least half a second of recorded speech")
    torch.set_num_threads(2)
    source = Path(snapshot_download("speechbrain/spkrec-xvect-voxceleb",
        revision="56895a2df401be4150a159f3a1c653f00051d477",
        allow_patterns=["*.ckpt", "hyperparams.yaml", "label_encoder.txt"]))
    with TemporaryDirectory() as scratch:
        encoder = EncoderClassifier.from_hparams(
            source=str(source), savedir=scratch,
            overrides={"pretrained_path": source.as_posix()},
            local_strategy=LocalStrategy.COPY)
        torch.manual_seed(11)
        vector = encoder.encode_batch(torch.from_numpy(signal).unsqueeze(0))
        vector = torch.nn.functional.normalize(vector.reshape(-1), dim=0)
    if vector.shape != (512,) or not torch.isfinite(vector).all() or vector.norm() == 0:
        raise ValueError("Invalid speaker vector")
    with args.output.open("xb") as dest:
        np.save(dest, vector.cpu().numpy(), allow_pickle=False)
    print(args.output, tuple(vector.shape), "norm", round(float(vector.norm()), 6))


if __name__ == "__main__":
    main()
