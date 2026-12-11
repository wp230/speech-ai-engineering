"""Resynthesize a recording and synthesize its English text with one vocoder."""
import argparse
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import torch
from transformers import SpeechT5Processor, SpeechT5ForTextToSpeech, SpeechT5HifiGan


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("text", help="English text spoken in the recording")
    parser.add_argument("output", type=Path, help="New output directory")
    parser.add_argument("--speaker-vector", type=Path, help="Local 512-value SpeechBrain x-vector from enroll_voice.py")
    parser.add_argument("--check-mel", action="store_true",
                        help="Analyze each written WAV with the original Mel extractor")
    args = parser.parse_args()
    # Chapter 23 uses a constant baseline. Chapter 24 replaces only this input.
    condition = torch.nn.functional.normalize(torch.ones(1, 512))
    if args.speaker_vector:
        try:
            vector = np.load(args.speaker_vector, allow_pickle=False)
        except (OSError, ValueError) as error:
            parser.error(f"Could not read the enrollment vector: {error}")
        if (not isinstance(vector, np.ndarray) or vector.shape != (512,)
                or vector.dtype.kind != "f" or not np.isfinite(vector).all()
                or not np.isclose(np.linalg.norm(vector), 1., atol=1e-4)):
            parser.error("Use a finite unit-length (512,) vector from enroll_voice.py")
        condition = torch.from_numpy(vector.astype(np.float32)).unsqueeze(0)
    torch.manual_seed(11)
    torch.set_num_threads(2)
    synth = "microsoft/speecht5_tts"
    rev = "30fcde30f19b87502b8435427b5f5068e401d5f6"
    processor = SpeechT5Processor.from_pretrained(synth, revision=rev)
    model = SpeechT5ForTextToSpeech.from_pretrained(synth, revision=rev).eval()
    vocoder = SpeechT5HifiGan.from_pretrained("microsoft/speecht5_hifigan",
        revision="bb6f429406e86a9992357a972c0698b22043307d").eval()
    data, rate = sf.read(args.wav, dtype="float32", always_2d=True)
    factor = gcd(rate, 16000)
    audio = resample_poly(data.mean(axis=1), 16000//factor, rate//factor)
    measured = processor(audio_target=audio, sampling_rate=16000, return_tensors="pt").input_values[0]
    tokens = processor(text=args.text, return_tensors="pt").input_ids
    predicted = model.generate_speech(tokens, condition)
    args.output.mkdir(exist_ok=False, parents=True)
    for name, mel in [("measured", measured), ("predicted", predicted)]:
        samples = vocoder(mel).cpu().numpy().reshape(-1)
        if samples.size == 0 or not np.isfinite(samples).all():
            raise ValueError("Invalid waveform")
        path = args.output / f"{name}.wav"
        sf.write(path, np.clip(samples, -1, 1), 16000)
        print(name, tuple(mel.shape), samples.size, round(samples.size/16000, 3))
        if args.check_mel:
            saved, rate = sf.read(path, dtype="float32")
            rebuilt = processor(audio_target=saved, sampling_rate=rate,
                                return_tensors="pt").input_values[0]
            if rebuilt.shape != (len(mel) + 1, mel.shape[1]):
                raise ValueError(f"Unexpected reanalysis frame grid: {tuple(rebuilt.shape)}")
            # Both feature sequences start at the same frame center (sample zero).
            by_frame = (mel - rebuilt[:len(mel)]).abs().mean(dim=1)
            worst = int(by_frame.argmax())
            print(f"  reanalysis_frames={len(rebuilt)} paired={len(by_frame)} "
                  f"mean_abs={float(by_frame.mean()):.4f} "
                  f"worst_frame={worst} worst_abs={float(by_frame[worst]):.4f}")


if __name__ == "__main__":
    main()
