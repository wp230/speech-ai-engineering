"""Measure adaptive echo cancellation in a controlled mixture of two utterances."""
import argparse
from pathlib import Path

import numpy as np
from scipy.io import wavfile


def read_clip(path):
    rate, samples = wavfile.read(path)
    if rate != 16000 or samples.dtype != np.int16 or samples.ndim != 1:
        raise ValueError("Expected mono 16 kHz PCM16 WAV")
    if len(samples) < 4 * rate:
        raise ValueError("Include at least four seconds of audio")
    return samples[rate:4 * rate].astype(np.float64) / 32768


def track(playback, mic, adapt):
    taps = 32
    weights = np.zeros(taps)
    history = np.lib.stride_tricks.sliding_window_view(
        np.pad(playback, (taps - 1, 0)), taps)[:, ::-1]
    output = np.empty_like(mic)
    for n, x in enumerate(history):
        output[n] = mic[n] - weights @ x
        if adapt[n]:
            weights += 0.25 * output[n] * x / (1e-6 + x @ x)
    return output


def experiment(playback, speech, move_path=False):
    second = 16000
    path = np.zeros(32)
    path[[4, 21]] = [0.55, -0.2]
    echo = np.convolve(playback, path)[:len(playback)]
    if move_path:
        moved = np.roll(path, 4)
        echo[second:] = np.convolve(playback, moved)[second:len(playback)]
    near = np.zeros_like(echo)
    near[second:2 * second] = speech[second:2 * second]
    mic = echo + near
    # The fixed schedule is known in this laboratory mixture.
    time = np.arange(len(echo))
    for label, adapt in (("always", time >= 0),
                         ("hold", (time < second) | (time >= 2 * second))):
        output = track(playback, mic, adapt)
        for segment in range(3):
            window = slice(segment * second, (segment + 1) * second)
            error = output[window] - near[window]
            power_in = np.mean(echo[window] ** 2)
            power_out = np.mean(error ** 2)
            if power_in <= 0 or power_out <= 0:
                raise ValueError("Choose playback with audible speech in all three intervals")
            yield label, segment, 10 * np.log10(power_in / power_out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("playback", type=Path)
    parser.add_argument("near", type=Path)
    parser.add_argument("--move-path", action="store_true",
                        help="Delay both echoes by four more samples after one second")
    args = parser.parse_args()
    for label, segment, improvement in experiment(
            read_clip(args.playback), read_clip(args.near), args.move_path):
        print(f"{label} {segment}-{segment + 1} s  {improvement:.3f} dB")
