"""Resynthesize a recording and synthesize its English text with one vocoder."""
import argparse
import json
from math import gcd
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import torch
from transformers import SpeechT5Processor, SpeechT5ForTextToSpeech, SpeechT5HifiGan


def draw_attention(trace, path):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(7.1, 3.5), layout="constrained")
    axes = fig.subplots(1, 2, sharey=True)
    labels = ["start" if token == "▁" else token for token in trace["tokens"]]
    for index, ax in enumerate(axes):
        weights = trace[f"last_layer_head_{index}"]
        im = ax.imshow(weights, origin="lower", aspect="auto", vmin=0, vmax=1, cmap="cividis")
        ax.set(xticks=range(len(labels)), xticklabels=labels, xlabel="Input token",
               yticks=range(len(weights)), yticklabels=range(1,len(weights)+1), title=f"Last layer, head {index}")
    axes[0].set_ylabel("Decoder step")
    fig.colorbar(im, ax=axes, label="Attention weight", shrink=.9)
    fig.savefig(path,dpi=170)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("text", help="English text spoken in the recording")
    parser.add_argument("output", type=Path, help="New output directory")
    parser.add_argument("--speaker-vector", type=Path, help="Local 512-value SpeechBrain x-vector from enroll_voice.py")
    parser.add_argument("--check-mel", action="store_true",
                        help="Analyze each written WAV with the original Mel extractor")
    parser.add_argument("--trace", action="store_true", help="Save stop scores and cross-attention for a single example")
    parser.add_argument("--stop-threshold", type=float, default=.5, help="Decoder stopping threshold")
    args = parser.parse_args()
    if not 0 <= args.stop_threshold <= 1:
        parser.error("--stop-threshold must be between 0 and 1")
    if args.output.exists():
        parser.error("Choose a new output directory")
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
    if args.trace:
        stop_scores = []
        def capture_stop(module, inputs, logits):
            stop_scores.append(logits[0].sigmoid().tolist())
        hook = model.speech_decoder_postnet.prob_out.register_forward_hook(capture_stop)
        try:
            predicted, weights = model.generate_speech(tokens, condition, threshold=args.stop_threshold,
                                                       output_cross_attentions=True)
        finally:
            hook.remove()
    else:
        predicted = model.generate_speech(tokens, condition, threshold=args.stop_threshold)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        stage = Path(temp) / "audio"
        stage.mkdir()
        if args.trace:
            trace = dict(model=synth, revision=rev, threshold=args.stop_threshold, seed=11,
                         reduction_factor=model.config.reduction_factor, mel_frames=len(predicted),
                         tokens=processor.tokenizer.convert_ids_to_tokens(tokens[0].tolist()),
                         attention_shape=list(weights.shape), last_layer_head_0=weights[-1,0].tolist(),
                         last_layer_head_1=weights[-1,1].tolist(), stop_scores=stop_scores)
            (stage / "trace.json").write_text(json.dumps(trace,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
            draw_attention(trace, stage / "attention.png")
        for name, mel in [("measured", measured), ("predicted", predicted)]:
            samples = vocoder(mel).cpu().numpy().reshape(-1)
            if samples.size == 0 or not np.isfinite(samples).all():
                raise ValueError("Invalid waveform")
            path = stage / f"{name}.wav"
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
        stage.rename(args.output)


if __name__ == "__main__":
    main()
