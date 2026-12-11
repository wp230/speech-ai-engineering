"""Check whether stored Whisper encoder outputs preserve a decoder update on one FSDD item."""

import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import soundfile as sf
import torch
from adapt_speaker import DIGEST, english_decoder, number_loss
from compare_asr import WHISPER
from scipy.signal import resample_poly


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive", type=Path, help="Pinned FSDD archive from chapter 10"
    )
    args = parser.parse_args()
    if hashlib.sha256(args.archive.read_bytes()).hexdigest() != DIGEST:
        parser.error("Use the chapter 10 archive without repackaging")
    name = "0_jackson_0.wav"
    with ZipFile(args.archive) as archive:
        (member,) = [p for p in archive.namelist() if PurePosixPath(p).name == name]
        audio, rate = sf.read(io.BytesIO(archive.read(member)), dtype="float32")
    if rate != 8000:
        raise ValueError("Expected the 8 kHz source recording")
    x = resample_poly(audio, 2, 1)
    altered = x.copy()
    begin, end = len(x) // 3, 2 * len(x) // 3
    altered[begin:end] = 0
    processor, model, block = english_decoder()

    def features(samples):
        return processor(
            samples, sampling_rate=16000, return_tensors="pt"
        ).input_features

    original, muted = features(x), features(altered)
    with torch.no_grad():
        cached = model.model.encoder(original).last_hidden_state
    labels = processor.tokenizer(" zero", return_tensors="pt").input_ids[:, 1:]

    def compare(feature):
        model.zero_grad(set_to_none=True)
        fresh = model(input_features=feature, labels=labels, use_cache=False).loss
        fresh.backward()
        grads = [p.grad.clone() for p in block.parameters()]
        model.zero_grad(set_to_none=True)
        reused = number_loss(processor, model, "zero", cached)
        reused.backward()
        max_delta = max(
            (p.grad - g).abs().max().item() for p, g in zip(block.parameters(), grads)
        )
        return dict(
            fresh_loss=fresh.item(),
            reused_loss=reused.item(),
            max_gradient_difference=max_delta,
        )

    result = dict(
        model=WHISPER,
        file=name,
        samples_16k=len(x),
        muted_range=[begin, end],
        features_shape=list(original.shape),
        hidden_shape=list(cached.shape),
        element_bytes=cached.element_size(),
        hidden_bytes=cached.nbytes,
        before_update=compare(original),
    )
    optimizer = torch.optim.AdamW(block.parameters(), lr=0.0001)
    optimizer.step()
    result["after_decoder_update"] = compare(original)
    result["changed_audio_with_old_cache"] = compare(muted)
    for key in ("before_update", "after_decoder_update"):
        row = result[key]
        assert (
            abs(row["fresh_loss"] - row["reused_loss"]) < 1e-6
            and row["max_gradient_difference"] < 1e-6
        )
    assert result["changed_audio_with_old_cache"]["max_gradient_difference"] > 1e-6
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
