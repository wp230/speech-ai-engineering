"""Compare two pinned Korean-capable recognizers on short utterances."""
import argparse
import json
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import AutoModelForCTC, AutoProcessor, WhisperForConditionalGeneration

from text_scoring import error_count, normalized


CTC = ("kresnik/wav2vec2-large-xlsr-korean", "629c9a3501c10ba128bf3fa1eebb12af3be03f61")
WHISPER = ("openai/whisper-tiny", "169d4a4341b33bc18d8881c4b69c2e104e1cc0af")


@torch.inference_mode()
def transcribe_ctc(audios):
    name, revision = CTC
    processor = AutoProcessor.from_pretrained(name, revision=revision)
    model = AutoModelForCTC.from_pretrained(name, revision=revision).eval()
    results = []
    for audio in audios:
        inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
        ids = model(**inputs).logits.argmax(dim=-1)
        results.append({"frames": ids.shape[1], "text": processor.batch_decode(ids)[0]})
    return results


@torch.inference_mode()
def transcribe_whisper(audios):
    name, revision = WHISPER
    processor = AutoProcessor.from_pretrained(name, revision=revision)
    model = WhisperForConditionalGeneration.from_pretrained(name, revision=revision).eval()
    results = []
    for audio in audios:
        inputs = processor(audio, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
        outputs = {}
        for beams in (1, 3):
            ids = model.generate(**inputs, language="ko", task="transcribe", num_beams=beams,
                                 do_sample=False, max_new_tokens=128)
            outputs[f"beam_{beams}"] = processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
        results.append(outputs)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, nargs="+")
    parser.add_argument("--reference", help="Shared reference text for all input files")
    args = parser.parse_args()
    reference = normalized(args.reference) if args.reference is not None else None
    if reference == "":
        parser.error("Reference must contain at least one scored character")
    audios = []
    for path in args.audio:
        samples, rate = sf.read(path, dtype="float32", always_2d=True)
        if not 0 < len(samples) <= 30 * rate:
            parser.error(f"{path}: use one non-empty utterance of at most 30 seconds")
        factor = gcd(rate, 16000)
        audio = resample_poly(samples.mean(axis=1), 16000 // factor, rate // factor)
        if len(audio) < 400 or not np.isfinite(audio).all():
            parser.error(f"{path}: CTC needs at least 400 finite samples at 16 kHz")
        audios.append(audio)

    torch.set_num_threads(2)
    results = []
    for path, audio, ctc, whisper in zip(args.audio, audios, transcribe_ctc(audios),
                                         transcribe_whisper(audios), strict=True):
        result = {"sample_rate": 16000, "duration": len(audio)/16000, "ctc": ctc, "whisper": whisper}
        if len(audios) > 1:
            result["file"] = str(path)
        if reference is not None:
            hypotheses = {"ctc": ctc["text"], **whisper}
            result["reference_characters"] = len(reference)
            result["edits"] = {key: error_count(reference, normalized(hyp))
                               for key, hyp in hypotheses.items()}
        results.append(result)
    print(json.dumps(results[0] if len(results) == 1 else results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
