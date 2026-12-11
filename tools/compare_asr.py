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


def read_mono_16k(path):
    samples, rate = sf.read(path, dtype="float32", always_2d=True)
    if not 0 < len(samples) <= 30 * rate:
        raise ValueError(f"{path}: use one non-empty utterance of at most 30 seconds")
    factor = gcd(rate, 16000)
    audio = resample_poly(samples.mean(axis=1), 16000 // factor, rate // factor)
    if len(audio) < 400 or not np.isfinite(audio).all():
        raise ValueError(f"{path}: CTC needs at least 400 finite samples at 16 kHz")
    return audio


@torch.inference_mode()
def transcribe_ctc(audios, keep_ids):
    name, revision = CTC
    processor = AutoProcessor.from_pretrained(name, revision=revision)
    model = AutoModelForCTC.from_pretrained(name, revision=revision).eval()
    results = []
    for audio in audios:
        inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
        ids = model(**inputs).logits.argmax(dim=-1)
        output = {"frames": ids.shape[1], "text": processor.batch_decode(ids)[0]}
        if keep_ids:
            output["frame_ids"] = ids[0].tolist()
        results.append(output)
    return results


@torch.inference_mode()
def transcribe_whisper(audios, keep_ids):
    name, revision = WHISPER
    processor = AutoProcessor.from_pretrained(name, revision=revision)
    model = WhisperForConditionalGeneration.from_pretrained(name, revision=revision).eval()
    results = []
    for audio in audios:
        inputs = processor(audio, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
        outputs, token_ids = {}, {}
        for beams in (1, 3):
            ids = model.generate(**inputs, language="ko", task="transcribe", num_beams=beams,
                                 do_sample=False, max_new_tokens=128)
            key = f"beam_{beams}"
            outputs[key] = processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
            if keep_ids:
                token_ids[key] = ids[0].tolist()
        results.append((outputs, token_ids))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, nargs="+")
    parser.add_argument("--reference", help="Shared reference text for all input files")
    parser.add_argument("--token-ids", action="store_true",
                        help="Include the CTC frame path and generated Whisper IDs for auditing")
    args = parser.parse_args()
    reference = normalized(args.reference) if args.reference is not None else None
    if reference == "":
        parser.error("Reference must contain at least one scored character")
    audios = []
    for path in args.audio:
        try:
            audio = read_mono_16k(path)
        except ValueError as error:
            parser.error(str(error))
        audios.append(audio)

    torch.set_num_threads(2)
    results = []
    ctc_results = transcribe_ctc(audios, args.token_ids)
    whisper_results = transcribe_whisper(audios, args.token_ids)
    for path, audio, ctc, (whisper, token_ids) in zip(args.audio, audios, ctc_results,
                                                       whisper_results, strict=True):
        result = {"sample_rate": 16000, "duration": len(audio)/16000, "ctc": ctc, "whisper": whisper}
        if args.token_ids:
            result["whisper_token_ids"] = token_ids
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
