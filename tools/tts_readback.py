"""Transcribe saved English synthesis WAVs and compare them with requested text."""
import argparse
import json
from pathlib import Path
import re

import torch
from transformers import AutoProcessor, WhisperForConditionalGeneration

from compare_asr import WHISPER
from text_scoring import error_count
from transducer_trace import trace
from zipformer_features import read_16k


def words(text):
    return re.findall(r"[a-z]+(?:'[a-z]+)?|[0-9]+", text.casefold())


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path, help="Chapter 14 Zipformer model folder")
    parser.add_argument("--item", nargs=2, action="append", required=True, metavar=("TEXT", "WAV"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    name, rev = WHISPER
    processor = AutoProcessor.from_pretrained(name, revision=rev)
    model = WhisperForConditionalGeneration.from_pretrained(name, revision=rev).eval()
    rows = []
    for requested, filename in args.item:
        reference = words(requested)
        if not reference:
            parser.error("Supply an English reference with at least one word")
        wav = Path(filename)
        audio = read_16k(wav)
        paths = trace(args.model_dir, wav, [], beam_width=4)
        tokens = paths["beam"][0]["pieces"]
        zipformer = "".join(tokens).replace("▁", " ").strip()
        inp = processor(audio, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
        ids = model.generate(**inp, language="en", task="transcribe", do_sample=False,
                             num_beams=1, max_new_tokens=48)
        whisper = processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
        outputs = {"zipformer": zipformer, "whisper": whisper}
        rows.append({"reference": requested, "reference_words": len(reference),
                     "wav_sha256": paths["audio_sha256"], "samples_16k": len(audio),
                     "transcripts": outputs, "word_edits": {
                         key: error_count(reference, words(text)) for key, text in outputs.items()}})
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
