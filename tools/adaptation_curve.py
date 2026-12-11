"""Select a Whisper checkpoint on development recordings and test held-out voices and words."""
import argparse
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
from zipfile import ZipFile

import soundfile as sf
import torch
import transformers
from scipy.signal import resample_poly

from adapt_speaker import DIGEST, WORDS, encode, english_decoder, generate_text, number_loss, score_text
from compare_asr import WHISPER
from fleurs_example import EXAMPLES, recordings
from text_scoring import error_count, normalized


def split(digit, speaker, take):
    if speaker == "jackson" and digit < 5:
        if take in (0, 1, 2):
            return "registration"
        if take in (40, 41):
            return "development"
    if take in (48, 49):
        voice = "registered" if speaker == "jackson" else "other"
        vocabulary = "seen" if digit < 5 else "held"
        return voice + "_" + vocabulary


def load_inputs(archive, processor, model):
    groups = {}
    with ZipFile(archive) as z:
        for member in sorted(z.namelist()):
            name = PurePosixPath(member)
            if name.parent.name != "recordings":
                continue
            match = re.fullmatch(r"([0-9])_([a-z]+)_(\d+)\.wav", name.name)
            if not match:
                continue
            digit, speaker, take = match.groups()
            role = split(int(digit), speaker, int(take))
            if role is None:
                continue
            audio, rate = sf.read(io.BytesIO(z.read(member)), dtype="float32")
            if rate != 8000:
                raise ValueError(name)
            hidden, mask = encode(processor, model, resample_poly(audio, 2, 1))
            groups.setdefault(role, []).append((name.name, WORDS[int(digit)], hidden, mask))
    return groups


def transcriptions(entries, processor, model, language="en"):
    rows = []
    for name, reference, hidden, mask in entries:
        text = generate_text(processor, model, hidden, mask, language, 16 if language=="en" else 128)
        clean = score_text if language == "en" else normalized
        rows.append(dict(file=name, reference=reference, text=text,
                         edits=error_count(clean(reference), clean(text)), chars=len(clean(reference))))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path, help="New JSON report with splits, losses and transcripts")
    parser.add_argument("--korean-set", action="store_true", help="Also compare five fixed FLEURS sentences")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    if hashlib.sha256(args.archive.read_bytes()).hexdigest() != DIGEST:
        parser.error("Use the pinned FSDD ZIP from chapter 10")
    processor, model, block = english_decoder()
    groups = load_inputs(args.archive, processor, model)
    train = groups.pop("registration")
    dev = groups.pop("development")
    assert len(train) == 15 and len(dev) == 10 and sum(map(len, groups.values())) == 120
    if args.korean_set:
        probes = []
        for identifier, ref, wav in recordings(range(len(EXAMPLES))):
            audio, rate = sf.read(io.BytesIO(wav), dtype="float32")
            assert rate == 16000
            probes.append((str(identifier), ref, *encode(processor, model, audio)))
        groups["korean"] = probes
    report = dict(model=WHISPER, seed=19, lr=.0001, epochs=[0,1,2,4],
                  torch_version=str(torch.__version__), transformers_version=transformers.__version__,
                  trainable=sum(p.numel() for p in block.parameters()),
                  total=sum(p.numel() for p in model.parameters()),
                  registration=[r[0] for r in train], curve=[], tests={})
    optimizer = torch.optim.AdamW(block.parameters(), lr=report["lr"])
    states = {}
    for epoch in range(5):
        if epoch:
            for i in torch.randperm(len(train)).tolist():
                name, word, hidden, _ = train[i]
                optimizer.zero_grad()
                loss = number_loss(processor, model, word, hidden)
                loss.backward()
                optimizer.step()
        if epoch not in report["epochs"]:
            continue
        with torch.no_grad():
            losses = [float(number_loss(processor, model, word, h)) for _,word,h,_ in train]
        rows = transcriptions(dev, processor, model)
        report["curve"].append(dict(epoch=epoch, updates=epoch*len(train),
                                    registration_loss=sum(losses)/len(losses),
                                    development_edits=sum(r["edits"] for r in rows), development=rows))
        states[epoch] = deepcopy(block.state_dict())
        print("epoch", epoch, "mean registration loss", round(sum(losses)/len(losses),5),
              "development edits", sum(r["edits"] for r in rows), flush=True)
    selected = min(report["curve"], key=lambda r: (r["development_edits"],r["epoch"]))["epoch"]
    report["selected"] = selected
    for epoch in sorted({0, selected}):
        block.load_state_dict(states[epoch])
        report["tests"][str(epoch)] = {
            role: transcriptions(entries, processor, model, "ko" if role=="korean" else "en")
            for role, entries in sorted(groups.items())}
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2, ensure_ascii=False, allow_nan=False)
        out.write("\n")
    print("selected epoch", selected, "test files per group",
          {k:len(v) for k,v in report["tests"]["0"].items()})


if __name__ == "__main__":
    main()
