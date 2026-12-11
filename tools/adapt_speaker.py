"""Adapt the last Whisper decoder block to a speaker's English number words."""
import argparse
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path, PurePosixPath

import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import AutoProcessor, WhisperForConditionalGeneration
from transformers.modeling_outputs import BaseModelOutput

from compare_asr import WHISPER
from text_scoring import WORDS, error_count, normalized, score_text
from fleurs_example import EXAMPLES, recordings

DIGEST = "beaca4fb849cad13103b2cffba913b3d7fdb5f15222da4ddd07187b3c38a757a"


def english_decoder():
    torch.manual_seed(19)
    torch.set_num_threads(2)
    name, revision = WHISPER
    processor = AutoProcessor.from_pretrained(name, revision=revision)
    model = WhisperForConditionalGeneration.from_pretrained(name, revision=revision).eval()
    processor.tokenizer.set_prefix_tokens(language="english", task="transcribe", predict_timestamps=False)
    model.requires_grad_(False)
    block = model.model.decoder.layers[-1]
    block.requires_grad_(True)
    return processor, model, block


@torch.no_grad()
def encode(processor, model, audio):
    inputs = processor(audio, sampling_rate=16000, return_attention_mask=True, return_tensors="pt")
    hidden = model.model.encoder(inputs.input_features).last_hidden_state
    return hidden, inputs.attention_mask


@torch.no_grad()
def generate_text(processor, model, hidden, mask, language, max_tokens):
    ids = model.generate(encoder_outputs=BaseModelOutput(last_hidden_state=hidden),
                         attention_mask=mask, language=language, task="transcribe",
                         do_sample=False, max_new_tokens=max_tokens)
    return processor.batch_decode(ids, skip_special_tokens=True)[0].strip()


def number_loss(processor, model, word, hidden):
    labels = processor.tokenizer(" "+word, return_tensors="pt").input_ids[:,1:]
    return model(encoder_outputs=BaseModelOutput(last_hidden_state=hidden),
                 labels=labels, use_cache=False).loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="FSDD archive used in chapter 10")
    probe = parser.add_mutually_exclusive_group()
    probe.add_argument("--korean-wav", type=Path, help="Optional original chapter 15 FLEURS WAV")
    probe.add_argument("--korean-set", action="store_true", help="Score the first five Korean validation rows")
    args = parser.parse_args()
    contents = args.archive.read_bytes()
    if hashlib.sha256(contents).hexdigest() != DIGEST:
        parser.error("Use the unmodified chapter 10 archive")
    processor, model, block = english_decoder()
    train, test = [], []
    with zipfile.ZipFile(io.BytesIO(contents)) as archive, torch.no_grad():
        for member in sorted(archive.namelist()):
            file = PurePosixPath(member).name
            match = re.fullmatch(r"([0-9])_jackson_(\d+)\.wav", file)
            if not match:
                continue
            digit, take = map(int, match.groups())
            if take not in (0, 1, 2, 48, 49):
                continue
            audio, rate = sf.read(io.BytesIO(archive.read(member)), dtype="float32")
            assert rate == 8000
            hidden, mask = encode(processor, model, resample_poly(audio, 2, 1))
            entry = (file, WORDS[digit], hidden, mask)
            (train if take < 3 else test).append(entry)
    assert (len(train),len(test)) == (30,20)

    @torch.no_grad()
    def evaluate():
        results = []
        model.eval()
        for file, word, hidden, mask in test:
            text = generate_text(processor, model, hidden, mask, "en", 16)
            results.append((file, word, text, error_count(word, score_text(text))))
        return results

    probes = []
    if args.korean_set:
        probes = list(recordings(range(len(EXAMPLES))))
    elif args.korean_wav:
        wav = args.korean_wav.read_bytes()
        if hashlib.sha256(wav).hexdigest() != EXAMPLES[1][1]:
            parser.error("--korean-wav must be the original chapter 15 WAV")
        probes.append((EXAMPLES[1][0], "가나안에는 큰 숲이 없었기 때문에 나무가 무척 비쌌다", wav))

    @torch.no_grad()
    def korean_probe(reference, wav):
        audio, rate = sf.read(io.BytesIO(wav), dtype="float32")
        inputs = processor(audio, sampling_rate=rate, return_attention_mask=True, return_tensors="pt")
        ids = model.generate(**inputs, language="ko", task="transcribe", do_sample=False, max_new_tokens=128)
        text = processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
        ref = normalized(reference)
        return dict(text=text, edits=error_count(ref, normalized(text)), chars=len(ref))

    before = evaluate()
    korean_before = [korean_probe(ref, wav) for _, ref, wav in probes]
    optimizer = torch.optim.AdamW(block.parameters(), lr=0.0001)
    # The split, epoch count, and learning rate are fixed before scoring.
    for _ in range(2):
        for ix in torch.randperm(len(train)).tolist():
            _, word, hidden, _ = train[ix]
            loss = number_loss(processor, model, word, hidden)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    after = evaluate()
    for (identifier, ref, wav), previous in zip(probes, korean_before):
        print(json.dumps(dict(id=identifier, reference=ref, korean_before=previous,
                              korean_after=korean_probe(ref, wav)), ensure_ascii=False))
    chars = sum(len(word) for _,word,_,_ in before)
    for old,new in zip(before,after):
        print(json.dumps(dict(file=old[0], target=old[1], before=old[2], after=new[2],
                              edits_before=old[3], edits_after=new[3]), ensure_ascii=False))
    print(json.dumps(dict(chars=chars, before=sum(r[3] for r in before),
                          after=sum(r[3] for r in after), train=len(train), test=len(test))))


if __name__ == "__main__":
    main()
