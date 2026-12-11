"""Trace a pinned offline Zipformer on one utterance and compare token paths."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
import onnxruntime as ort
from scipy.special import log_softmax, logsumexp


from zipformer_features import filterbank, read_16k


MODEL_URL = ("https://huggingface.co/csukuangfj/sherpa-onnx-zipformer-small-en-2023-06-26/"
             "resolve/e8add5377a6cb7b629b5a0e08d6afe7a73442814/")
HASHES = {
    "encoder-epoch-99-avg-1.onnx": "6d9e1e0907a950567705304e1c3f9d8e8fb8a16ff6017e4a7ba53493eaddd4aa",
    "decoder-epoch-99-avg-1.onnx": "1621a13eaa7f6fc52380f025ee2a6a05b56a87754ab5a0f4f580a3928f3467a2",
    "joiner-epoch-99-avg-1.onnx": "8d77c92e2ca649e0a5d2b7d27276c65421b90c523d9318b73523276e7f6b3e0f",
    "tokens.txt": "49e3c2646595fd907228b3c6787069658f67b17377c60aeb8619c4551b2316fb",
}


def fetch_weights(folder, hashes=HASHES):
    folder.mkdir(parents=True, exist_ok=True)
    for name, expected in hashes.items():
        dest = folder / name
        if dest.exists():
            continue  # trace verifies existing files before loading any model.
        with NamedTemporaryFile(dir=folder, delete=False) as tmp:
            path = Path(tmp.name)
        try:
            with urlopen(MODEL_URL + name, timeout=60) as source, path.open("wb") as handle:
                copyfileobj(source, handle)
            if sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Unexpected download: {name}")
            path.replace(dest)
        finally:
            path.unlink(missing_ok=True)


def path_score(blank, label, advance):
    """Log totals; emitting consumes a frame only if advance == 1."""
    t_max, states = blank.shape
    alpha = np.full((t_max + 1, states), -np.inf)
    alpha[0, 0] = 0.
    for t in range(t_max):
        for u in range(states):
            mass = alpha[t, u]
            alpha[t+1, u] = np.logaddexp(alpha[t+1, u], mass + blank[t, u])
            if u+1 < states:
                alpha[t+advance, u+1] = np.logaddexp(alpha[t+advance, u+1], mass + label[t, u])
    return float(alpha[-1, -1])


def check_weights(folder, hashes):
    for name, expected in hashes.items():
        if sha256((folder / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected model file: {name}")


def read_pieces(folder):
    pieces = {}
    for line in (folder / "tokens.txt").read_text(encoding="utf-8").splitlines():
        piece, i = line.split()
        if int(i) < 500:  # The two FST disambiguation symbols have no joiner logits.
            pieces[piece] = int(i)
    return pieces


def session(path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def encode(encoder, fbank):
    encoded, lengths = encoder.run(None, {"x": fbank[None], "x_lens": np.array([len(fbank)], np.int64)})
    return encoded[0, :int(lengths[0])]


class TextDecoder:
    def __init__(self, decoder, joiner, pieces):
        self.decoder = decoder
        self.joiner = joiner
        self.predictions = {}
        self.names = {i: piece for piece, i in pieces.items()}
        self.blank = pieces["<blk>"]
        self.unk = pieces["<unk>"]
        self.initial = (-1, self.blank)

    def prediction(self, context):
        if context not in self.predictions:
            out, = self.decoder.run(None, {"y": np.array([context], dtype=np.int64)})
            self.predictions[context] = out[0]
        return self.predictions[context]

    def joined(self, encoder_batch, decoder_batch):
        logits, = self.joiner.run(None, {"encoder_out": encoder_batch, "decoder_out": decoder_batch})
        return log_softmax(logits.astype(np.float64), axis=1)

    def greedy(self, frames):
        context = self.initial
        emitted = []
        for t, frame in enumerate(frames):
            best = int(self.joined(frame[None], self.prediction(context)[None])[0].argmax())
            if best not in (self.blank, self.unk):
                emitted.append([t, self.names[best]])
                context = (context[1], best)
        return emitted


def trace(folder, audio_path, candidates, beam_width):
    check_weights(folder, HASHES)
    pieces = read_pieces(folder)
    for target in candidates:
        if not target or len(target) > 32 or any(p not in pieces or p.startswith("<") for p in target):
            raise ValueError("Use 1 to 32 known text pieces per target")
    encoder, decoder, joiner = [session(folder / f"{role}-epoch-99-avg-1.onnx")
                                for role in ("encoder", "decoder", "joiner")]
    fbank = filterbank(read_16k(audio_path))
    frames = encode(encoder, fbank)
    search = TextDecoder(decoder, joiner, pieces)
    emitted = search.greedy(frames)
    initial, blank, names = search.initial, search.blank, search.names
    active = {(): 0.0}
    allowed = [i for piece, i in pieces.items() if not piece.startswith("<")]
    for frame in frames:
        batch = np.stack([search.prediction((initial + prefix)[-2:]) for prefix in active])
        rows = search.joined(np.repeat(frame[None], len(batch), axis=0), batch)
        expanded = {}
        for (prefix, total), row in zip(active.items(), rows, strict=True):
            stay = total + row[blank]
            expanded[prefix] = np.logaddexp(expanded.get(prefix, -np.inf), stay)
            for i in allowed:
                extended = prefix + (i,)
                mass = total + row[i]
                expanded[extended] = np.logaddexp(expanded.get(extended, -np.inf), mass)
        active = dict(sorted(expanded.items(), key=lambda item: (-item[1], item[0]))[:beam_width])
    beam = [{"pieces": [names[i] for i in prefix], "retained_logp": float(total)}
            for prefix, total in active.items()]

    scores = {}
    def log_probs(context):
        if context not in scores:
            batch = np.repeat(search.prediction(context)[None], len(frames), axis=0)
            scores[context] = search.joined(frames, batch)
        return scores[context]

    results = []
    for target in candidates:
        context = initial
        blanks, labels = [], []
        for piece in target:
            p = log_probs(context)
            blanks.append(p[:, blank])
            labels.append(p[:, pieces[piece]])
            context = (context[1], pieces[piece])
        blanks.append(log_probs(context)[:, blank])
        b, y = np.column_stack(blanks), np.column_stack(labels)
        row = {"pieces": target, "regular_logp": path_score(b, y, 0), "diagonal_logp": path_score(b, y, 1)}
        if len(target) == 1:
            # One label: blanks before it, then blanks under the new history.
            left = np.r_[0., np.cumsum(b[:-1, 0])]
            right = np.cumsum(b[::-1, 1])[::-1]
            paths = left + y[:, 0] + right
            np.testing.assert_allclose(logsumexp(paths), row["regular_logp"], atol=1e-8)
            t = int(np.argmax(paths))
            row.update(peak_frame=t, peak_path_share=float(np.exp(paths[t] - logsumexp(paths))),
                       before_blank_logp=float(b[t, 0]), after_blank_logp=float(b[t, 1]),
                       piece_logp=float(y[t, 0]))
        results.append(row)
    return {"audio_sha256": sha256(audio_path.read_bytes()).hexdigest(), "feature_shape": list(fbank.shape),
            "encoder_shape": list(frames.shape), "greedy_events": emitted, "beam_width": beam_width, "beam": beam, "targets": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--pieces", action="append", help="Space-separated token pieces for one target")
    parser.add_argument("--fetch", action="store_true", help="Download missing pinned model files")
    parser.add_argument("--beam", type=int, choices=range(1, 17), default=4)
    args = parser.parse_args()
    targets = [s.split() for s in (args.pieces or ["▁TWO", "▁T W O", "▁TO", "▁HE RE"])]
    if args.fetch:
        fetch_weights(args.model_dir)
    data = trace(args.model_dir, args.wav, targets, args.beam)
    # A diagonal path may not exist when there are more labels than frames.
    for row in data["targets"]:
        for key in ("regular_logp", "diagonal_logp"):
            if row[key] == -np.inf:
                row[key] = None
    print(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
