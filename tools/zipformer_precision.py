"""Evaluate each combination of the published FP32 and INT8 transducer graphs."""
import argparse
import csv
from hashlib import sha256
from io import BytesIO
from itertools import product
from pathlib import Path
from time import perf_counter_ns
from zipfile import ZipFile

import numpy as np

from digit_dtw import FSDD_SHA
from text_scoring import WORDS, score_text
from transducer_trace import HASHES, TextDecoder, check_weights, encode, fetch_weights, read_pieces, session
from zipformer_features import filterbank, read_16k


INT8 = {
    "encoder-epoch-99-avg-1.int8.onnx": "3a6ac78a31cc2c60ca8c1e2e2f43c878fbbcaf051ada4900e0a42ef8ba53d375",
    "decoder-epoch-99-avg-1.int8.onnx": "f462ab9189ba6f9b2658774e6bf3d651913de54a3833655dc5e093e2f5e4c2b6",
    "joiner-epoch-99-avg-1.int8.onnx": "6b183b6ec656e4d3ca6b86d0aeca992dac14df80aae6b416d7c068d0ff2bd4d7",
}
CASES = ["".join(bits) for bits in product("FQ", repeat=3)]


def compare_first(frames, other_frames, first, second):
    context = first.initial
    for t, (a, b) in enumerate(zip(frames, other_frames, strict=True)):
        scores = [d.joined(frame[None], d.prediction(context)[None])[0]
                  for d, frame in ((first, a), (second, b))]
        ids = [int(np.argmax(row)) for row in scores]
        if ids[0] != ids[1]:
            print("first different winner", t, "shared history", context)
            for row in scores:
                top = np.argsort(-row)[:2]
                print([(first.names[i], round(float(row[i]), 5)) for i in top])
            return
        if ids[0] not in (first.blank, first.unk):
            context = context[1], ids[0]
    print("All winners identical")


def probe_input(features, parts, searches):
    # Coarse grid gives a portable comparison point after the feature extractor.
    for scale in (8, 16):
        grid = np.rint(features.astype(np.float64) * scale).astype("<i2")
        locked = grid.astype(np.float32) / scale
        print("probe scale", scale, "int16 SHA-256", sha256(grid.tobytes()).hexdigest(), "shape", grid.shape)
        states = {v: encode(parts["encoder", v], locked) for v in "FQ"}
        for v, frames in states.items():
            print("probe", v*3, "first encoder values", frames[0, :4].tolist(),
                  "events", searches[v, v].greedy(frames))
        compare_first(states["F"], states["Q"], searches["F", "F"], searches["Q", "Q"])


def benchmark(features_by_file, parts, searches, output):
    rows = []
    for repeat in range(4):
        for index, (name, features) in enumerate(features_by_file):
            order = "FQ" if (repeat + index) % 2 == 0 else "QF"
            for version in order:
                decoder = searches[version, version]
                decoder.predictions.clear()
                start = perf_counter_ns()
                frames = encode(parts["encoder", version], features)
                middle = perf_counter_ns()
                decoder.greedy(frames)
                end = perf_counter_ns()
                rows.append({"file": name, "pass": repeat+1, "version": version*3,
                             "encoder_ns": middle-start, "search_ns": end-middle, "total_ns": end-start})
    with output.open("x", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for version in ("FFF", "QQQ"):
        subset = [r for r in rows if r["version"] == version]
        print(version, "ms median, p95: encoder, search, total")
        for key in ("encoder_ns", "search_ns", "total_ns"):
            print(key, np.round(np.percentile([r[key] for r in subset], [50, 95]) / 1e6, 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--csv", type=Path, help="New file for the 180 sets of paired transcripts")
    parser.add_argument("--timings", type=Path, help="New CSV for four interleaved warm CPU passes, FFF vs QQQ")
    parser.add_argument("--inspect", metavar="WAV", help="Show first changed decision between FFF and QQQ")
    args = parser.parse_args()
    if sha256(args.archive.read_bytes()).hexdigest() != FSDD_SHA:
        parser.error("Use the pinned FSDD archive from chapter 10")
    hashes = {**HASHES, **INT8}
    if args.fetch:
        fetch_weights(args.model_dir, hashes)
    check_weights(args.model_dir, hashes)
    pieces = read_pieces(args.model_dir)
    parts = {}
    sizes = {}
    for role in ("encoder", "decoder", "joiner"):
        for version, extension in (("F", ".onnx"), ("Q", ".int8.onnx")):
            path = args.model_dir / f"{role}-epoch-99-avg-1{extension}"
            parts[role, version] = session(path)
            sizes[role, version] = path.stat().st_size
    searches = {(d, j): TextDecoder(parts["decoder", d], parts["joiner", j], pieces)
                for d, j in product("FQ", repeat=2)}
    rows = []
    features_by_file = []
    with ZipFile(args.archive) as source:
        paths = sorted(p for p in source.namelist() if p.endswith(("_47.wav", "_48.wav", "_49.wav")))
        if len(paths) != 180:
            parser.error("Expected three takes of ten digits by six speakers")
        if args.inspect and args.inspect not in {Path(p).name for p in paths}:
            parser.error("Choose one of the 180 evaluation WAV names")
        for path in paths:
            name = Path(path).name
            ref = WORDS[int(name.split("_")[0])]
            row = {"file": name, "reference": ref}
            features = filterbank(read_16k(BytesIO(source.read(path))))
            if args.timings:
                features_by_file.append((name, features))
            enc = {v: encode(parts["encoder", v], features) for v in "FQ"}
            for case in CASES:
                e, d, j = case
                events = searches[d, j].greedy(enc[e])
                row[case] = "".join(piece for _, piece in events).replace("▁", " ").strip()
            rows.append(row)
            if name == args.inspect:
                compare_first(enc["F"], enc["Q"], searches["F", "F"], searches["Q", "Q"])
                probe_input(features, parts, searches)
    print("encoder/decoder/joiner, bytes, exact, changed text, newly correct, newly wrong")
    for case in CASES:
        size = sum(sizes[role, v] for role, v in zip(("encoder", "decoder", "joiner"), case))
        old = np.array([score_text(row["FFF"]) == row["reference"] for row in rows])
        new = np.array([score_text(row[case]) == row["reference"] for row in rows])
        changed = sum(row[case] != row["FFF"] for row in rows)
        print(case, size, int(new.sum()), changed, int((new & ~old).sum()), int((old & ~new).sum()))
    if args.timings:
        benchmark(features_by_file, parts, searches, args.timings)
    if args.csv:
        with args.csv.open("x", encoding="utf-8", newline="") as dest:
            writer = csv.DictWriter(dest, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
