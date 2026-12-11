"""Verify the registration split and score the archived chapter 16 adaptation experiment."""
import argparse
import json
import math
from pathlib import Path

from text_scoring import error_count, normalized, score_text, WORDS


def index_rows(rows, names, korean=False):
    indexed = {}
    for row in rows:
        filename = row["file"]
        if filename in indexed:
            raise ValueError(f"Duplicate evaluation file: {filename}")
        clean = normalized if korean else score_text
        reference = clean(row["reference"])
        if not korean and reference != WORDS[int(filename.split("_")[0])]:
            raise ValueError(f"Reference differs from the digit label: {filename}")
        if row["chars"] != len(reference) or row["edits"] != error_count(reference, clean(row["text"])):
            raise ValueError(f"Stored score differs from reference and hypothesis: {filename}")
        indexed[filename] = row
    if indexed.keys() != names:
        raise ValueError("File IDs do not match the published split")
    return indexed


def filenames(digits, speakers, takes):
    return {f"{digit}_{who}_{take}.wav" for digit in digits for who in speakers for take in takes}


def report(data):
    train = filenames(range(5), ["jackson"], range(3))
    if len(data["registration"]) != len(train) or set(data["registration"]) != train:
        raise ValueError("Unexpected registration files")
    curve = data["curve"]
    if [r["epoch"] for r in curve] != [0,1,2,4]:
        raise ValueError("Expected the predetermined four checkpoints")
    for r in curve:
        rows = index_rows(r["development"], filenames(range(5), ["jackson"], (40,41)))
        if r["updates"] != r["epoch"] * len(train) or not math.isfinite(r["registration_loss"]):
            raise ValueError("Unexpected update count or nonfinite loss")
        if sum(v["edits"] for v in rows.values()) != r["development_edits"]:
            raise ValueError("Development edit count differs from hypotheses")
    chosen = min(curve, key=lambda r:(r["development_edits"],r["epoch"]))["epoch"]
    if chosen != data["selected"] or set(data["tests"]) != {"0",str(chosen)}:
        raise ValueError("Unexpected checkpoint selection")
    others = ["george","lucas","nicolas","theo","yweweler"]
    groups = {voice+"_"+vocab: filenames(digits, speakers, (48,49))
              for voice,speakers in [("registered",["jackson"]),("other",others)]
              for vocab,digits in [("seen",range(5)),("held",range(5,10))]}
    if "korean" in data["tests"]["0"]:
        groups["korean"] = {"1616","1648","1631","1525","1527"}
    if any(set(entry) != set(groups) for entry in data["tests"].values()):
        raise ValueError("Unexpected evaluation group")
    summary = {}
    for role,names in groups.items():
        old = index_rows(data["tests"]["0"][role], names, role=="korean")
        new = index_rows(data["tests"][str(chosen)][role], names, role=="korean")
        if any(old[n]["reference"] != new[n]["reference"] for n in names):
            raise ValueError("Reference changed between checkpoints")
        before = sum(v["edits"] for v in old.values())
        after = sum(v["edits"] for v in new.values())
        summary[role] = (len(names), sum(v["chars"] for v in old.values()), before, after,
                         sum(new[n]["edits"] > old[n]["edits"] for n in names))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--figure", type=Path, help="New checkpoint and held-out CER figure (PNG)")
    args = parser.parse_args()
    data = json.loads(args.report.read_text(encoding="utf-8"))
    groups = report(data)
    print("group   recordings   reference characters   edits before   edits after   worsened")
    for role, values in groups.items():
        print(role,*values)
    if args.figure:
        from matplotlib.figure import Figure
        fig = Figure(figsize=(7.4, 3.4), layout="constrained")
        losses, errors = fig.subplots(1,2)
        steps = [r["updates"] for r in data["curve"]]
        losses.semilogy(steps, [r["registration_loss"] for r in data["curve"]], "o-", color="#126184")
        losses.axvline(data["selected"]*len(data["registration"]),color="#b84c22",linestyle="--")
        losses.set(xlabel="Optimizer steps", ylabel="Mean registration loss", xticks=steps, title="Checkpoint selection")
        roles = list(groups)[:4]
        for i,role in enumerate(roles):
            _, chars, old, new, _ = groups[role]
            errors.bar(i-.18,100*old/chars,.36,label="Before" if i==0 else None,color="#586878")
            errors.bar(i+.18,100*new/chars,.36,label="Selected" if i==0 else None,color="#dc8b37")
        errors.set(xticks=range(4),xticklabels=["Same\nseen","Same\nheld","Other\nseen","Other\nheld"],
                   ylabel="Character error rate (%)",title="Voice and digit at test time")
        errors.legend()
        with args.figure.open("xb") as out:
            fig.savefig(out,format="png",dpi=175)


if __name__ == "__main__":
    main()
