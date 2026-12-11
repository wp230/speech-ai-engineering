"""Recompute the tables in chapters 15, 26, 27 and 28 from archived ASR runs."""
import hashlib
import json
from pathlib import Path
from statistics import median

from text_scoring import error_count, normalized

ROOT = Path(__file__).resolve().parents[1] / "experiments"


def load(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def stream_tables():
    timing = load("stream-timing.json")
    summaries = {"one": [], "together": [], "offset": []}
    ends = [16000, 32000, 48000, 64000, 74880]
    assert timing["source"]["samples"] == ends[-1]
    assert [run["order"] for run in timing["runs"]] == list(range(10))
    for run in timing["runs"]:
        group = run["condition"]
        records = run["events"]
        sessions = {r["session"] for r in records}
        assert sessions == ({1} if group in {"one", "warm"} else {1, 2})
        for session in sessions:
            rows = [r for r in records if r["session"] == session]
            *events, summary = rows
            assert [e["event"] for e in events] == ["partial"] * 4 + ["final"]
            assert [e["samples"] for e in events] == ends
            arrival = [e["received_ms"] for e in events]
            assert arrival == sorted(arrival)
            assert events[-1]["text"] == summary["text"]
            assert summary["first_text_ms"] == next(e["received_ms"] for e in events if e["text"].strip())
            assert events[-1]["queue_ms"] == summary["final_queue_ms"]
            assert events[-1]["service_ms"] == summary["final_service_ms"]
            if group != "warm":
                summaries[group].append(summary)

    columns = ["first_text_ms", "final_queue_ms", "final_service_ms", "final_after_end_ms"]
    expected = {"one": (3, 1308, 0, 597, 598),
                "together": (6, 1464, 590.5, 615, 1487),
                "offset": (6, 1296.5, 620, 690.5, 1357.5)}
    for group, rows in summaries.items():
        stats = (len(rows), *(median(row[k] for row in rows) for k in columns))
        assert stats == expected[group]
        print(group, *stats)
    browser = timing["interrupted_browser"]
    assert browser["saved_bytes"] == 44 + 2 * browser["samples"] == 39724
    assert len(bytes.fromhex(browser["sha256"])) == hashlib.sha256().digest_size


def precision_tables():
    report = load("precision-asr.json")
    source_rows = load("room-asr.json")["utterances"]
    rows = report["pcm16_pairs"]
    totals = [0, 0]
    assert len(rows) == len(source_rows) == 5
    for row, source in zip(rows, source_rows):
        ref = normalized(row["reference"])
        assert (row["id"], row["reference"], row["source_sha256"]) == (
            source["id"], source["reference"], source["download_sha256"])
        for i, name in enumerate(["fp32", "int8"]):
            result = row[name]
            assert result["precision"] == name and result["chars"] == len(ref)
            assert len(result["trials_ms"]) == 5 and min(result["trials_ms"]) > 0
            assert abs(result["median_ms"] - median(result["trials_ms"])) <= .55
            assert result["edits"] == error_count(ref, normalized(result["text"]))
            totals[i] += result["edits"]
    assert totals == [103, 239] and sum(r["fp32"]["chars"] for r in rows) == 353
    assert sum(r["int8"]["median_ms"] < r["fp32"]["median_ms"] for r in rows) == 4
    control = report["format_control"]
    paired = next(r for r in rows if r["id"] == control["id"])
    assert control["float_wav_sha256"] == paired["source_sha256"]
    assert paired["fp32"]["text"] == control["float_fp32"]["text"]
    assert paired["int8"]["text"] == control["pcm16_int8_repeat"]["text"]
    assert paired["pcm16_wav_sha256"] == load("stream-timing.json")["source"]["pcm16_wav_sha256"]
    for key, measure, length, last_id in [
        ("float_int8_trace", control["float_int8"], 11, 50257),
        ("pcm16_int8_trace", paired["int8"], 128, 11),
    ]:
        trace = control[key]
        top = trace["top_two"]
        assert len(top) == length and top[-1]["ids"][0] == last_id
        assert trace["text"] == measure["text"] and trace["decoder_sequence_length"] == measure["decoder_sequence_length"]
        assert trace["edits"] == error_count(normalized(paired["reference"]), normalized(trace["text"]))
        assert top[0]["ids"][0] == 12261
        assert all(len(s["ids"]) == len(s["scores"]) == 2 and s["scores"][0] >= s["scores"][1] for s in top)
    assert control["float_int8_trace"]["top_two"][1]["ids"] == [1098, 11]
    assert control["pcm16_int8_trace"]["top_two"][1]["ids"] == [11, 1098]
    print("FP32 and INT8 edit counts:", *totals)


if __name__ == "__main__":
    stream_tables()
    precision_tables()
