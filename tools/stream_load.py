"""Send WAV chunks at playback speed and measure first and final latency."""
import argparse
import asyncio
import json
import time
import wave
from pathlib import Path

from websockets.asyncio.client import connect


async def session(url, audio, name, chunk_ms, *, events=False, start_delay=0):
    if start_delay:
        await asyncio.sleep(start_delay)
    async with connect(url) as ws:
        start = time.perf_counter()
        end_sent = None
        first = None
        async def transmit():
            nonlocal end_sent
            chunk_bytes = 32 * chunk_ms
            for offset in range(0, len(audio), chunk_bytes):
                block = audio[offset:offset+chunk_bytes]
                until = start+(offset+len(block))/32000
                await asyncio.sleep(max(0, until-time.perf_counter()))
                await ws.send(block)
            end_sent = time.perf_counter()
            await ws.send("end")
        sender = asyncio.create_task(transmit())
        try:
            async for msg in ws:
                event = json.loads(msg)
                now = time.perf_counter()
                if events:
                    update = dict(session=name, event=event["kind"], samples=event["samples"],
                                  received_ms=round((now-start)*1000), queue_ms=event["queue_ms"],
                                  service_ms=event["service_ms"], text=event["text"])
                    print(json.dumps(update, ensure_ascii=False), flush=True)
                if first is None and event["text"].strip():
                    first = (now-start)*1000
                if event["kind"] == "final":
                    assert event["samples"] * 2 == len(audio)
                    print(json.dumps(dict(session=name, samples=event["samples"],
                          first_text_ms=None if first is None else round(first),
                          final_after_end_ms=round((now-end_sent)*1000),
                          final_queue_ms=event["queue_ms"], final_service_ms=event["service_ms"],
                          text=event["text"]), ensure_ascii=False), flush=True)
                    return
            raise RuntimeError("Connection closed before final text")
        finally:
            if not sender.done():
                sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--sessions", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--url", default="ws://127.0.0.1:8766")
    parser.add_argument("--chunk-ms", type=int, default=20)
    parser.add_argument("--events", action="store_true", help="Print each received update as a JSON line before the summary")
    parser.add_argument("--stagger-ms", type=int, default=0, help="Delay each successive client start by this many milliseconds")
    args = parser.parse_args()
    if args.stagger_ms < 0:
        parser.error("--stagger-ms must be nonnegative")
    if not 1 <= args.chunk_ms <= 1000:
        parser.error("Use a chunk size from 1 to 1000 ms")
    with wave.open(str(args.wav)) as src:
        if (src.getnchannels(),src.getsampwidth(),src.getframerate()) != (1,2,16000):
            parser.error("Expected 16 kHz mono PCM16")
        if not 0 < src.getnframes() <= 15*16000:
            parser.error("Use an utterance of up to 15 seconds")
        audio = src.readframes(src.getnframes())
    await asyncio.gather(*(session(args.url, audio, i+1, args.chunk_ms, events=args.events,
                                  start_delay=i*args.stagger_ms/1000) for i in range(args.sessions)))


if __name__ == "__main__":
    asyncio.run(main())
