"""Local incremental Whisper baseline, mono PCM16 at 16 kHz."""
import argparse
import asyncio
import json
import time

import numpy as np
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

from assist_demo import Recognizer

RATE = 16000
CAP = RATE * 2 * 15
INTERVAL = RATE * 2  # bytes for one second of PCM16


async def run(port):
    recognizer = Recognizer()
    slots = asyncio.Semaphore(1)
    active = 0

    async def handle(ws):
        nonlocal active
        if active >= 4:
            await ws.close(code=1013, reason="Four active sessions")
            return
        active += 1
        audio = bytearray()
        last_partial = 0
        try:
            async for frame in ws:
                if isinstance(frame, bytes):
                    if len(audio)+len(frame) > CAP:
                        await ws.close(code=1009, reason="15 second limit")
                        return
                    audio.extend(frame)
                    if len(audio)-last_partial < INTERVAL:
                        continue
                    kind = "partial"
                elif frame == "end" and audio:
                    kind = "final"
                else:
                    await ws.close(code=1008, reason="Expected PCM bytes or end after audio")
                    return
                if kind == "final" and len(audio) % 2:
                    await ws.close(code=1007, reason="Incomplete PCM sample")
                    return
                complete = len(audio)//2 * 2
                samples = np.frombuffer(bytes(audio[:complete]), dtype="<i2").astype(np.float32)/32768
                queued = time.perf_counter()
                async with slots:
                    started = time.perf_counter()
                    text, _, service_ms = await asyncio.to_thread(recognizer.transcribe, samples)
                await ws.send(json.dumps(dict(kind=kind, text=text, samples=len(samples),
                    queue_ms=round(1000*(started-queued)), service_ms=service_ms), ensure_ascii=False))
                if kind == "final":
                    await ws.close()
                    return
                last_partial = complete
        except ConnectionClosed:
            pass
        finally:
            active -= 1

    async with serve(handle, "127.0.0.1", port, max_size=65536, max_queue=4):
        print(f"ws://127.0.0.1:{port}", flush=True)
        await asyncio.Future()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8766)
    asyncio.run(run(parser.parse_args().port))
