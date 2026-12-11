"""Run the local speech assistance lab: uv run --group asr python tools/assist_demo.py."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import threading
import time
import wave

import numpy as np
import torch
from scipy.signal import resample_poly
from transformers import AutoProcessor, WhisperForConditionalGeneration

from compare_asr import WHISPER

PAGE = Path(__file__).with_name("assist.html")
MAX_SECONDS = 30
MAX_BYTES = MAX_SECONDS * 96000 * 2 + 65536


class Recognizer:
    def __init__(self):
        self.lock = threading.Lock()
        self.model = None
        self.processor = None

    @torch.inference_mode()
    def transcribe(self, samples):
        queued = time.perf_counter()
        with self.lock:
            start = time.perf_counter()
            if self.model is None:
                name, revision = WHISPER
                self.processor = AutoProcessor.from_pretrained(name, revision=revision)
                self.model = WhisperForConditionalGeneration.from_pretrained(name, revision=revision).eval()
            inputs = self.processor(samples, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
            ids = self.model.generate(**inputs, language="ko", task="transcribe",
                                      do_sample=False, num_beams=1, max_new_tokens=128)
            text = self.processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
        return text, round(1000*(start-queued)), round(1000*(time.perf_counter()-start))


def analyze(payload, recognizer):
    with wave.open(io.BytesIO(payload)) as src:
        rate, count = src.getframerate(), src.getnframes()
        if (src.getnchannels(), src.getsampwidth()) != (1, 2) or not 8000 <= rate <= 96000:
            raise ValueError("8–96 kHz 모노 16비트 PCM WAV가 필요합니다.")
        if not 0 < count <= MAX_SECONDS*rate:
            raise ValueError("30초 이내 녹음을 선택하세요.")
        raw = src.readframes(count)
        if len(raw) != count * 2:
            raise ValueError("WAV 파일이 중간에서 끊겼습니다.")
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32)/32768
    # Keep signal measurements independent from any subsequent text edit.
    rms = float(np.sqrt(np.mean(samples**2)))
    peak = float(np.max(abs(samples)))
    divisor = int(np.gcd(rate, 16000))
    signal = resample_poly(samples, 16000//divisor, rate//divisor)
    text, queue_ms, service_ms = recognizer.transcribe(signal)
    return dict(text=text, duration=count/rate, sample_rate=rate, rms=rms, peak=peak,
                queue_ms=queue_ms, service_ms=service_ms)


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, content, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        if self.path != "/":
            self.send_error(404)
            return
        self.reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")

    def do_POST(self):
        if self.path != "/transcribe":
            self.send_error(404)
            return
        if self.headers.get_content_type() != "audio/wav":
            self.send_error(415)
            return
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= MAX_BYTES:
                raise ValueError("오디오 파일 크기를 확인하세요.")
            result = analyze(self.rfile.read(size), self.server.recognizer)
            status = 200
        except (ValueError, EOFError, wave.Error):
            result, status = {"error": "30초 이내의 모노 16비트 PCM WAV를 선택하세요."}, 400
        except Exception:
            self.log_error("Speech model unavailable")
            result, status = {"error": "모델을 열지 못했습니다. 첫 실행의 네트워크 연결과 설치 상태를 확인하세요."}, 503
        self.reply(status, json.dumps(result, ensure_ascii=False).encode(), "application/json; charset=utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    torch.set_num_threads(2)
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.recognizer = Recognizer()
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
