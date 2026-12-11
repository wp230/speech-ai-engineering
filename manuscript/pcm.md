# 4장 WAV 파일의 숫자 하나는 무엇을 뜻할까?

16 kHz 모노 녹음의 1600번째 표본은 시작에서 0.1초 뒤에 있다(첫 표본 번호 0). WAV에는 표본열과 함께 표본율, 채널 수, 표본 폭이 들어 있다. 아래 실습은 16비트 부호 있는 PCM에 한정한다. 최솟값 −32768을 32768로 나누면 −1이고 최댓값 32767은 1보다 조금 작다. [Python wave 모듈의 WAV 읽기](https://docs.python.org/3/library/wave.html)

```{.python .input}
import io
import os
import wave
import numpy as np

# 독자의 파일은 환경 변수 SPEECH_WAV로 넘긴다. 기본 입력은 검산용 순음이다.
example = io.BytesIO()
fs = 16000
t = np.arange(fs) / fs
pcm = np.round(12000*np.sin(2*np.pi*200*t)).astype('<i2')
with wave.open(example, 'wb') as out:
    out.setparams((1, 2, fs, len(pcm), 'NONE', 'not compressed'))
    out.writeframes(pcm.tobytes())
example.seek(0)
with wave.open(os.environ.get('SPEECH_WAV') or example, 'rb') as src:
    if (src.getnchannels(), src.getsampwidth()) != (1, 2):
        raise ValueError('Export mono 16-bit PCM WAV for this experiment')
    sample_rate = src.getframerate()
    samples = np.frombuffer(src.readframes(src.getnframes()), dtype='<i2') / 32768
print(len(samples), sample_rate, len(samples)/sample_rate)
```

**어느 주파수를 기록했을까?** 초당 8000번 기록하면 1000 Hz 사인파와 9000 Hz 사인파는 같은 시각마다 같은 값을 갖는다. 한 표본 간격 동안 뒷 신호가 정확히 한 바퀴 더 도는 까닭이다. 표본화 뒤에는 이 배열만으로 어느 쪽이었는지 결정할 수 없다.

```{.python .input}
n = np.arange(80)
np.testing.assert_allclose(np.sin(2*np.pi*1000*n/8000),
                           np.sin(2*np.pi*9000*n/8000), atol=1e-12)
```

**연습** 3장의 녹음에서 애매했던 시점을 초 단위로 적고 표본율을 곱해 표본 번호를 찾자. 채널 수를 무시하고 스테레오 표본을 한 줄로 이어 읽으면 재생 시간을 얼마나 잘못 계산하는지도 예측해 보자.

## 한 줄의 바이트를 표본으로 읽기

16비트 PCM에는 표본 하나가 두 바이트로 들어간다. 이번 WAV의 바이트 순서에서는 작은 자리 바이트가 먼저 온다. 예를 들어 16진수 표기 `00 40`은 $0+64\times256=16384$이고 정규화하면 0.5다. `00 C0`는 부호 없는 정수로는 49152지만 16비트 부호 있는 정수로는 $49152-65536=-16384$다. 둘을 그대로 이어 읽으면 양의 절반 눈금 뒤에 음의 절반 눈금이 나타난다.

```{.python .input}
raw = bytes.fromhex("00 40 00 c0")
levels = np.frombuffer(raw, dtype="<i2")
assert levels.tolist() == [16384, -16384]
assert (levels / 32768).tolist() == [0.5, -0.5]
print(levels.tolist(), np.frombuffer(raw, dtype=">i2").tolist())
```

바이트 순서를 뒤집어 읽으면 같은 네 바이트에서 64와 192가 나온다. 음량을 키워도 잘못 사라진 부호는 돌아오지 않는다. 이제 3장의 사전 녹음을 생각해 보자. 21,333표본의 모노 PCM 페이로드는 정확히 42,666바이트다. WAV 파일 전체의 크기에는 헤더와 부가 정보가 들어갈 수 있다. 그래서 파일 전체를 바로 정수 배열로 해석하면 오디오 앞에 이상한 소리가 붙는다. 위 첫 실습에서 `readframes`를 사용한 이유다. [Python wave의 프레임 읽기](https://docs.python.org/3/library/wave.html#wave.Wave_read.readframes)

## 녹음 레벨을 높였더니 파형 윗부분이 평평해졌다

원래 정규화 진폭이 0.75인 표본과 0.95인 표본을 두 배 키워 PCM16으로 저장한다고 하자. 둘 다 최대 눈금을 넘으므로 허용 범위로 잘라 쓰면 같은 값이 된다. 다시 절반으로 줄여도 두 값의 원래 차이를 복원할 수 없다. 단순히 작은 소리를 크게 듣는 것과 기록 가능한 범위를 넘기는 것은 여기서 다른 결과를 낳는다.

```{.python .input}
original = np.array([0.1, 0.75, 0.95, -0.75])
as_pcm = np.clip(np.rint(2 * original * 32768), -32768, 32767).astype("<i2")
restored = as_pcm.astype(float) / 32768 / 2
print(as_pcm.tolist(), np.round(restored, 4).tolist())
assert as_pcm[1] == as_pcm[2] == 32767
assert as_pcm[3] == -32768
```

위쪽 두 값이 같은 숫자로 저장된 것은 포화의 증거다. 실제 녹음에서 최대치 한 표본만 발견했다면 그 사실만으로 어느 단계에서 잘렸는지 알기 어렵다. 연속된 표본이 같은 극값에 머무는 구간을 찾고, 마이크 이득을 낮춰 같은 과제를 다시 녹음한 뒤 파형을 대조한다. 온라인 음성 인식기의 입력을 디버깅할 때에도 먼저 원음 파일에서 이 흔적을 보고 나서 모델 출력을 비교한다.
