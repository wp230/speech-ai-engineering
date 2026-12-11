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

## 녹음 중 100 ms를 잃으면 파일에 무엇이 남을까?

‘집에 사골 국물 끓이는’에서 ‘국물’ 가운데가 들리지 않는다고 하자. 같은 원음으로 두 가지 고장을 만들어 볼 수 있다. 하나는 그 자리를 모두 0으로 채운다. 다른 하나는 그 표본들을 빼고 뒤를 당겨 붙인다. 양쪽 모두 같은 소리를 잃었는데 왜 파일에서 찾을 단서는 달라질까?

종이에 시간 순서대로 `[3, 2, 4, 8, 5, 1]`을 적는다. 2번부터 4번 직전까지 가린 파일은 `[3, 2, 0, 0, 5, 1]`이다. 마지막의 5는 여전히 4번에 있다. 같은 칸을 잘라 내면 `[3, 2, 5, 1]`이고 5는 이제 2번에 있다. 가린 파일에서는 원래 값 4와 8을 복구할 수 없어도 뒤쪽 번호는 유효하다. 잘라 낸 파일에서는 뒤의 값 5와 1을 그대로 읽을 수 있어도 원래 번호를 얻으려면 몇 칸이 사라졌는지 알아야 한다.

### 같은 한국어 녹음으로 두 고장 만들기

3장에서 준비한 서울 코퍼스의 `gukmul-context.wav`는 모노 PCM16이며 표본율은 22,050 Hz다. 0.720초에 시작해 0.820초 직전에 끝나는 구간은 15,876번 이상 18,081번 미만 표본이다. 길이는 정확히 2,205표본이다. 조작 전후에 ‘집에’와 ‘끓이는’까지 다시 말한 사람은 없다. 같은 발화에서 저장 방식을 바꾼 실험이다. [서울 코퍼스 원음과 연구진의 주석](https://openslr.org/113/)

```sh
uv run --locked python tools/recording_gaps.py gukmul-context.wav gap-test --span .720 .820
uv run --locked python tools/inspect_recording.py gap-test/muted.wav muted-frame --time .75
```

첫 명령은 새 폴더에 두 WAV와 `gaps.json`을 쓴다. 둘째 명령은 7장에서 만들 로그 Mel 행렬의 한 열과 그 열이 읽은 원음을 꺼낸다. 이 파일에서 0.75초는 16,537.5표본이므로 160표본 간격으로 놓은 창 중 시작이 이 시각을 넘지 않는 마지막 창은 103번이다. 입력은 16,480번부터 16,880번 직전까지이며 모두 가린 구간 안에 있다. 여기서 400표본은 약 18.14 ms다. 16 kHz 파일에서 같은 창이 차지하는 시간은 25 ms다.

| 파일 | 기록한 표본 수 | 20 ms 이상 연속된 0의 구간 | 원본 22,050번 표본이 있는 위치 |
|---|---:|---|---:|
| 원본 | 37,302 | 없음 | 22,050 |
| 0으로 채운 사본 | 37,302 | [15,876, 18,081) | 22,050 |
| 잘라 낸 사본 | 35,097 | 없음 | 19,845 |

**연속된 0은 어떻게 찾을까?** 표본마다 값이 0인지 표시하면 `거짓, 거짓, 참, 참, 거짓`처럼 된다. 이웃 표시가 바뀌는 위치를 찾으면 참 구간의 시작과 끝을 알 수 있다. 맨 앞과 맨 뒤에 거짓을 하나씩 붙이면 첫 표본부터 0인 녹음과 마지막까지 0인 녹음도 같은 코드로 처리할 수 있다.

```{.python .input}
import numpy as np

gap_codes = np.array([0, 0, 3, 0, 2, 0, 0, 0])
gap_edges = np.flatnonzero(np.diff(gap_codes == 0, prepend=False, append=False))
gap_pairs = gap_edges.reshape(-1, 2)
assert gap_pairs.tolist() == [[0, 2], [3, 4], [5, 8]]
print([(a, b) for a, b in gap_pairs.tolist() if b - a >= 2])
```

첫 실습의 `frame.json`에도 `zero_runs_20ms`가 있다. 이 목록은 표본값이 *정확히* 0인 구간을 센다. 마이크가 켜진 채 화자가 쉬면 배경 소리가 작은 양수와 음수로 남을 수 있다. 편집기가 처음에 붙인 무음은 반대로 아주 긴 0을 만든다. 표의 잘라 낸 사본에서는 0을 전혀 집어넣지 않았으므로 긴 0이 없다는 검사도 통과한다. 목록만으로 고장이나 쉼을 판정하면 세 경우 모두에서 오해가 생긴다.

**내 녹음에서 검산하기** 원본에서 잘 들리는 음절 안쪽을 하나 골라 새 출력 폴더에 두 사본을 만든다. 구간 뒤에서 같은 파형의 봉우리 하나를 짚고 그 시각이 두 사본에서 몇 표본 이동해야 하는지 먼저 적는다. 두 파일에서 예측이 맞으면 원래 표본 번호와 사본 번호를 나란히 기록한다. 17장에서 에너지 경계와 음절 위치를 비교할 때 이 대응을 다시 사용한다.

## 표본율을 절반으로 바꾸는 세 가지 코드

16 kHz에서 녹음한 1초 파일을 8 kHz 입력으로 바꿔 달라는 요청이 들어왔다. 파일 헤더에 적힌 숫자만 고치면 16,000표본은 그대로 있고 재생기는 1초에 8,000개씩 읽는다. 이제 길이는 2초다. 200 Hz였던 순음은 100 Hz로 들릴 것이다. 녹음 시간과 음높이를 보존하려면 출력 표본 수도 줄여야 한다.

배열의 짝수 번째 표본만 남기면 길이는 정확히 1초가 된다. 하지만 새로운 표본율로 표현할 수 있는 최고 주파수는 4 kHz다. 입력에 7 kHz 성분이 있다면 어떻게 될까? 짝수 표본만 꺼내고 난 뒤에는 $\sin(2\pi\,7000n/8000)=-\sin(2\pi\,1000n/8000)$이다. 7 kHz 성분이 원래의 1 kHz와 같은 눈금에 나타나며, 이 예의 시작 위상에서는 부호가 반대다. 한 번 겹치고 나면 출력만으로 어느 소스에서 온 1 kHz인지 구별할 수 없다.

그래서 세 번째 방법은 새 표본율에서 남길 수 있는 대역을 먼저 골라낸 뒤 간격을 바꾼다. SciPy의 `resample_poly`는 유리수 배율로 표본율을 바꿀 때 저역통과 필터를 적용한다. 경계의 채움 방식과 필터 길이도 결과에 영향을 준다. 다음 검산은 양끝 10 ms를 제외한다. [SciPy의 다상 필터 기반 재표본화 설명](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.resample_poly.html)

```{.python .input}
from scipy.signal import resample_poly

source_rate, target_rate = 16000, 8000
source_time = np.arange(source_rate)/source_rate
low = .2*np.sin(2*np.pi*1000*source_time)
high = .8*np.sin(2*np.pi*7000*source_time)
source_signal = low + high
skipped = source_signal[::2]
filtered = resample_poly(source_signal, up=1, down=2)
unit_tone = np.sin(2*np.pi*1000*np.arange(target_rate)/target_rate)
middle = slice(80, -80)

def component_at_1khz(signal):
    ref = unit_tone[middle]
    return np.dot(signal[middle], ref) / np.dot(ref, ref)

assert len(skipped) == len(filtered) == target_rate
np.testing.assert_allclose(component_at_1khz(skipped), -.6, atol=1e-10)
np.testing.assert_allclose(component_at_1khz(filtered), .2, atol=.002)
print(round(component_at_1khz(skipped), 4), round(component_at_1khz(filtered), 4))
```

마지막 두 수는 출력에 들어 있는 1 kHz 사인파의 **부호 있는 계수**다. 단순 추출에서는 원래의 $+0.2$와 접혀 온 $-0.8$이 합쳐져 $-0.6$이 된다. 필터를 거친 출력에서는 1 kHz 성분이 약 $+0.2$로 남는다. 두 배열의 길이와 헤더는 같지만 내용은 다르다. 길이가 맞다는 검사 하나로 ASR 입력 변환을 검증할 수 없는 이유다. 5장의 DFT에서는 같은 아이디어로 여러 주파수의 계수를 한꺼번에 구한다.

**검산 문제** 44.1 kHz의 2초 모노 녹음을 16 kHz 모델에 넣으려 한다. 원본과 출력에 각각 몇 표본이 있어야 하는가? 44,100과 16,000의 최대공약수로 나눈 정수 비를 구해 `up`과 `down`의 순서를 정한다. 같은 WAV를 헤더 변경, 단순 추출, 저역통과 뒤 변환으로 처리했을 때 각각 어떤 검사에서 차이가 드러날지도 한 줄씩 적는다.

## 비트 수를 늘리면 작은 소리가 돌아올까?

작은 소리의 표본 하나를 0.001이라고 하자. 부호 있는 8비트 PCM을 흉내 내기 위해 128을 곱하고 가장 가까운 정수로 반올림하면 0이 된다. 16비트에서는 32,768을 곱한 값이 32.768이므로 33으로 저장된다. 둘 다 같은 시각을 관찰했는데 한 파일에서는 이 표본이 무음과 같은 정수가 되었다. 앞 절에서 표본율을 바꿀 때는 가로축의 간격을 다뤘다. 이번에는 세로축의 눈금 간격을 바꾼다.

부호 있는 $B$비트 정수를 $2^{B-1}$로 나눠 읽는 규약에서 이웃한 두 눈금의 간격은 $\Delta=2^{1-B}$다. 가장 가까운 눈금에 맞추면 두 눈금 사이의 가운데에서 오차가 가장 크다. 입력이 양 끝에서 포화되지 않는 범위에 있으면 그 오차의 절댓값은 $\Delta/2$ 이하다. 여기서 $\Delta/2$는 개별 표본 오차의 **상한**이다. 녹음 전체에서 실제로 생기는 오차의 RMS는 입력이 눈금 사이 어디에 놓였는지에 따라 달라진다. [Smith, The Scientist and Engineer’s Guide to Digital Signal Processing, 3장 Quantization](https://www.dspguide.com/ch3/1.htm)

같은 1초짜리 200 Hz 순음 두 개를 만든다. 하나의 진폭은 0.5, 다른 하나는 0.001이다. 아래 코드를 실행하기 전에 조용한 순음을 8비트로 바꿨을 때 출력에 서로 다른 정수가 몇 개 남을지 적어 보자. 실험은 비트 수의 효과를 보기 위해 부호 있는 균일 양자화를 사용한다. 실제 8비트 PCM WAV의 바이트를 이 예제처럼 곧바로 부호 있는 정수로 읽으면 영점이 어긋난다. [SciPy의 WAV 자료형과 8비트 영점](https://docs.scipy.org/doc/scipy/reference/generated/scipy.io.wavfile.read.html)

```{.python .input}
def quantize_signed(values, bits):
    scale = 2 ** (bits - 1)
    codes = np.clip(np.rint(values * scale), -scale, scale - 1)
    return codes.astype(np.int64), codes / scale

demo_phase = 2 * np.pi * 200 * np.arange(16000) / 16000
for amplitude in [0.5, 0.001]:
    reference = amplitude * np.sin(demo_phase)
    for bits in [8, 16]:
        codes, decoded = quantize_signed(reference, bits)
        error = decoded - reference
        assert np.max(abs(error)) <= 2 ** (-bits) + 1e-15
        print(amplitude, bits, np.unique(codes).size,
              f"{np.sqrt(np.mean(error**2)):.7f}")
    if amplitude == 0.001:
        quiet_codes, quiet_8 = quantize_signed(reference, 8)
        assert np.all(quiet_codes == 0)
        _, enlarged = quantize_signed(quiet_8, 16)
        assert np.all(enlarged == 0) and np.any(decoded != 0)
```

진폭 0.001은 8비트 눈금 간격의 절반인 0.00390625보다 작다. 따라서 순음의 양쪽 봉우리와 영점 사이에 있는 모든 표본이 0으로 모인다. 이때 오차 신호는 원래 순음에 마이너스 부호를 붙인 것이다. 반올림 오차를 무작위 잡음이라고 가정하면 이 예에서 오차가 시간에 따라 어떤 모양인지 설명할 수 없다. 같은 순음을 16비트로 처음 기록했을 때와, 8비트 결과를 16비트로 다시 저장했을 때를 비교해 보자. 뒤 파일에는 0을 정밀하게 기록할 공간만 더 생겼다.

**녹음이 조용할 때의 점검 순서** 낮은 목소리가 모델에 잘 전달되지 않는다고 하자. 원본 파일에서 조용한 구간을 같은 길이로 잘라 최소값, 최대값, 서로 다른 정수의 개수를 구한다. 그 구간의 모든 값이 0이라면 뒤에서 이득을 키워도 원래 파형은 돌아오지 않는다. 여러 눈금이 남아 있다면 이득을 높인 사본과 원본을 같은 세로축으로 그린다. 이때 배경 소음도 함께 커지는지, 큰 모음에서 새로 포화가 생기는지를 따로 표시한다. 이 절의 순음만으로 실제 마이크의 잡음 바닥이나 인식기의 성공 여부를 예측할 수는 없다.

**풀이가 있는 문제** 진폭 0.001인 순음이 적어도 한 개의 양의 눈금에 닿으려면 위 규약에서 몇 비트가 필요한가? 정점이 표본 시각과 일치한다고 가정한다. 9비트의 반 눈금은 $1/512$로 0.001보다 크다. 10비트의 반 눈금은 $1/1024$로 0.001보다 작다. 따라서 이 조건에서는 10비트부터 양의 코드가 생긴다. 5장으로 넘어가기 전에 9와 10을 코드에 넣어 확인해 보자.

### 반 눈금 오차를 실제 한국어 원음에서 재기

합성 순음에서 구한 양자화 오차의 상한이 자연 발화에서도 지켜질까? 같은 문장을 다시 발음하면 숨소리와 발화 시점까지 달라진다. 이번에는 이미 녹음된 파형 하나를 두 파일 형식으로 저장한다. 같은 시각의 두 표본을 직접 빼면 다른 녹음 조건이 섞이지 않는다. 15장에서 쓸 FLEURS 한국어 검증 자료의 1648번 문장이 입력이다. [FLEURS 데이터 카드](https://huggingface.co/datasets/google/fleurs)

```sh
uv run --locked python tools/fleurs_example.py --example-id 1648 speech-float.wav
uv run --locked python tools/fleurs_example.py --example-id 1648 --pcm16 speech-pcm16.wav
```

두 파일 모두 모노 16 kHz이고 표본 수는 74,880개다. 원본은 부동소수점 WAV다. 변환기는 표본에 32,768을 곱한 뒤 가장 가까운 정수로 반올림하고 16비트 범위로 제한한다. 이 문장의 원본 피크는 약 0.14067이므로 포화되는 표본은 없다. 원본과 PCM16을 같은 진폭 단위로 읽어 차이를 계산한다.

```python
import numpy as np
import soundfile as sf

before, rate_a = sf.read("speech-float.wav", dtype="float32")
after, rate_b = sf.read("speech-pcm16.wav", dtype="float32")
assert rate_a == rate_b == 16000 and before.shape == after.shape == (74880,)
error = after - before
expected = np.rint(before.astype("float64") * 32768).astype("int16") / 32768
np.testing.assert_array_equal(after, expected)
print(np.count_nonzero(error), abs(error).max(), np.sqrt(np.mean(error**2)))
```

값이 조금이라도 달라진 표본은 74,725개다. 반면 가장 큰 절대 오차는 $1/65536$이고 RMS 오차는 약 0.00000880이다. ‘달라진 표본 수’와 ‘변화의 크기’가 전혀 다른 질문임을 이 파일 하나에서 볼 수 있다. 가령 모든 표본이 아주 조금씩 달라졌다는 사실만으로 청자가 차이를 알아차릴지 판단할 수 없다. 여기서 확인한 것은 신호의 수치적 차이다.

이 오차가 작으면 뒤의 음성 모델도 같은 문장을 낼까? 27장에서는 이 두 파일을 같은 모델에 각각 넣고, 모델 내부의 정밀도까지 바꿔 네 조합을 관찰한다. 비교가 끝날 때까지 원래의 부동소수점 WAV를 따로 두어야 파일 변환과 모델 변환의 영향을 나누어 읽을 수 있다.

## WAV인데 왜 첫 실습에서 열리지 않을까?

녹음기에 ‘24비트 WAV’와 ‘32비트 부동소수점 WAV’라는 두 메뉴가 보인다. 두 파일의 확장자가 같아도 표본을 해석하는 규칙은 다르다. 이 책의 첫 분석기는 모노 PCM16만 받는다. 첫 실습을 재현하려면 파일을 그 형식으로 내보내거나 복사본을 변환해야 한다. 24비트 파일의 헤더만 16으로 바꾸면 바이트 세 개씩 짝지어야 할 곳을 두 개씩 읽어 이후의 모든 표본 경계가 달라진다.

### 세 바이트의 부호는 어디에 있을까?

이번에는 24비트 PCM의 네 표본을 바이트로 직접 적어 보자. 각 행에서 가장 낮은 자리부터 메모리에 놓인다. 부호를 제외한 크기만 별도로 저장하는 방식이 아니라 2의 보수를 사용한다. 24번째 비트가 1이면 부호 없는 세 바이트의 합에서 $2^{24}$를 빼면 된다.

| 디스크의 세 바이트 | 부호 있는 정수 | 정규화 값 |
|---|---:|---:|
| `00 00 80` | −8,388,608 | −1 |
| `FF FF FF` | −1 | $-1/8388608$ |
| `01 00 00` | 1 | $1/8388608$ |
| `FF FF 7F` | 8,388,607 | $1-1/8388608$ |

12바이트를 읽은 뒤 열이 세 개인 배열로 만든다. 먼저 32비트 정수로 넓혀야 높은 자리 바이트에 65,536을 곱할 때 그 값을 담을 수 있다. 마스크 $2^{23}$로 부호 위치를 살피고 음수인 행만 보정한다. [SciPy의 PCM 비트 깊이와 배열 자료형 설명](https://docs.scipy.org/doc/scipy/reference/generated/scipy.io.wavfile.read.html)

```{.python .input}
from scipy.io import wavfile

payload24 = bytes.fromhex("00 00 80 ff ff ff 01 00 00 ff ff 7f")
triples = np.frombuffer(payload24, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
unsigned24 = triples[:, 0] + 256 * triples[:, 1] + 65536 * triples[:, 2]
signed24 = np.where(unsigned24 & (1 << 23), unsigned24 - (1 << 24), unsigned24)
np.testing.assert_array_equal(signed24, [-8388608, -1, 1, 8388607])
print("four PCM24 samples", signed24.tolist())
```

이제 같은 바이트를 메모리 속 WAV에 넣어 SciPy로 다시 연다. NumPy에 통상적인 3바이트 정수 자료형이 없으므로 SciPy는 24비트 값을 32비트 정수 배열의 **높은 자리**에 배치한다. 따라서 디스크에서 1이었던 표본이 배열에는 256으로 들어 있다. 여기서 배열 값을 $2^{23}$으로 나누면 진폭을 256배 과대평가한다.

```{.python .input}
wav24 = io.BytesIO()
with wave.open(wav24, "wb") as writer:
    writer.setparams((1, 3, 16000, 4, "NONE", "not compressed"))
    writer.writeframes(payload24)
wav24.seek(0)
rate24, aligned32 = wavfile.read(wav24)
assert rate24 == 16000 and aligned32.dtype == np.int32
np.testing.assert_array_equal(aligned32 >> 8, signed24)
np.testing.assert_allclose(aligned32.astype(np.float64) / (1 << 31),
                           signed24 / (1 << 23), atol=0, rtol=0)
```

숫자가 들어 있는 배열의 크기와 원본 파일이 기록한 정밀도는 다른 질문이다. 라이브러리가 `int32`를 돌려줬을 때에는 원본도 32비트였는지, 더 좁은 PCM을 왼쪽에 맞춰 읽은 것인지 헤더와 문서에서 확인한다. 이미 16비트로 반올림한 파일을 24비트에 담으면 더 작은 차이를 새로 기록할 공간은 생기지만 지난 표본이 잃은 차이는 복원되지 않는다.

### 스테레오 덧셈에서 뒤집힌 부호

왼쪽 채널과 오른쪽 채널이 모두 30,000인 한 프레임을 모노로 만든다고 하자. 두 값의 평균은 분명히 30,000이다. 그런데 `(left + right) / 2`를 16비트 정수 배열에 그대로 적용하면 60,000이라는 중간 합을 저장할 수 없다. 16비트 정수 공간에서 합이 돌아가 −5,536이 되고, 나눗셈이 끝난 뒤 −2,768을 얻게 된다. 1장에서 두 마이크의 위상이 달라 일어난 상쇄와 달리 이번에는 원본 두 채널의 부호도, 소리도 같다.

```{.python .input}
stereo_codes = np.array([[30000, 30000], [-30000, -30000],
                         [30000, -30000]], dtype=np.int16)
overflowed = (stereo_codes[:, 0] + stereo_codes[:, 1]) / 2
safe_mono = stereo_codes.astype(np.float64).mean(axis=1)
np.testing.assert_array_equal(overflowed, [-2768, 2768, 0])
np.testing.assert_array_equal(safe_mono, [30000, -30000, 0])
print("wrong and correct", np.column_stack((overflowed, safe_mono)).tolist())
```

앞 두 프레임에서 잘못된 계산은 크기를 작게 만들 뿐 아니라 부호까지 바꿨다. 셋째 프레임은 두 방법 모두 0이다. 그 경우에는 입력이 실제로 반대 부호였으므로 평균이 0인 것이 맞다. 독자 파일에서 모노 신호가 지나치게 작을 때는 원본 채널 간 위상, 정수 연산의 범위, 정규화에 쓴 분모를 한 가지씩 바꿔 보자. 세 원인은 모두 작은 파형을 만들 수 있지만 고칠 위치는 서로 다르다.

**풀이가 있는 문제** 48 kHz 스테레오 PCM24 파일에 헤더를 제외한 페이로드가 288,000바이트 있다. 한 시각에 필요한 바이트는 두 채널 곱하기 3바이트인 6바이트이므로 48,000프레임, 즉 1초다. 두 채널을 모노로 평균내기만 하면 같은 시각의 값이 하나로 줄지만 48,000프레임은 유지된다. 16 kHz로도 바꾸려면 재표집한 뒤 16,000프레임이 남아야 한다. 채널 수 변경과 표본율 변경이 각각 어느 축에 작용했는지 계산 순서를 적어 보자.

## 입력 패킷 하나마다 표본율을 새로 바꾸면

22,050 Hz 마이크의 소리를 16,000 Hz 인식기에 보내자. 비율을 약분하면 입력 441표본마다 출력 320표본이다. 마이크가 한 번에 128표본씩 준다면 몇 개를 보내야 할까? $128\times320/441$은 약 92.88이다. 매번 가까운 정수인 93개를 보내면 100개의 온전한 패킷에서 9,300개가 된다. 연속된 12,800표본을 한꺼번에 바꿨을 때의 길이는 약 9,288개다. 조각 안에서 반올림한 나머지를 다음 조각에 넘기지 않으면 시간축이 서서히 어긋난다.

입력 $n$개를 소비했을 때의 누적 출력 목표를 $C(n)=\lfloor n\,320/441+0.5\rfloor$로 적어 보자. 인접한 두 경계 $a,b$ 사이에 배정할 길이는 $C(b)-C(a)$다. 세 구간을 연결해 차를 더하면 안쪽의 $C(a)$들이 상쇄되어 처음과 마지막 경계만 남는다. 다만 누적 길이를 이렇게 맞춰도 변환된 **표본 값**까지 맞는 것은 아니다. 저역통과 필터는 경계 양옆의 소리가 필요하다. 매 조각이 파일 하나인 것처럼 초기화하면 이전 조각의 끝에서 이어지는 파형을 잃는다. [SciPy 다상 필터의 경계 처리](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.resample_poly.html)

이 두 효과를 분리하는 실험을 해 보자. 730 Hz 순음을 한 번에 변환해 기준을 만든다. 같은 변환기의 같은 품질 설정으로 패킷마다 새로 시작한 결과, 한 변환기에 패킷을 차례로 건넨 결과를 비교한다. 끝에서는 더 들어올 표본이 없음을 한 번만 알려 남아 있는 출력을 받는다. 처리하는 동안 출력 배열이 비어도 다음 입력을 받을 수 있다. [Python-SoXR의 스트리밍 API와 마지막 출력](https://python-soxr.readthedocs.io/en/stable/soxr.html)

```{.python .input}
import soxr

def packet_conversion(x, rate, width):
    target = 16000
    one_pass = soxr.resample(x, rate, target, quality="HQ")
    stream = soxr.ResampleStream(rate, target, 1, dtype=x.dtype, quality="HQ")
    separate, continuous = [], []
    for start in range(0, len(x), width):
        packet = x[start:start+width]
        separate.append(soxr.resample(packet, rate, target, quality="HQ"))
        continuous.append(stream.resample_chunk(packet))
    tail = stream.resample_chunk(x[:0], last=True)
    continuous.append(tail)
    separate = np.concatenate(separate)
    continuous = np.concatenate(continuous)
    np.testing.assert_allclose(continuous, one_pass, atol=2e-6, rtol=1e-5)
    common = min(len(separate), len(one_pass))
    rms_error = np.sqrt(np.mean((separate[:common] - one_pass[:common])**2))
    return len(one_pass), len(separate), len(tail), rms_error

ticks = np.arange(22050) / 22050
tone = (.5 * np.sin(2*np.pi*730*ticks)).astype("float32")
for width in (128, 220, 441):
    reference_n, reset_n, tail_n, error = packet_conversion(tone, 22050, width)
    print(width, reference_n, reset_n, tail_n, round(float(error), 5))
    assert reference_n == 16000
    if width == 441:
        assert reset_n == reference_n and error > .001
```

128표본씩 초기화했을 때 1초 순음의 출력은 16,021표본이다. 441표본씩 초기화하면 정확히 16,000개가 되지만 기준과의 RMS 오차는 약 0.00427이다. 이 두 번째 설정이 경계 실험의 대조군이다. 표본 수 차이가 0이므로 남아 있는 차이를 길이 반올림으로 설명할 수 없다. 반면 변환기 상태를 유지한 세 출력은 모두 기준과 코드의 허용 오차 안에서 일치했다. 길이가 서로 다른 배열의 오차는 처음부터 공통 길이까지만 비교했으므로 뒤에 남은 개수는 별도 열에 기록한다.

### 실제 ‘국물’ 문장의 끝을 보내기

3장의 서울 코퍼스 발췌 파일은 22,050 Hz의 37,302표본이다. 위 함수에서 순음을 다음 두 줄로 바꾸어 보자. 실행하려는 파일은 독자가 직접 만든 발췌 WAV다. 16 kHz로 미리 바꾼 사본은 이 표의 입력과 다르다. [서울 코퍼스의 음원과 주석](https://openslr.org/113)

```python
import soundfile as sf
utterance, rate = sf.read("gukmul-context.wav", dtype="float32")
for width in (128, 220, 441):
    print(width, packet_conversion(utterance, rate, width))
```

| 입력 패킷 크기 | 한 번에 변환한 길이 | 매번 초기화한 길이 | 공통 구간 RMS 오차 |
|---:|---:|---:|---:|
| 128표본 | 27,067 | 27,102 | 0.02994 |
| 220표본 | 27,067 | 27,129 | 0.03453 |
| 441표본 | 27,067 | 27,067 | 0.00025 |

이 환경의 연속 변환기에서 마지막 호출이 돌려준 값은 세 경우 모두 615표본이었다. 16 kHz 시계로 약 38.4 ms다. 입력 쪽에서 마지막 패킷을 다 보냈다고 그 자리에서 연결을 닫으면 이렇게 남은 출력이 빠진다. 이는 관찰한 파일과 설정에서의 수치다. 모든 파일 끝에 615개의 0을 붙이는 규칙으로 고칠 수 없다. 변환기에서 실제로 돌려준 표본을 세고, 마지막 출력을 인식기로 보낸 뒤에 종료를 알려야 한다.

**검산** 25장의 서버는 ‘지금까지 받은 16 kHz 표본 수’를 응답에 넣는다. 위 문장을 220표본마다 독립적으로 변환해 보낸 서버가 27,129라고 답했다면 네트워크에서 62표본이 중복됐다고 판단할 수 있을까? 변환 직후의 수와 서버가 받은 수를 먼저 비교해 어느 단계에서 기준과 갈라졌는지 찾자.

## 재생 시간과 음높이를 결정하는 두 수

녹음한 문장을 1.25배속으로 듣고 싶다. 파일 속 표본 수와 재생기가 1초에 읽는 표본 수 가운데 무엇을 바꿔야 할까? 서울 코퍼스에서 잘라 낸 ‘집에 사골 국물 끓이는’은 22,050 Hz로 기록한 37,302개 표본이다. 원래 재생 시간은 37,302/22,050초, 약 1.692초다. 마지막 표본의 시각을 구할 때는 분자에서 1을 뺀다. 여기서 구할 값은 파일 전체의 재생 시간이다.

| 파일에 저장하는 표본 수 | 초당 읽는 표본 수 | 재생 시간 | 원음 200 Hz 성분이 들리는 주파수 |
|---:|---:|---:|---:|
| 37,302 | 22,050 | 1.692초 | 200 Hz |
| 29,842 | 17,640 | 약 1.692초 | 약 200 Hz |
| 29,842 | 22,050 | 약 1.353초 | 약 250 Hz |

둘째 줄과 셋째 줄에는 같은 파형 배열을 쓸 수 있다. 22,050 Hz에서 17,640 Hz로 표본율을 변환하면 통과 대역의 순음은 새 배열에서 한 주기를 더 적은 수의 표본으로 그린다. 이 배열을 초당 17,640개씩 읽으면 한 주기가 차지하는 실제 시간은 원래와 같다. 초당 22,050개씩 읽으면 그 주기를 0.8배의 시간에 끝낸다. 표본율 변환에서 필터가 보존하는 대역과 재생기의 시계라는 두 조건을 모두 적어야 음높이의 변화를 예측할 수 있다. [SciPy 다상 필터 표본율 변환](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.resample_poly.html)

```{.python .input}
from fractions import Fraction

source_samples, source_rate = 37302, 22050
speed = Fraction(5, 4)
target_samples = round(source_samples / speed)
converted_rate = source_rate / speed
print(target_samples, int(converted_rate))
print(round(target_samples / converted_rate, 4), round(target_samples / source_rate, 4))
```

**손으로 검산하기** 200 Hz 순음 1초를 16 kHz로 녹음했다. 원음의 한 주기는 80표본이다. 표본 수를 4/5로 줄인 뒤에도 헤더에 16 kHz를 기록하면 한 주기는 64표본이고 파일 길이는 12,800표본이다. 이제 두 수를 따로 써서 음높이 250 Hz와 지속 시간 0.8초를 구해 보자. 6장에서는 두 번째 결과를 그대로 두면서 첫 번째 결과를 200 Hz 근처로 돌려놓는다.
