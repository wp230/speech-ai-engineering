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
