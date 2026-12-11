# 18장 모음의 높이와 공명을 언제 믿을 수 있을까?

사람이 같은 모음을 한 음 높여 말하면 배음들의 간격이 달라진다. 입 모양을 바꿔 말하면 스펙트럼의 강조 대역도 달라진다. 2장에서는 두 요인을 모형의 손잡이처럼 따로 움직였다. 측정기는 완성된 파형만 받는다. 파형으로부터 어느 값까지 안정적으로 복원할 수 있는지 정답을 아는 실험부터 시작하자.

## 알려진 공명을 가진 신호 만들기

주기적으로 오는 짧은 펄스는 넓은 주파수 범위에 배음을 제공한다. 반지름 $r$와 각도 $\theta$를 가진 복소 켤레 극점 한 쌍을 갖는 필터의 분모는 $1-2r\cos(\theta)z^{-1}+r^2z^{-2}$다. 이 필터를 통과시키면 $\theta=2\pi f/f_s$에 가까운 대역에서 진동이 지속된다. 다른 중심 주파수의 필터들을 차례로 통과시키면 여러 대역이 강조된다. 다음 실험은 125 Hz로 반복되는 음원에 서로 다른 세 공명을 입힌다.

```{.python .input}
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import lfilter, freqz
import librosa

fs = 16000
drive = np.zeros(fs)
drive[::128] = 1
vowel = drive.copy()
for hz, bandwidth in [(700, 80), (1300, 110), (2600, 160)]:
    radius = np.exp(-np.pi*bandwidth/fs)
    denominator = [1., -2*radius*np.cos(2*np.pi*hz/fs), radius**2]
    vowel = lfilter([1.], denominator, vowel)
frame = vowel[4000:5600] * np.hanning(1600)
prediction = librosa.lpc(frame, order=6)
roots = np.roots(prediction)
estimated = sorted(np.angle(z)*fs/(2*np.pi) for z in roots if z.imag > 0)
f, response = freqz([1.], prediction, worN=2048, fs=fs)
spectrum = abs(np.fft.rfft(frame, 4096))
plt.plot(f, 20*np.log10(abs(response)/abs(response).max()+1e-8), label="LPC")
plt.plot(np.fft.rfftfreq(4096, 1/fs), 20*np.log10(spectrum/spectrum.max()+1e-8),
         alpha=.45, label="spectrum")
plt.xlim(0, 3500)
plt.ylim(-70, 2)
plt.xlabel("Frequency (Hz)")
plt.ylabel("Relative level (dB)")
plt.legend()
plt.show()
print("estimated resonances (Hz)", np.round(estimated))
```

스펙트럼의 좁은 봉우리는 음원 주파수의 정수배에 서고, 매끈한 곡선은 예측 필터가 추정한 포락선이다. 세 공명의 개수를 알고 차수를 6으로 골랐으므로 이 실험은 실제 모음보다 쉽다. 녹음에서는 화자와 표본율에 맞춰 차수와 탐색 범위를 선택해야 한다. [Praat의 Burg 포먼트 분석과 탐색 상한 설명](https://www.fon.hum.uva.nl/praat/manual/Sound__To_Formant__burg____.html)

## 모든 시각에 F0를 기록해도 될까?

끝에 무음 구간을 붙인 뒤 pYIN으로 기본주파수와 유성 여부를 함께 추정한다. 경계에 걸친 프레임을 피하려고 각 구간의 안쪽만 검사한다. 무성 구간에 0 Hz를 채우고 평균하면 화자가 침묵할수록 평균 음높이가 떨어지는 이상한 보고서가 나온다. 결측값과 유효 프레임 비율을 함께 남기자. [librosa pYIN의 출력 정의](https://librosa.org/doc/0.11.0/generated/librosa.pyin.html)

```{.python .input}
signal = np.r_[vowel / np.max(abs(vowel)), np.zeros(fs//2)]
hop = 160
f0, voiced, prob = librosa.pyin(signal, fmin=80, fmax=400, sr=fs,
                                frame_length=1024, hop_length=hop)
times = np.arange(len(f0))*hop/fs
inside = (times > .2) & (times < .8)
quiet = (times > 1.15) & (times < 1.4)
assert abs(np.nanmedian(f0[inside])-125) < 3
print("voiced-region F0", np.nanmedian(f0[inside]))
energy = np.array([np.max(abs(signal[max(0, i*hop-512):i*hop+512]))
                   for i in range(len(times))])
valid = voiced & (energy > 1e-6)
assert not valid[quiet].any()
print("valid / total", int(valid.sum()), len(valid))
```

## 과거 표본으로 현재 표본을 예측하기

매 표본이 이전 값과 아무 관련이 없다면 앞부분으로 다음 소리를 예상하기 어렵다. 짧은 모음에서는 파형의 반복과 공명 때문에 가까운 표본 사이에 관계가 있다. 선형 예측에서는 현재 표본을 직전 $p$개 표본의 가중합으로 나타내고 남은 값을 예측 오차로 둔다. 필터 분모를 $[1,a_1,\ldots,a_p]$라고 쓰는 부호 규약에서는 다음과 같다.

$$\hat{x}[n]= -\sum_{k=1}^{p}a_kx[n-k],\qquad e[n]=x[n]-\hat{x}[n].$$

예를 들어 계수가 $[1,-0.8]$이고 직전 값이 0.5라면 예측은 0.4다. 실제 값이 0.35였다면 오차는 −0.05다. 차수를 늘리면 과거 표본을 더 많이 써서 곡선을 굽힐 수 있다. 그 곡선이 음원의 개별 배음에 지나치게 맞으면 포락선 위에서 찾으려던 공명과 관계없는 봉우리가 늘어난다. [librosa 0.11의 Burg LPC 계수와 부호 규약](https://librosa.org/doc/0.11.0/generated/librosa.lpc.html)

2장의 프로그램은 두 원음을 10 kHz로 맞추고 40 ms, 곧 400표본을 고른다. F0는 이 구간의 파형에 pYIN을 적용해 추정한다. 포락선 쪽에서는 현재 표본에서 직전 표본의 0.97배를 빼 저주파가 지배하는 정도를 줄이고, 해밍 창을 곱한 뒤 차수 12의 LPC를 적합한다. 계산한 근 가운데 양의 주파수 쪽에서 150–4,500 Hz에 있고 대역폭이 500 Hz보다 작은 후보를 낮은 주파수부터 읽는다. 이 범위와 순서 규칙은 실습 설정이다. 대상 화자와 모음에 독립적인 판정 기준으로 쓰기 전에 별도의 검증이 필요하다. [실습 코드](https://github.com/wp230/speech-ai-engineering/blob/main/tools/compare_vowels.py)

## 같은 화자, 같은 파일에서 연구 기록과 비교하기

2장에서 쓴 ZIP의 `timedata.dat`는 모음의 시작과 끝, 판독자 두 명이 고른 안정 시점을 담는다. `vowdata.dat`에는 안정 구간에서 보고한 F0와 포먼트가 있다. *hod*에서 두 판독자가 고른 시각은 254 ms와 268 ms이고 *heed*에서는 218 ms와 285 ms다. 두 번째 단어에서는 사람이 고른 위치만 67 ms 다르다. 중앙부의 어느 한 프레임과 논문의 값을 대조할 때에도 시점과 알고리즘 차이가 함께 남는다. [Hillenbrand 등의 녹음 및 주석](https://github.com/santiagobarreda/hillenbrand_et_al_1995/tree/7fee5b548ad3898b1d0be3755253f1cb33ad083d) / [원 논문의 측정 방법](https://pubmed.ncbi.nlm.nih.gov/7759650/)

| 파일과 측정 | F0 (Hz) | F1 (Hz) | F2 (Hz) | F3 (Hz) |
|---|---:|---:|---:|---:|
| *hod*, 연구 기록 | 159 | 813 | 1,283 | 2,687 |
| *hod*, 첫 판독 시점에서 실습 측정 | 158.2 | 776 | 1,292 | 2,671 |
| *heed*, 연구 기록 | 172 | 328 | 2,418 | 2,939 |
| *heed*, 첫 판독 시점에서 실습 측정 | 172.5 | 344 | 2,405 | 3,027 |

우선 F0를 본다. 이 예에서는 두 파일 모두 연구 기록과 1 Hz 안에서 일치한다. 다음에는 첫 포먼트가 *hod* 쪽에서 높고 두 번째 포먼트는 *heed* 쪽에서 높은지 본다. 마지막으로 수치의 차이를 읽는다. *heed*의 F3는 88 Hz 높았다. 두 행의 모음 차이를 보여 주는 데 쓸 수 있다는 판단과, 한 사람의 작은 변화를 추적하기에 정확하다는 판단은 서로 다른 근거가 필요하다.

## 차수를 올렸더니 두 번째 포먼트가 아래로 움직였다

다음 명령으로 같은 프레임과 전처리를 유지하고 차수만 바꾼다. 아래 표에서 행을 가리고 먼저 예측해 보자. 계산에 쓰는 계수가 늘어날 때 모든 후보가 연구 기록에 더 가까워질까?

```sh
uv run --locked python tools/compare_vowels.py vowels-p8 --archive h95-alldata.zip --order 8
uv run --locked python tools/compare_vowels.py vowels-p16 --archive h95-alldata.zip --order 16
```

| LPC 차수 | *hod*에서 낮은 세 후보 (Hz) | *heed*에서 낮은 세 후보 (Hz) |
|---:|---|---|
| 8 | 813, 1,338, 2,679 | 349, 2,467, 3,141 |
| 12 | 776, 1,292, 2,671 | 344, 2,405, 3,027 |
| 16 | 665, 945, 1,371 | 342, 2,416, 2,955 |

차수 16의 *hod*에서 두 번째 후보는 945 Hz다. 연구에서 F2로 보고한 1,283 Hz에 더 가까운 값은 세 번째 후보인 1,371 Hz다. 이 순서 변화는 같은 녹음에 같은 시간 창을 쓴 상태에서 생겼다. 세 숫자에 기계적으로 F1, F2, F3라는 열 이름을 붙이면 분석기의 변화가 사람의 성도 변화처럼 보인다. 이 조건의 F2는 보류하고 원음의 시간, 차수, 후보 목록을 함께 남기는 편이 재검토하기 쉽다. 포먼트 추정의 민감도는 여기서 실제로 관찰한 결과이고, 어느 차수가 새 화자에게 가장 적합한지는 아직 열려 있는 질문이다.

## 숫자가 있어도 모음의 측정값을 비워 두는 경우

*hod* 원음의 모음 핵은 연구 주석에서 0.2040–0.5202초다. 중심 시각을 일부러 0.040초로 옮겨 보자. 이제 창 전체가 모음이 시작하기 전인 0.020–0.060초에 놓인다. 두 번째 파일은 기존 위치에 두어 변화의 대조군으로 쓴다.

```sh
uv run --locked python tools/compare_vowels.py vowels-edge --archive h95-alldata.zip --centers 0.040 0.218
```

첫 파일에서 알고리즘은 F0 후보로 329.5 Hz를 반환했다. 그러나 `vowel_f0_hz`는 `null`, 보류 사유는 `outside vowel interval`이다. 이 숫자 하나로 앞 구간을 무음이라고 부르거나 화자가 도중에 갑자기 두 배 높여 말했다고 해석할 수 없다. 지금 측정하려는 대상인 모음 핵을 벗어났다는 이유만으로도 그 모음의 통계에서 제외할 수 있다. 둘째 파일의 172.5 Hz는 남는다. 스펙트럼 그림과 JSON에는 원래 후보를 함께 보존해 다른 사람이 판단을 검토할 수 있다.

**연습** 자신의 두 녹음에서 모음 시작과 끝을 먼저 표시한다. 예를 들어 두 파일의 핵이 각각 0.25–0.80초, 0.35–0.92초라면 `--wav a.wav i.wav --centers 0.50 0.50 --intervals 0.25 0.80 0.35 0.92`를 쓴다. 중심이 경계와 정확히 같은 경우와 20 ms 안쪽인 경우를 비교한다. 창 전체가 핵에 들어가야 한다는 규칙을 적용하면 어느 값이 보류되는가? 한 파일의 결과는 원음 재생 시각, 후보 주파수, 채택 여부, 그 이유까지 남겨 보자.
