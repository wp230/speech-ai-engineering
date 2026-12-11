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

## 측정할 수 있었던 녹음의 수부터 세기

5장의 네 파일은 규칙이 바뀌는 순간을 자세히 보기 위해 골랐다. 규칙이 얼마나 자주 유리한지는 다른 계산을 해야 한다. 이번에는 같은 ZIP의 녹음 1,668개 전부에서 첫 판독자가 고른 시각을 중심으로 40 ms를 읽는다. 연구의 안정 구간 F0를 비교값으로 삼고 두 조건을 먼저 정한다. 창 전체가 주석의 모음 핵 안에 있을 때만 채점한다. 추정값이 연구 기록의 95%에서 105% 사이에 놓이면 이번 표에서 ‘범위 안’으로 센다. 5%는 이 실험의 대조 기준이다. 사람이 들을 수 있는 차이나 임상적 변화의 문턱으로 쓰려면 별도의 근거가 필요하다. [원 연구 자료의 시간 주석과 안정 구간 측정값](https://github.com/santiagobarreda/hillenbrand_et_al_1995/tree/7fee5b548ad3898b1d0be3755253f1cb33ad083d)

139명의 녹음 중 97건에서는 40 ms 창이 모음 경계를 넘었다. 이 녹음에는 연구 F0가 있어도 이번 방법으로 채점한 값은 비어 있다. 1,571건이 남았다. 세 규칙에 같은 입력과 같은 허용 범위를 적용하면 다음 결과가 나온다.

| 어느 값을 후보로 삼았는가 | 연구 기록의 5% 이내 | 연구 기록의 절반에서 상대 오차 5% 이내 |
|---|---:|---:|
| 0 Hz를 제외한 FFT의 최고점 | 29 / 1,571 | 0 / 1,571 |
| 겹치는 구간의 유사도가 가장 높은 지연 | 1,300 / 1,571 | 161 / 1,571 |
| 최고점과 0.03 이내인 봉우리 중 가장 짧은 지연 | 1,503 / 1,571 | 16 / 1,571 |

오른쪽 열은 **아래 방향으로 한 옥타브 어긋난 경우**만 따로 센 것이다. 비교값이 200 Hz라면 95–105 Hz인 후보가 여기에 든다. 비교값보다 두 배 높거나 중간 정도 어긋난 값은 이 열에서 셀 수 없다. 또한 1,503/1,571은 주어진 모음 창 안에서의 일치 비율이다. 분석기가 문장 전체에서 유성 구간을 찾아낸 비율은 따로 측정해야 한다. 열에 있는 숫자로부터 측정하지 않은 능력을 역산할 수 없다.

### 같은 파일에서 판단이 뒤집힌 횟수

1,503에서 1,300을 빼면 203이다. 이것을 ‘새롭게 맞힌 녹음 203개’라고 기록하면 규칙의 약점 하나가 사라진다. 두 규칙의 결과를 파일 이름으로 짝지어 다음처럼 배열해 보자.

| 최고 유사도 규칙 | 짧은 지연 규칙이 범위 안 | 짧은 지연 규칙이 범위 밖 |
|---|---:|---:|
| 범위 안 | 1,290 | 10 |
| 범위 밖 | 213 | 58 |

바꾼 규칙에서 새로 범위 안에 들어온 녹음은 213개이고 반대 방향으로 빠져나간 녹음은 10개다. 합계 차이는 $213-10=203$이다. 5장의 m01aw는 213개 중 하나이고 m06ih는 10개 중 하나다. 모두 범위 밖인 58건에서는 두 규칙이 같은 오답을 골랐는지, 서로 다른 후보로 틀렸는지를 이 표만으로 알 수 없다. CSV의 원래 지연과 점수를 보존한 이유다. 두 규칙이 같은 녹음을 본 비교이므로 각 열을 서로 독립적인 두 화자 집단의 결과로 읽어서도 안 된다.

다음 코드는 5장에서 만든 `pitch.csv`와 같은 폴더에서 실행한다. 자신의 파일로 대체할 때에는 참조 주파수와 주석 시점을 독립적으로 마련해야 한다. 이 책의 공개 자료는 미국 영어의 읽은 단어다. 한국어 대화, 마찰음과 쉼, 임상 평가로 범위를 넓히려면 각 대상 자료에서 같은 기준을 명시하고 다시 세어야 한다.

```python
import csv
from collections import Counter

with open("pitch.csv", encoding="utf-8-sig", newline="") as source:
    rows = list(csv.DictReader(source))
paired = Counter()
for row in rows:
    if row["status"] != "measured":
        continue
    reference = float(row["reference_hz"])
    def inside(column):
        return abs(float(row[column]) / reference - 1) <= 0.05
    paired[inside("strongest_hz"), inside("early_hz")] += 1

assert len(rows) == 1668 and sum(paired.values()) == 1571
assert paired == {(True, True): 1290, (True, False): 10,
                  (False, True): 213, (False, False): 58}
```

**연습** 오른쪽 열의 16건에 해당하는 파일 이름을 출력하고 해당 후보와 비교값의 비를 소수점 셋째 자리까지 적어 보자. 이어 창이 경계를 넘은 97건 가운데 하나를 선택한다. 창 길이를 바꿔 다시 측정하면 분모와 주파수 눈금 간격이 함께 달라진다. 새 결과를 원래 표에 조용히 합치지 않고 같은 파일에 두 설정을 나란히 기록하려면 어떤 열을 더 두어야 할까?

### 한국어 문장에서는 유성을 누가 확인했는가?

3장에서 꺼낸 ‘집에 사골 국물 끓이는’에서 이번에는 영어 모음과 같은 명령으로 두 시각을 재어 보자. 파일 시작을 0초로 두면 0.262초는 ‘사’의 마찰음 안이고 0.349초는 이어지는 모음 안이다. 40 ms 창 전체가 각각의 음소 구간 안에 들어간다. 원 연구의 음소 경계는 어느 소리를 겨냥했는지 확인하는 기준으로 쓸 수 있다. 이 자료에서 해당 두 프레임의 기준 F0는 제공받지 않았으므로 위에서 쓴 5% 이내 판정은 할 수 없다. [서울 코퍼스 음원과 주석](https://openslr.org/113)

```sh
uv run --locked python tools/pitch_candidates.py --wav gukmul-context.wav --center 0.262
uv run --locked python tools/pitch_candidates.py --wav gukmul-context.wav --center 0.349
```

| 40 ms 창의 중심 | 주석 구간 | 가장 높은 유사도 | 그 지연의 후보 | 짧은 지연 규칙의 후보 |
|---|---|---:|---:|---:|
| 0.262초 | 마찰음 s0 | 0.7924 | 120.5 Hz | 126.0 Hz |
| 0.349초 | 모음 aa | 0.8723 | 164.6 Hz | 164.6 Hz |

프로그램은 두 줄 모두에 `measured`를 출력했다. 찾아낸 국소 봉우리가 있다는 뜻이다. 2장에서 첫 구간은 둘째보다 부호가 자주 바뀌고 RMS가 작았는데도 이 알고리즘은 126.0 Hz라는 수를 돌려준다. 마찰음의 일부에서 규칙적인 성분이 보일 가능성도 있고 다른 음원의 영향을 받을 수도 있다. 이 측정만으로 화자의 성대 진동을 확인할 수는 없다. 발화 보고서가 ‘사’의 모음 높이를 묻는다면 둘째 창의 후보와 시각만 그 항목에 남긴다. 첫 창의 결과는 원음에서 원인을 살펴볼 수 있도록 별도로 보관한다. 문장 전체 음높이를 추적할 때 유성 판단과 주기 후보를 별개로 기록하는 이유다.
