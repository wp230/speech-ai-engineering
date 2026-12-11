# 5장 210 Hz가 왜 200 Hz 눈금에 보일까?

초당 16,000개 표본으로 기록한 순음에서 400개만 꺼내자. 관찰 시간은 400/16,000 = 0.025초다. 이 구간에 한 바퀴 들어가는 진동은 40 Hz, 다섯 바퀴 들어가는 진동은 200 Hz다. 210 Hz는 5.25바퀴를 돈다. 주파수 눈금에 210이라는 숫자가 없다면 이 소리는 어디에 나타날까?

표본 수를 $N$, 표본율을 $f_s$라 하면 $k$번째 눈금은 $kf_s/N$ Hz이다. 이산 푸리에 변환(DFT)은 각 눈금에서 다음 계수를 구한다.

$$X[k]=\sum_{n=0}^{N-1}x[n]\exp(-2\pi i kn/N).$$

지수항은 표본마다 일정한 각도로 돌아간다. 해당 눈금에 맞는 진동 성분은 이 회전을 곱한 뒤 더하면 같은 방향으로 쌓인다. 다른 정수 눈금의 성분은 한 구간을 더하는 동안 상쇄된다. 실수 파형의 양의 주파수와 음의 주파수 계수는 켤레 대칭이므로 여기서는 0 Hz부터 양의 주파수 쪽을 계산한다. [NumPy 매뉴얼, Implementation details 및 Real and Hermitian transforms](https://numpy.org/doc/stable/reference/routines.fft.html)

```{.python .input}
import numpy as np
import matplotlib.pyplot as plt

fs, samples = 16000, 400
n = np.arange(samples)
bins = np.arange(samples // 2 + 1)
hz = bins * fs / samples
basis = np.exp(-2j * np.pi * np.outer(bins, n) / samples)
fig, ax = plt.subplots()
for tone in (200, 210):
    wave = np.sin(2 * np.pi * tone * n / fs)
    direct = basis @ wave
    np.testing.assert_allclose(direct, np.fft.rfft(wave), atol=1e-10)
    amplitude = abs(direct)
    assert hz[amplitude.argmax()] == 200
    assert (amplitude[6] > 1e-8) == (tone == 210)
    ax.plot(hz[:13], amplitude[:13], "o-", label=f"{tone} Hz")
ax.set(xlabel="Frequency (Hz)", ylabel="DFT magnitude")
ax.legend()
plt.show()
```

두 입력의 최고점은 같은 눈금에 놓인다. 차이는 그 옆에 있다. 240 Hz에서 200 Hz 입력의 계수는 수치 오차 수준이고 210 Hz 입력에는 크기가 남는다. 유한한 구간을 직사각형으로 잘랐을 때 격자 사이의 순음은 여러 계수에 걸쳐 나타난다. 그림의 선은 눈금 사이를 읽기 쉽게 이은 것이다. [Harris, 1978, pp. 51–53](https://www.scp.byu.edu/docs/pdf/Harris1978windows.pdf)

## 네 표본으로 회전의 뜻 확인하기

위의 `basis @ wave`는 눈금 하나마다 모든 표본에 복소수 가중치를 곱해 더했다. 표본이 네 개라면 종이 위에서도 같은 계산을 할 수 있다. 실수축의 1에서 출발해 복소평면을 시계 방향으로 90도씩 돌면 $1,-i,-1,i$가 차례로 나온다. 이것이 $N=4$, $k=1$인 눈금의 가중치다. $k=0$이면 한 번도 돌지 않아 가중치가 전부 1이다. $k=2$이면 한 표본마다 반 바퀴 돌아 $1,-1,1,-1$이다.

입력 $x=[1,0,-1,0]$은 코사인의 한 주기다. $k=0$의 합은 $1+0-1+0=0$이고, $k=1$에서는 세 번째 입력 −1에 가중치 −1이 곱해져 첫 입력의 1과 더해진다. 계수는 2다. $k=2$의 합은 다시 0이다. 나머지 $k=3$의 계수 2는 $k=1$과 켤레 관계에 있다. 네 계수에서 원래 배열로 되돌릴 수도 있다.

```{.python .input}
tiny = np.array([1., 0., -1., 0.])
tiny_fft = np.fft.fft(tiny)
np.testing.assert_allclose(tiny_fft, [0, 2, 0, 2], atol=1e-12)
np.testing.assert_allclose(np.fft.ifft(tiny_fft).real, tiny, atol=1e-12)
shifted = np.roll(tiny, 1)
shifted_fft = np.fft.fft(shifted)
np.testing.assert_allclose(shifted_fft, [0, -2j, 0, 2j], atol=1e-12)
np.testing.assert_allclose(abs(tiny_fft), abs(shifted_fft))
print(tiny.tolist(), shifted.tolist())
```

한 표본씩 원형으로 민 파형은 $[0,1,0,-1]$이다. $k=1$ 계수는 2에서 $-2i$가 되었다. 두 값은 방향은 다르고 길이는 같다. 따라서 복소 계수를 모두 보관한 변환은 이 이동을 보존하지만, 크기만 그린 그래프 두 장은 똑같다. 실제 파일을 지연시켜 앞에 무음을 붙이는 일은 끝 표본을 앞으로 돌려 놓는 이 원형 이동과 경계에서 다르다. 어떤 이동을 시험했는지도 결과 옆에 적어야 한다.

## 계수 200을 진폭으로 읽으면 생기는 일

진폭 1인 200 Hz 사인파가 이 장의 첫 그림에서 약 200까지 올라간다. 표본이 400개이고 정규화하지 않은 DFT를 썼기 때문이다. 정수 눈금에 맞는 실수 사인파는 양과 음의 주파수 쪽에 진폭의 절반씩 분포하고, 합을 구하면서 각각 $N/2$가 된다. 이 조건에서 한쪽 진폭 스펙트럼을 읽으려면 $2|X[k]|/N$을 쓴다. 0 Hz에는 짝이 없다. 짝수 $N$의 나이퀴스트 눈금도 자기 자신과 짝을 이루므로 이 둘에는 2를 곱하지 않는다. [NumPy rfft의 DC 및 나이퀴스트 성분 설명](https://numpy.org/doc/stable/reference/generated/numpy.fft.rfft.html)

```{.python .input}
calibration = .3 + .8*np.sin(2*np.pi*200*n/fs) + .1*(-1.)**n
calibrated = np.abs(np.fft.rfft(calibration)) / samples
calibrated[1:-1] *= 2  # 이 예제의 N=400은 짝수다.
np.testing.assert_allclose(calibrated[[0, 5, -1]], [.3, .8, .1], atol=1e-12)
print(calibrated[[0, 5, -1]].round(3))
```

0.3은 직류 성분, 0.8은 200 Hz의 진폭, 0.1은 양과 음이 표본마다 번갈아 나타나는 성분의 진폭이다. 전력, 진폭, 정규화하지 않은 계수의 크기는 숫자가 서로 다르다. Hann 창을 먼저 곱하면 사인파도 창에 의해 작아지므로 여기서 얻은 배율을 그대로 적용해 절대 크기를 보고하지 않는다. 이 책에서는 6장부터 각 그림이 전력인지 진폭인지와 창 종류를 함께 기록한다.

## 주파수 눈금을 촘촘히 하면 관찰 시간이 늘어날까?

400표본 뒤에 0을 1,200개 붙이면 FFT의 출력 눈금은 10 Hz 간격이 된다. 실제로 1,600표본을 녹음했을 때도 눈금 간격은 10 Hz다. 첫 번째 입력의 뒷부분에는 관측된 소리가 하나도 없는데, 두 결과를 같은 종류의 증거로 읽어도 될까?

나란한 200 Hz와 220 Hz 순음을 같은 크기와 시작 위상으로 합쳐 보자. 0.025초에서는 두 주파수 차이에 해당하는 진동이 절반밖에 진행되지 않는다. 0.1초 관측에서는 두 번 진행된다. 다음 두 그래프는 축과 표시 눈금 수까지 맞춘다. 원래 있던 유효 표본 수로 나누어 그려 녹음 길이 차이가 세로축을 지배하지 않도록 했다.

```{.python .input}
extended_t = np.arange(1600)/fs
pair = np.sin(2*np.pi*200*extended_t) + np.sin(2*np.pi*220*extended_t)
plot_hz = np.fft.rfftfreq(1600, 1/fs)
fig, axes = plt.subplots(2, 1, sharex=True, sharey=True, figsize=(6.2, 4.5))
for ax, used in zip(axes, [400, 1600]):
    one_side = 2*abs(np.fft.rfft(pair[:used], n=1600))/used
    ax.plot(plot_hz, one_side, "o-", markersize=3)
    ax.set(ylabel="Magnitude", title=f"{used} observed samples, 1600-point FFT")
    ax.set_xlim(140, 280)
axes[-1].set_xlabel("Frequency (Hz)")
fig.tight_layout()
plt.show()
long_pair = np.abs(np.fft.rfft(pair)) / 800
np.testing.assert_allclose(long_pair[[20, 21, 22]], [1, 0, 1], atol=1e-12)
```

0.1초 구간에서는 두 주파수가 각각 20번, 22번 눈금에 일치하고 그 사이 21번 눈금의 크기는 수치 오차 수준이다. 25 ms 구간의 뒤를 0으로 채운 그림에서는 원래 짧은 관찰의 퍼짐을 더 촘촘히 읽게 된다. 40 Hz가 10 Hz로 줄었다는 숫자 하나로 두 성분을 구별하는 능력까지 네 배 좋아졌다고 할 수 없다. 반대로 길게 관찰할수록 말소리가 그동안 바뀔 가능성도 높아진다. 어느 시점에 무슨 소리가 났는지를 알아보기 위해 6장에서는 짧은 관찰을 반복한다. [SciPy의 스펙트럼 분석 설명](https://docs.scipy.org/doc/scipy/tutorial/signal.html)

**연습** 210 Hz가 정확히 정수 눈금에 놓이도록 실제 관찰 구간을 0.1초로 바꿔 보자. 실행하기 전에 표본 수, 눈금 간격, 최고점 인덱스를 적고 첫 실습의 단언문을 새 조건에 맞춰 바꾸자. 이번에는 원래 400표본만 쓰고 뒤를 0으로 채운 뒤 최고점의 위치뿐 아니라 이웃 눈금의 크기까지 대조한다.

## 주파수 칸의 높이를 더했더니 왜 전력이 네 배가 됐을까?

4장에서 PCM을 읽을 때 파형의 평균제곱을 구했다. 같은 양을 FFT로 구하고 싶다. 16 kHz에서 진폭 0.4, 주파수 200 Hz인 사인파의 400표본을 고르면 정확히 다섯 주기가 들어온다. 한 주기의 $\sin^2$ 평균은 1/2이므로 이 프레임의 평균제곱은 $0.4^2/2=0.08$이다. FFT만 400점에서 1,600점으로 바꿔 보자. 같은 프레임이고 뒤에 붙인 것은 0뿐인데, 프로그램이 출력한 스펙트럼 값의 합은 네 배가 될 수 있다. 어떤 단위를 빠뜨렸을까?

수평축에 1 Hz 폭을 잡았을 때 그 안에 얼마만큼의 평균제곱이 분포하는지를 나타내는 양이 전력 스펙트럼 밀도(PSD)다. 입력이 볼트라면 단위는 $\mathrm{V}^2/\mathrm{Hz}$다. 여기서 입력은 정규화한 PCM이므로 그 진폭 단위의 제곱을 Hz로 나눈다. 마이크 감도와 녹음 경로의 이득을 모르면 이 값에 파스칼 제곱이라는 단위를 붙일 수 없다. 밀도를 합쳐 평균제곱을 구할 때에는 각 칸의 폭 $\Delta f=f_s/N_{\mathrm{FFT}}$를 곱한다. [SciPy의 periodogram과 밀도 단위](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.periodogram.html)

| 사각 창, 원음 400표본 고정 | FFT 크기 | 칸 폭 | 밀도들의 단순 합 | 칸 폭을 곱한 합 |
|---|---:|---:|---:|---:|
| 원래 눈금 | 400 | 40 Hz | 0.002 | 0.08 |
| 0을 채운 눈금 | 1,600 | 10 Hz | 0.008 | 0.08 |

### 실수 신호에서 두 배를 어디까지 적용할까?

앞에서 한쪽 스펙트럼으로 진폭을 구할 때는 양의 주파수와 음의 주파수가 한 쌍을 이뤘다. 전력을 구할 때에도 양쪽의 **제곱 크기**를 더한다. 실수 신호에서 짝을 가진 칸은 두 배로 한다. 0 Hz에는 짝이 없고 FFT 크기가 짝수일 때에는 마지막 Nyquist 칸도 짝이 없다. 홀수 크기에서는 맨 끝 양의 칸에도 음의 짝이 있다.

입력에 창 $w$를 곱한 뒤 FFT를 구한다. 두 쪽 밀도의 한 칸은 $|X_k|^2/(f_s\sum_n w_n^2)$다. 파형에 창을 곱해 진폭이 달라졌으므로 창의 제곱합으로 정규화한다. 이 정의에서 한쪽 밀도의 모든 칸에 폭을 곱해 더하면 $\sum_n(w_n x_n)^2/\sum_n w_n^2$가 된다. 사각 창이면 평소의 평균제곱이고, Hann 창이면 프레임의 가운데 표본에 더 큰 가중치를 준 평균제곱이다. 같은 신호의 진폭을 복원할 때 사용하는 창의 합과 전력을 계산할 때 사용하는 창의 제곱합을 구분하자. [SciPy 신호처리 튜토리얼의 스펙트럼 분석](https://docs.scipy.org/doc/scipy/tutorial/signal.html#spectral-analysis)

```{.python .input}
import numpy as np
from scipy.signal import get_window, periodogram

def one_sided_density(x, rate, window, fft_size):
    power = abs(np.fft.rfft(window*x, n=fft_size))**2
    power /= rate * np.sum(window**2)
    last = -1 if fft_size % 2 == 0 else None
    power[1:last] *= 2
    return np.fft.rfftfreq(fft_size, 1/rate), power

def check_density(x, rate):
    for kind in ("boxcar", "hann"):
        w = get_window(kind, len(x))
        weighted = np.sum((w*x)**2)/np.sum(w**2)
        for size in (len(x), 4*len(x), 4*len(x)+1):
            f, density = one_sided_density(x, rate, w, size)
            _, expected = periodogram(x, fs=rate, window=w, nfft=size, detrend=False)
            np.testing.assert_allclose(density, expected, atol=1e-15)
            df = rate/size
            np.testing.assert_allclose(density.sum()*df, weighted, atol=1e-15)
            peak = np.argmax(density)
            print(kind, size, round(f[peak], 2), format(density[peak], ".6g"),
                  format(density.sum(), ".6g"), format(weighted, ".6g"),
                  format(density[f<500].sum()*df, ".6g"))

tone = .4*np.sin(2*np.pi*200*np.arange(400)/16000)
print("window nfft peak_Hz peak_PSD sum_PSD mean_square band_below_500")
check_density(tone, 16000)
odd_tone = np.sin(2*np.pi*4*np.arange(9)/9)
_, odd_density = one_sided_density(odd_tone, 900, np.ones(9), 9)
np.testing.assert_allclose(odd_density[-1] * (900/9), .5)
```

위 출력의 열은 창 이름, FFT 크기, 최대 칸의 Hz, 그 칸의 밀도, 밀도들의 합, 창으로 가중한 시간 영역 평균제곱, 500 Hz 미만의 대역 전력이다. 함수 안에서 직접 구한 밀도를 SciPy 결과와 대조한다. 또 시간 영역과 주파수 영역에서 구한 평균제곱을 독립적으로 맞춰 본다. 마지막 홀수 크기는 ‘끝 칸은 언제나 두 배 계산에서 제외한다’는 구현 실수를 잡기 위해 넣었다. 한 칸의 쌍 여부가 분명한 입력을 원한다면 9개 표본에서 4주기를 도는 사인파를 사각 창으로 검사해 보자.

### 실제 ‘사’ 모음에 두 계산을 적용하기

3장에서 발췌한 서울 코퍼스 문장에서 349 ms를 중심으로 40 ms를 잡는다. 원본 표본율 22,050 Hz에서 7,254번 이상 8,136번 미만, 882표본이다. 모음의 진폭은 창 전체에서 일정하지 않다. 그러므로 창을 교체할 때 전체 평균제곱까지 같아야 한다고 요구하면 다른 실험이 된다. [서울 코퍼스 음성과 시간 주석](https://openslr.org/113)

```python
import soundfile as sf

samples, rate = sf.read("gukmul-context.wav")
assert rate == 22050
check_density(samples[7254:8136], rate)
```

| 창 | FFT 크기 | 가장 큰 칸 | 전체 평균제곱 | 500 Hz 미만 대역 전력 |
|---|---:|---:|---:|---:|
| 사각 | 882 | 175 Hz | 0.000597424 | 0.000318391 |
| 사각 | 3,528 | 168.75 Hz | 0.000597424 | 0.000358783 |
| Hann | 882 | 175 Hz | 0.000672692 | 0.000354372 |
| Hann | 3,528 | 168.75 Hz | 0.000672692 | 0.000387305 |

같은 창 안에서는 칸 수가 바뀌어도 전체 합이 보존됐다. 500 Hz 미만의 부분합은 달랐다. 첫 눈금에서 합산한 마지막 칸의 중심은 475 Hz지만 둘째 눈금에서는 493.75 Hz까지 들어간다. 특정 경계 바로 옆의 성분이 강하면 칸 중심이 범위 안에 드는지에 따라 부분합이 달라진다. 대역 전력을 보고할 때에는 관찰 길이, 창, FFT 크기와 함께 양 끝 칸을 고르는 규칙도 기록하자.

**연습** $f_s=16{,}000$ Hz일 때 500 Hz 미만을 계산하는 두 스크립트가 있다. 하나는 `density[f < 500].sum()`, 다른 하나는 여기에 `rate/fft_size`를 곱한다. 두 결과가 같아지는 칸 폭을 먼저 구하자. 그런 다음 입력 표본을 그대로 두고 FFT 크기만 바꿔 어느 값이 평균제곱 단위인지 확인하자.

## 스펙트럼의 가장 높은 봉우리가 F0일까?

2장에서 들은 같은 화자의 *hod*와 *heed*로 돌아가자. 연구자가 기록한 안정 구간의 기본주파수는 각각 159 Hz와 172 Hz였다. 가장 높은 FFT 봉우리 하나를 찾는다면 두 수에 얼마나 가까워질까? 두 단어 모두 2장에서 정한 첫 판독자의 안정 시점 주위 40 ms를 사용하고, 이번에는 16 kHz 원래 표본율을 유지한다. 각 창은 640표본이므로 FFT 눈금은 25 Hz다. 평균을 뺀 후 Hann 창을 곱하고 0 Hz를 제외한 모든 눈금에서 최대 크기를 고른다. 실제 결과는 각각 **950 Hz와 350 Hz**다. 950/159는 약 6이고 350/172는 약 2다. 성도의 공명이 어떤 배음을 강조하는지는 모음마다 다르다. 정확하게 찾은 스펙트럼 봉우리도 기본주파수와 다른 질문의 답일 수 있다. [Hillenbrand 연구팀의 음원 및 측정표](https://github.com/santiagobarreda/hillenbrand_et_al_1995/tree/7fee5b548ad3898b1d0be3755253f1cb33ad083d)

### 한 주기 뒤의 파형과 두 주기 뒤의 파형

1장에서 파형을 밀어 빼 보았다. 이번에는 겹치는 두 구간의 방향이 얼마나 비슷한지 측정한다. 예를 들어 짧은 배열 $[1,0,-1]$을 자기 자신의 두 배인 $[2,0,-2]$와 비교하자. 서로 마주 보는 원소를 곱해 더하면 4다. 두 배열 길이의 곱도 $\sqrt{2}\sqrt{8}=4$다. 내적을 길이의 곱으로 나누면 진폭이 달라도 1이 된다. 한쪽 부호를 모두 바꾸면 −1이다. 표본의 순서를 유지한 채 모양을 비교하는 데 이 성질을 이용한다.

프레임 전체에서 평균을 뺀 $x$를 사용한다. $k$표본 민 경우 양쪽에 실제로 남은 $N-k$개 표본만 취하면 유사도는 다음과 같다.

$$
r[k]=\frac{\sum_{n=0}^{N-k-1}x[n]x[n+k]}
{\sqrt{\sum_{n=0}^{N-k-1}x[n]^2}\sqrt{\sum_{n=k}^{N-1}x[n]^2}}.
$$

$k=0$이면 언제나 자기 자신과 겹쳐서 에너지가 있는 프레임에서 1이 나온다. 주기를 찾을 때는 이 자리를 빼야 한다. 실습에서는 60–500 Hz를 탐색하므로 16 kHz에서 지연은 32–266표본이다. 탐색 범위는 실험자가 정한 설정이다. 범위 밖 음높이는 처음부터 후보에 오르지 못한다. 분모가 0인 비교에서도 점수를 정의할 수 없다. 아래 계산은 독자가 직접 고칠 수 있는 가장 단순한 형태다. 배포한 프로그램은 같은 합을 미리 계산해 여러 녹음에 적용한다.

```{.python .input}
def overlap_score(x, lag):
    left, right = x[:-lag], x[lag:]
    scale = np.linalg.norm(left) * np.linalg.norm(right)
    if scale == 0:
        return np.nan
    return np.dot(left, right) / scale

tick = np.arange(640) / 16000
x = np.sin(2*np.pi*400*tick) + .5*np.sin(2*np.pi*600*tick)
x -= x.mean()
for lag in (40, 80, 160):
    print(lag, round(overlap_score(x, lag), 3))
np.testing.assert_allclose([overlap_score(x, 80), overlap_score(x, 160)], [1, 1])
assert overlap_score(x, 40) < .7
```

여기서 비교할 선택 규칙은 두 개다. 먼저 양옆보다 점수가 높은 국소 봉우리들을 찾는다. 첫 규칙은 그중 최고점을 고른다. 두 번째 규칙은 최고점에서 0.03 이내로 떨어지는 봉우리 가운데 지연이 가장 짧은 것을 고른다. 0.03은 이 책에서 민감도를 살피기 위해 정한 값이고 신뢰확률을 나타내지 않는다. Praat의 음높이 분석기는 필터와 후보 사이의 이동 비용 등도 고려한다. 짧은 한 창에서 규칙을 바꿔 보는 이 실험에 그 알고리즘의 성능을 귀속시킬 수 없다. [Praat의 음높이 분석 방법과 배음 오류 설명](https://praat.org/manual/how_to_choose_a_pitch_analysis_method.html)

| 녹음과 중심 시각 | 연구 F0 | FFT 최고점 | 최고 유사도의 지연과 F0 | 0.03 이내 첫 봉우리의 지연과 F0 |
|---|---:|---:|---|---|
| m01ah, 0.254초 | 159 Hz | 950 Hz | 101표본, 158.4 Hz | 101표본, 158.4 Hz |
| m01iy, 0.218초 | 172 Hz | 350 Hz | 93표본, 172.0 Hz | 93표본, 172.0 Hz |
| m01aw, 0.291초 | 177 Hz | 700 Hz | 185표본, 86.5 Hz | 92표본, 173.9 Hz |
| m06ih, 0.092초 | 115 Hz | 450 Hz | 139표본, 115.1 Hz | 36표본, 444.4 Hz |

세 번째 녹음에서 185표본의 점수는 0.9948, 92표본은 0.9879다. 두 값의 차이는 0.0069뿐이지만 $16000/185$와 $16000/92$의 차이는 거의 한 옥타브다. 지연이 짧은 후보를 살리는 규칙이 이 파일에서는 연구 기록과 더 잘 맞는다. 네 번째 녹음에서는 반대로 139표본의 0.7124와 36표본의 0.6937이 함께 남는다. 짧은 쪽을 고르면 약 네 배 높은 값으로 옮겨간다. 주기가 짧은 쪽을 선호하는 규칙에는 이득과 손해가 모두 생긴다.

### 자신의 문장에서 다시 계산하기

아래 첫 명령은 2장의 ZIP 전체를 읽고 녹음별 결과를 CSV로 저장한다. 원래 녹음 위치와 결과 파일을 함께 갖고 있으면 표의 숫자를 추적할 수 있다. 두 번째 명령으로 자기 문장의 유성 모음을 검사한다. `0.50`에는 자신이 표시한 모음의 중앙 시각을 초로 넣는다. 녹음은 모노 WAV여야 한다. 두 규칙이 같은 값을 내더라도 구간 전체가 모음에 속하는지 먼저 원음을 재생해 확인한다.

```sh
uv run --locked python tools/pitch_candidates.py --archive h95-alldata.zip > pitch.csv
uv run --locked python tools/pitch_candidates.py --wav sentence.wav --center 0.50
```

**검산** 표의 세 번째 예에서 0.03을 0.005로 바꾸면 92표본 후보는 남을까? 0.9948에서 0.005를 뺀 0.9898보다 낮으므로 이 후보는 탈락한다. 네 번째 예에서는 0.005로 바꿨을 때 36표본 후보가 어떻게 되는지도 확인해 보자. 사례를 본 뒤 고른 여유값을 새 화자에게 적용하기 전에는 보지 않은 녹음에서 다시 비교해야 한다. 18장에서는 여기서 측정에 쓴 파일 수와 보류된 파일 수를 각각 분모에 넣어 결과를 읽는다.

## 방이 바뀌면 같은 소리의 스펙트럼도 달라질까?

스피커에서 손뼉처럼 짧은 소리를 한 번 냈다. 마이크에는 직접 온 소리가 먼저, 벽을 돌아온 소리가 조금 늦게 도착한다. 두 번째 도착이 첫 도착보다 한 표본 늦고 진폭은 절반이라고 단순화해 보자. 스피커에 넣은 표본이 $x[n]$이라면 마이크에서 얻는 값은 $y[n]=x[n]+0.5x[n-1]$이다. 입력의 각 표본이 뒤에 짧은 꼬리를 하나 남긴다. 같은 방에서 입력이 두 배가 되면 출력도 두 배가 되고, 입력을 한 표본 늦추면 출력도 한 표본 늦게 들어온다고 가정했다.

이 방에 단위 충격 $[1,0,0,\ldots]$을 넣으면 $[1,0.5,0,\ldots]$가 된다. 이를 임펄스 응답 $h$라고 한다. 임의의 입력은 위치와 크기가 다른 충격들의 합으로 쓸 수 있다. 첫 표본이 2라면 위치 0에 $2h$를, 두 번째가 −1이라면 위치 1에 $-h$를 놓고 더한다. 이 생각을 일반화한 것이 합성곱 $y[n]=\sum_m h[m]x[n-m]$이다. 한 시각의 출력에는 여러 시각의 입력이 함께 들어간다. [Smith의 The Delta Function and Impulse Response](https://www.dspguide.com/ch6/1.htm)

### 세 표본짜리 말소리, 두 표본짜리 방

입력 $[2,-1,3]$을 앞의 방에 넣어 보자. 0번에서는 2, 1번에서는 현재 값 −1과 앞에서 온 꼬리 1이 상쇄돼 0이다. 2번에서는 $3-0.5=2.5$다. 소스가 끝난 다음 표본에도 마지막 3의 꼬리 1.5가 남는다. 따라서 출력은 $[2,0,2.5,1.5]$가 된다. 입력 길이 $N$과 응답 길이 $M$을 알면 마지막 조합의 인덱스는 $(N-1)+(M-1)$이고, 출력 길이는 $N+M-1$이다.

```{.python .input}
source = np.array([2., -1., 3.])
room_ir = np.array([1., .5])
direct_sum = np.zeros(len(source) + len(room_ir) - 1)
for start, sample in enumerate(source):
    direct_sum[start:start + len(room_ir)] += sample * room_ir
np.testing.assert_allclose(direct_sum, [2., 0., 2.5, 1.5])
np.testing.assert_allclose(direct_sum, np.convolve(source, room_ir))
print("after the final input", direct_sum[-1])
```

다음에는 5장의 주파수 눈금을 사용해 같은 값을 계산한다. 같은 길이로 변환한 두 복소 스펙트럼을 눈금별로 곱하고 역변환하면 원형 합성곱을 얻는다. 여기서 ‘원형’이라는 말은 마지막 눈금 뒤가 첫 눈금으로 돌아간다는 뜻이다. 배열을 네 칸으로 충분히 넓혀 두면 되돌아와 겹치는 항이 없다. 세 칸만 쓰면 네 번째 출력이 0번에 더해진다. [SciPy의 FFT 합성곱과 출력 범위](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.fftconvolve.html)

```{.python .input}
def multiply_in_frequency(a, b, size):
    coefficients = np.fft.rfft(a, size) * np.fft.rfft(b, size)
    return np.fft.irfft(coefficients, size)

long_enough = multiply_in_frequency(source, room_ir, 4)
too_short = multiply_in_frequency(source, room_ir, 3)
np.testing.assert_allclose(long_enough, direct_sum, atol=1e-12)
np.testing.assert_allclose(too_short, [3.5, 0., 2.5], atol=1e-12)
print("linear", long_enough.round(2), "circular", too_short.round(2))
```

두 경우 모두 정상적인 유한한 숫자를 반환한다. 결과의 모양만 검사하면 잘못을 놓칠 수 있다. 원래 소스보다 먼저 반사음이 들린 것 같은 결과를 만났을 때에는 FFT 길이, 시간축의 시작점, 끝의 꼬리를 처리한 방법을 확인한다. 실시간으로 긴 문장을 나눠 처리한다면 앞 조각의 마지막 입력이 만든 꼬리를 다음 조각의 앞부분에 더해야 같은 방을 유지할 수 있다.

### 반사가 어느 주파수를 약하게 만드는가?

경로 차이가 $D$표본인 두 경로 모형을 $h[n]=\delta[n]+a\delta[n-D]$라고 두자. 복소 주파수 응답은 $H(f)=1+a\exp(-2\pi i fD/f_s)$다. 직접음과 늦은 소리가 같은 방향인 주파수에서는 크기가 $1+a$, 반대 방향인 곳에서는 $|1-a|$가 된다. 1장에서 마이크 두 개를 합칠 때 썼던 위상 계산이 이번에는 **한 마이크에 들어오는 두 경로**에 나타난다.

```{.python .input}
room_rate, delay_samples, reflected = 8000, 8, .5
response = np.zeros(delay_samples + 1)
response[[0, -1]] = [1., reflected]
plot_length = 800
frequencies = np.fft.rfftfreq(plot_length, 1 / room_rate)
measured = abs(np.fft.rfft(response, plot_length))
predicted = abs(1 + reflected * np.exp(-2j*np.pi*frequencies*delay_samples/room_rate))
np.testing.assert_allclose(measured, predicted)
fig, ax = plt.subplots(figsize=(6.6, 3))
ax.plot(frequencies, measured)
ax.set(xlabel="Frequency (Hz)", ylabel="Magnitude", xlim=(0, 4000), ylim=(0, 1.6))
fig.tight_layout()
plt.show()
```

8 kHz에서 8표본은 1 ms다. 500 Hz에서는 반 주기라서 크기가 0.5가 되고, 1 kHz에서는 한 주기라서 1.5가 된다. 주파수마다 비율이 다른 까닭에 녹음 전체에 스칼라 이득 하나를 곱해 방의 효과를 모두 취소할 수 없다. 실제 방에서는 여러 반사가 겹치며 마이크와 말하는 사람이 움직일 수 있다. 뒤의 실습에서는 공개된 방 응답을 같은 문장에 적용해 어느 정도까지 이 모형으로 비교할 수 있는지 살펴본다.

**검산** $a=1$이고 처음으로 두 경로가 반 주기 어긋나는 주파수에서는 어떤 일이 생길까? 사라진 성분을 되찾으려고 그 눈금에서 $Y(f)/H(f)$를 계산하면 분모가 0이 된다. 측정 잡음이 있으면 분모가 작기만 해도 잡음이 확대될 수 있다. ‘필터의 수식을 안다’는 말과 ‘안정적으로 원음을 복원할 수 있다’는 말 사이의 차이를 이 한 눈금에서 확인하자.

## 350 Hz에서 자른다는 말의 수치적 의미

휴대전화에서 받은 음성과 책상 마이크에서 받은 음성이 어떻게 다른지 살피고 싶다. 같은 발화를 두 번 말하면 장치와 발화가 함께 바뀐다. 한 녹음을 복사해 한쪽에만 대역통과 필터를 걸면, 처리 전후 차이를 살필 수 있다. 우선 통과 대역 양끝에 놓인 소리가 실제로 얼마나 남을지 예측해 보자.

16 kHz의 파형에 350 Hz에서 2,000 Hz까지 통과시키는 버터워스 필터를 설계한다. SciPy의 `butter`에서 임계 주파수는 진폭 이득이 통과 대역 기준의 $1/\sqrt{2}$가 되는 위치다. 이득을 제곱하면 전력 비율 1/2이다. 데시벨로 쓰면 $20\log_{10}(1/\sqrt{2})$와 $10\log_{10}(1/2)$가 모두 약 −3.01 dB다. [SciPy 버터워스 필터 설계 문서](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.butter.html)

아래 그림은 음성이 가진 주파수 성분의 크기와 헷갈리기 쉽다. 세로축은 주파수 하나를 넣었을 때 필터가 정상 상태에서 돌려주는 **출력 진폭과 입력 진폭의 비**다. 형태가 정해진 필터이므로 아직 음성 파일이 하나도 없어도 계산할 수 있다.

```{.python .input}
import numpy as np
from scipy.signal import butter, sosfreqz
import matplotlib.pyplot as plt

rate = 16000
sections = butter(4, [350, 2000], btype="bandpass", fs=rate, output="sos")
points = np.array([100, 350, 1000, 2000, 4000])
_, at_points = sosfreqz(sections, worN=points, fs=rate)
gain = np.abs(at_points)
np.testing.assert_allclose(gain[[1, 3]]**2, 0.5)
print(np.round(gain, 4))
freq, response = sosfreqz(sections, worN=2048, fs=rate)
fig, ax = plt.subplots(figsize=(6.0, 2.8))
ax.plot(freq, np.abs(response))
ax.scatter(points, gain)
ax.set(xlabel="Frequency (Hz)", ylabel="Amplitude gain", xlim=(0, 5000))
fig.tight_layout()
plt.show()
```

100 Hz에서는 진폭의 약 0.0034배, 350 Hz에서는 0.7071배, 1 kHz에서는 거의 1배, 2 kHz에서는 0.7071배, 4 kHz에서는 0.0160배가 남는다. 신호를 서로 다른 주파수의 사인파 합으로 나타냈기 때문에 원음의 각 성분에 이득을 곱해 필터의 작용을 생각할 수 있다. 정확한 출력 파형을 합성하려면 위상의 변화도 반영해야 한다.

21장의 영어 ‘five’ 파일 `5_george_8`은 16 kHz로 변환한 뒤 6,480표본이다. 위 필터를 `sosfilt`로 정방향 한 번 적용하면 표본 수는 그대로이고 전체 RMS는 0.05353에서 0.04787로 낮아진다. 350 Hz에서 전력이 절반이 됐다고 해서 녹음 전체의 전력이 절반이 되지는 않는다. 원래 에너지가 어느 주파수에 얼마나 분포했는지에 따라 전체 비율이 달라진다. 이 파일은 21장에서 같은 화자인데도 필터를 거친 뒤 거절된 사례로 다시 만난다.

**검산** 두 RMS의 비에서 전체 레벨 차이를 dB로 계산하자. 약 −0.97 dB가 나온다. 모든 표본에 0.04787/0.05353을 곱해 같은 RMS를 만들 수도 있다. 이 스칼라를 곱한 파형과 필터를 통과한 파형을 스펙트럼에서 비교하면, 100 Hz와 1 kHz의 상대 크기에서 어떤 차이가 보일까?

## 채널을 평균하면 어느 대역이 약해지는가?

1장에서 두 마이크의 같은 문장을 평균했을 때 전체 RMS가 작아지는 현상을 보았다. 어느 대역에서 손실이 컸을까? 두 채널을 따로 주파수로 바꾼 뒤 **크기**를 평균하면 파형을 먼저 평균했을 때와 같은 결과가 나올지 예측해 보자.

한 창, 한 주파수에서 두 채널의 복소 DFT 계수를 $X$와 $Y$라고 쓰자. DFT는 선형이므로 두 파형의 평균을 변환한 계수는 $(X+Y)/2$다. 하지만 전력은 계수의 절댓값을 제곱해야 한다. 켤레복소수를 $Y^*$로 쓰면 다음 식이 나온다.

$$
\left|\frac{X+Y}{2}\right|^2
= \frac{|X|^2+|Y|^2+2\operatorname{Re}(X Y^*)}{4}.
$$

마지막 항이 같은 방향으로 진동하는 성분을 보강하고 반대 방향의 성분을 상쇄한다. $X=1$, $Y=-1$이면 채널별 전력의 평균은 1인데 합성 파형의 전력은 0이다. $Y=i$라면 두 채널은 90도 어긋난다. 각 채널의 전력은 여전히 1이지만 합성 파형의 전력은 1/2이다. 채널별 스펙트럼의 크기만 보관한 파일에는 이 차이를 복원할 상대 위상이 없다.

1장의 VCTK 녹음에 길이 1,024표본짜리 Hann 창을 씌우고 512표본씩 이동하며 추정한 전력 스펙트럼들을 평균한다. 이 방법을 Welch 방법이라고 한다. 각 대역에서 합성 파형 전력의 합을 **두 채널별 전력 평균의 합**으로 나눈다. 모든 눈금의 주파수 폭이 같아 비에서는 그 폭이 약분된다. 이 비의 상용로그에 10을 곱하면 다음 표다. 0 dB는 두 채널의 기준 전력과 같다는 뜻이다. [SciPy의 Welch 전력 스펙트럼 추정](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.welch.html)

| 대역 | 같은 표본 번호끼리 평균 | 34표본을 맞춘 뒤 평균 |
|---|---:|---:|
| 200–500 Hz | −3.11 dB | −0.13 dB |
| 500–1,000 Hz | −8.97 dB | −0.53 dB |
| 1,000–2,000 Hz | −2.31 dB | −0.41 dB |
| 2,000–4,000 Hz | −2.47 dB | −0.87 dB |
| 4,000–8,000 Hz | −2.92 dB | −1.32 dB |

시간차 34/48,000초로 같은 사인파 두 개를 더하면 처음으로 반 주기 어긋나는 주파수는 약 706 Hz다. 실제 발화에서도 정렬 전 가장 많이 줄어든 대역이 그 주파수를 포함한다. 이 일치는 대조해 볼 단서를 준다. 500–1,000 Hz 전체가 같은 양만큼 줄었다거나 이 표가 순음 두 개의 이상적 모형에서 나온 것은 아니다. 마이크별 크기, 위치, 주파수 응답과 주변의 반사가 달라 정렬 후에도 대역별 비가 0 dB에 정확히 닿지 않는다.

**손계산** 500–1,000 Hz에서 정렬 전 비는 $10^{-8.97/10}$, 약 0.127이다. 정렬 후에는 $10^{-0.53/10}$, 약 0.885다. 실제 1장의 명령으로 표를 다시 만든 뒤, 각 대역의 dB 다섯 개를 단순 평균한 값이 전체 RMS 변화와 일치해야 하는지 설명해 보자. 대역마다 원래 들어 있던 전력이 다르고 표에 포함하지 않은 주파수도 있다. 전체 전력을 구하려면 먼저 선형 단위에서 주파수별 기여를 합쳐야 한다.

## 표본 사이에 놓인 주기를 읽을 수 있을까?

2장의 마이크 파형에는 약 230 Hz의 반복이 있었다. 16 kHz로 읽은 배열에서는 69표본이 231.884 Hz, 70표본이 228.571 Hz다. 이 사이 주파수를 가진 목소리도 낼 수 있는데, 앞에서 만든 자기상관 추정기는 왜 둘 중 하나만 출력할까? DFT의 주파수 눈금이 아니라 **지연을 정수 표본만큼 움직이는 탐색**이 만든 간격이다.

일반적으로 지연 $k$와 $k+1$에 대응하는 두 주파수의 차이는 $f_s/[k(k+1)]$이다. $k$가 작을수록 차이가 커진다. 16 kHz에서 40과 41표본은 약 9.76 Hz 차이이고, 160과 161표본은 약 0.62 Hz 차이다. 같은 구현인데도 높은 목소리와 낮은 목소리 근처의 히스토그램 눈금이 다르게 보인다. 22장에서 개인별 기록을 비교할 때 소수점 아래 자릿수가 많다고 그만큼 작은 변화를 구별할 수 있는 것은 아니다.

### 이웃한 점 세 개로 꼭짓점 찾기

자기상관의 국소 최댓값이 $k$에 있고, $k-1,k,k+1$의 점수가 각각 $a,b,c$라고 하자. 세 점 근처의 곡선만 포물선 $g(x)=Ax^2+Bx+C$로 근사한다. 가운데 눈금을 $x=0$으로 두면 $C=b$다. 양 끝식을 더하면 $2A=a-2b+c$, 빼면 $2B=c-a$가 된다. 기울기가 0인 지점 $-B/(2A)$를 원래 지연에 더한다.

$$
\delta=\frac{a-c}{2(a-2b+c)},\qquad \hat f=\frac{f_s}{k+\delta}.
$$

곡선이 오목하고 가운데 점이 양쪽 이상일 때 꼭짓점은 가운데에서 반 표본 이내다. 세 점의 높이가 같으면 어느 방향으로도 움직일 근거가 없다. 이때 코드는 가운데 정수 지연을 그대로 쓴다. 어느 봉우리를 택했는지는 이 계산에서 바뀌지 않는다. 처음부터 두 주기 뒤의 봉우리를 고른 경우에 필요한 수정은 한 표본 안의 보간과 규모가 다르다.

```{.python .input}
def refine_lag(k, a, b, c):
    curvature = a - 2*b + c
    return k + (a-c)/(2*curvature) if curvature < 0 else k

lag = refine_lag(70, .906314178, .938622356, .830285029)
assert round(lag, 3) == 69.730
assert round(16000 / lag, 3) == 229.457
assert refine_lag(70, .8, .8, .8) == 70
```

이 세 값은 F01_sa1의 3.466초를 중심으로 한 마이크 창에서 계산했다. 69표본과 71표본의 점수가 같지 않으므로 꼭짓점은 조금 왼쪽으로 간다. 연구진이 후두 신호에서 추정한 같은 명목 시각의 기준은 230.886 Hz다. 다음 창에 똑같은 보간을 하면 언제나 기준에 가까워질까?

| 중심 시각 | 정수 지연의 후보 | 보간한 후보 | 후두 신호 기준 |
|---:|---:|---:|---:|
| 3.466초 | 228.571 Hz | 229.457 Hz | 230.886 Hz |
| 3.476초 | 231.884 Hz | 231.998 Hz | 231.899 Hz |
| 3.486초 | 235.294 Hz | 234.312 Hz | 235.910 Hz |
| 3.496초 | 235.294 Hz | 236.285 Hz | 237.030 Hz |

첫째와 넷째 줄은 기준 쪽으로, 가운데 두 줄은 반대쪽으로 움직였다. 보간은 마이크의 상관 곡선에 맞췄다. 후두전도계의 추정값에 맞추어 꼭짓점을 정한 적이 없다. 6장의 전체 자료에서 양쪽이 유성인 6,169행을 비교하면 보간 뒤 기준에 가까워진 행은 3,422개다. 음정 거리 $|1200\log_2(\hat f/f_{\mathrm{ref}})|$의 평균은 49.66센트에서 48.98센트로 줄었다. 한 옥타브가 1,200센트이므로 두 배나 절반을 고른 오류 하나는 평균에 크게 기여한다. 이 평균은 주파수를 제시한 행에 한정된 값이다. [공개 기준 궤적과 녹음](https://www.spsc.tugraz.at/databases-and-tools/ptdb-tug-pitch-tracking-database-from-graz-university-of-technology.html)

**실습** 6장의 `tools/track_recording.py`로 자신의 짧은 모노 WAV를 읽어 `accepted_hz`가 여러 줄 같은 구간을 고른다. 그 옆의 `interpolated_hz`도 계속 같은지 확인한다. 나란한 값이 달라졌다면 측정 눈금 안에서 상관 봉우리의 모양이 변했다는 관찰을 기록할 수 있다. 그 차이가 실제 성대 진동수의 변화인지는 같은 시각의 다른 측정이나 반복 관찰이 있어야 더 판단할 수 있다.
