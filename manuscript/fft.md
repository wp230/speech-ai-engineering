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

두 입력의 최고점은 같은 눈금에 놓인다. 차이는 그 옆에 있다. 240 Hz에서 200 Hz 입력의 계수는 수치 오차 수준이고 210 Hz 입력에는 크기가 남는다. 유한한 구간을 직사각형으로 잘랐을 때 격자 사이의 순음은 여러 계수에 걸쳐 나타난다. 그림의 선은 눈금 사이를 읽기 쉽게 이은 것이다. [Harris, 1978, pp. 51–53](https://doi.org/10.1109/PROC.1978.10837)

**연습** 210 Hz가 정확히 정수 눈금에 놓이도록 관찰 구간을 0.1초로 바꿔 보자. 실행하기 전에 표본 수, 눈금 간격, 최고점 인덱스를 적고 위 단언문을 새 조건에 맞춰 바꾸자.
