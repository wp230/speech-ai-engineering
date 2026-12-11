# 6장 소리가 바뀐 순간을 어떻게 찾을까?

한 녹음에 200 Hz와 800 Hz 성분이 있다는 사실만으로는 어떤 소리가 먼저였는지 알기 어렵다. 5장의 DFT를 짧은 시간 구간마다 다시 계산하고 각 결과에 구간의 시작 시각을 붙여 보자. 이 배열이 단시간 푸리에 변환(STFT)이다. [SciPy 신호처리 교재의 Short-Time Fourier Transform](https://docs.scipy.org/doc/scipy/tutorial/signal.html)

```{.python .input}
import numpy as np
import matplotlib.pyplot as plt

fs = 16000
t = np.arange(fs) / fs
x = np.where(t < 0.5, np.sin(2*np.pi*200*t), np.sin(2*np.pi*800*t))
fig, axes = plt.subplots(3, 1, figsize=(7, 6))
for ax, (width, hop) in zip(axes, [(400, 160), (1600, 160), (400, 320)]):
    frames = np.lib.stride_tricks.sliding_window_view(x, width)[::hop]
    power = abs(np.fft.rfft(frames * np.hanning(width), axis=1))**2
    centers = (np.arange(len(frames))*hop + width/2)/fs
    freq = np.fft.rfftfreq(width, 1/fs)
    ax.pcolormesh(centers, freq, 10*np.log10(power.T+1e-8), shading='auto', vmin=-30, vmax=40)
    ax.set(ylim=(0, 1200), ylabel='Hz', title=f'N={width}, hop={hop}')
    assert freq[np.argmax(power[0])] == 200 and freq[np.argmax(power[-1])] == 800
axes[-1].set_xlabel('Frame center (s)')
fig.tight_layout()
plt.show()
```

첫째와 둘째 그림에서 열 사이 간격은 모두 10 ms다. 둘째 그림의 한 열은 100 ms를 함께 보므로 전환점 앞뒤의 두 소리가 한 프레임에 섞일 수 있다. 셋째 그림에서는 관찰 길이를 그대로 두고 시작점만 20 ms 간격으로 놓았다. 주파수 눈금은 같고 시간축에 찍힌 열의 수가 줄어든다.

**연습** 첫 설정의 49번째 인덱스(0부터 시작)가 보는 표본은 7840부터 8239까지다. 해당 구간에 두 순음이 모두 들어가는지 확인하자. 7장에서 같은 좌표를 발화 녹음에 적용한다.
