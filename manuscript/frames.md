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

## 같은 표본이 세 번 보일 수 있다

창 길이 400, 이동 간격 160을 시간축 위에 적어 보자. 0번 창은 표본 0부터 399까지, 1번 창은 160부터 559까지, 2번 창은 320부터 719까지를 본다. 350번 표본은 세 창에 모두 들어간다. 그런데 창을 하나 오른쪽으로 움직일 때 녹음 시간이 새로 25 ms씩 증가한다고 계산하면 어떨까? 같은 240표본을 앞 창과 뒤 창에서 두 번 세는 셈이다. 프레임 수에 곱할 값은 무엇을 구하고 싶은지에 따라 달라진다.

| 알고 싶은 것 | 첫 설정에서의 계산 |
|---|---|
| 한 열을 만드는 데 쓰인 음성 길이 | $400/16000=25$ ms |
| 이웃 열 두 개의 중심 사이 | $160/16000=10$ ms |
| 첫 열부터 열 개의 완전한 창이 함께 덮는 길이 | $(400+9\times160)/16000=115$ ms |

창의 시작을 10 ms 간격으로 표시했다고 해서 10 ms마다 독립적인 관측이 생기지는 않는다. 한 번의 박수가 이웃한 여러 열에 보일 수 있다. 반대로 0.49초에 시작한 창을 ‘0.49초의 소리’라고 부르면 그 뒤 25 ms 동안 일어난 변화까지 그 한 시각에 일어난 듯 들린다. 이 책의 그림은 창의 **중심**으로 가로축을 표시하고, 원음을 찾을 때는 **시작과 끝**을 함께 기록한다.

## 변화가 있는 창을 정확히 세기

실험 신호에서는 8,000번 표본부터 800 Hz다. 시작이 $s$인 창이 두 구간을 모두 보려면 $s < 8000 < s+N$이어야 한다. 끝이 8,000에 정확히 닿는 창에는 새 소리가 없다. 파이썬 슬라이스의 오른쪽 끝은 포함하지 않기 때문이다.

```{.python .input}
boundary = 8000
for width, hop, expected in [(400, 160, 2), (1600, 160, 9), (400, 320, 1)]:
    starts = np.arange(0, len(x)-width+1, hop)
    crossing = starts[(starts < boundary) & (boundary < starts+width)]
    assert len(crossing) == expected
    print(width, hop, (crossing/fs).tolist())
```

첫 설정의 두 창은 0.480초와 0.490초에 시작한다. 각각 80표본, 240표본이 새 소리에 해당한다. 두 번째 설정에서는 바뀌는 시각 하나가 무려 아홉 개 창의 내부에 들어간다. 셋째에서는 이동 간격이 커져 전환을 포함한 열이 하나로 줄지만 그것만으로 경계를 더 정확히 찾았다고 판단할 수 없다. 관찰 위치 자체가 더 성기기 때문이다.

## 왜 창 가장자리를 작게 만들까?

프레임을 그대로 잘라 DFT를 계산하면 양끝에 있던 두 표본이 반복되는 주기 경계에서 이웃하는 것으로 해석할 수 있다. 원래 파형의 위상과 절단 위치가 맞지 않을 때 끝과 처음의 값이 크게 벌어진다. Hann 창은 양끝의 가중치를 낮춰 절단부의 영향을 줄인다. 대신 가장자리에 놓인 실제 소리도 작아진다. 같은 에너지의 짧은 사건이 프레임 중앙에 있었는지 가장자리에 있었는지에 따라 측정값이 달라질 수 있다. [SciPy의 창 함수와 스펙트럼 집중도 비교](https://docs.scipy.org/doc/scipy/tutorial/signal.html)

```{.python .input}
N, H = 400, 160
win = np.hanning(N)
click = np.zeros(3*H + N)
click[320] = 1.
for start in [0, 160, 320]:
    windowed = click[start:start+N]*win
    energy = np.sum(windowed**2)
    np.testing.assert_allclose(energy, win[320-start]**2)
    print("start", start, "energy", round(energy, 4))
```

3번의 계산이 본 충격은 모두 같은 320번 표본이다. 320에서 시작한 창에서는 가중치가 0이므로 사건이 아예 보이지 않는다. 반면 160에서 시작한 창에서는 사건이 중앙에 가까워 크게 남는다. 스펙트로그램에서 얇은 세로줄 한 칸을 집어 ‘이때 소리가 정확히 시작했다’고 판정하려면 이 위치 의존성부터 점검해야 한다.

## 실시간이면 가장 이른 출력은 언제인가?

0.490초에 시작하는 25 ms 창의 중심은 0.5025초다. 마이크가 실시간으로 보내는 표본을 사용한다면 0.5025초가 됐을 때는 아직 창의 절반밖에 받지 못했다. 전체 창을 평가하려면 0.515초까지의 입력이 도착해야 한다. 화면의 가로축 시각과 실제로 결과를 표시할 수 있는 시각을 혼동하면 25장의 지연 예산에서 이 대기가 빠진다.

**연습** 첫 설정의 49번째 인덱스가 보는 표본 범위를 적고, 전환점 전후 표본 수를 센다. 창을 절반으로 줄이되 이동 간격은 유지하면 겹치는 구간과 주파수 눈금은 각각 어떻게 달라질까? 7장에서는 같은 좌표를 실제 발화 녹음에 적용한다.
