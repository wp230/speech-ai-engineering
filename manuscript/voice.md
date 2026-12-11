# 2장 같은 높이의 ‘아’와 ‘이’는 왜 다르게 들릴까?

성대를 비슷한 속도로 진동시키면서 입 모양을 바꿔 보자. 성대에서 나온 소리는 목과 입의 공간을 지나고, 이 공간의 모양에 따라 특정 주파수 대역이 강해진다. 반복 속도가 같아도 배음들의 상대적인 크기가 달라지므로 서로 다른 모음을 들을 수 있다. 소스와 필터를 나누는 모형에서 호흡은 기류를 공급하고 성대는 주기적인 음원을 만들며 성도는 그 음원의 스펙트럼을 바꾼다. [UNSW 음향 연구실의 음성 생성 설명](https://www.phys.unsw.edu.au/jw/voice.html)

## 배음 간격과 대역의 높이

125 Hz 음원의 배음은 125, 250, 375 Hz처럼 일정한 간격으로 놓인다. 다음 모형은 그 위치를 고정하고 필터의 중심만 바꾼다. 점의 가로 위치와 세로 높이 중 어느 쪽이 달라질지 먼저 예상하자.

```{.python .input}
import numpy as np
import matplotlib.pyplot as plt

harmonics = 125 * np.arange(1, 25)
fig, ax = plt.subplots()
for centers in [(750, 1250), (250, 2250)]:
    envelope = sum(np.exp(-0.5 * ((harmonics-c)/160)**2) for c in centers)
    ax.plot(harmonics, envelope, 'o-', label=str(centers))
ax.set(xlabel='Frequency (Hz)', ylabel='Relative amplitude')
ax.legend()
plt.show()
```

두 곡선은 강한 대역이 다르지만 모든 점이 같은 배음 격자에 놓인다. 여기서 선택한 두 대역은 원리 설명을 위한 모형값이다. 실제 발화에서 가장 높은 배음 두 개를 읽는 것만으로 성도의 공명 주파수를 결정할 수는 없다.

**연습** 한 사람이 ‘아’와 ‘이’를 각각 길게 소리 내어 녹음한다. 스펙트럼에서 배음 간격이 얼마나 유지되는지 보고, 가장 큰 배음이 바뀌는지 기록한다. 18장에서 이 녹음에 추정기를 적용한다.
