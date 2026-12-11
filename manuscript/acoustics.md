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

끝에 무음 구간을 붙인 뒤 pYIN으로 기본주파수와 유성 여부를 함께 추정한다. 경계에 걸친 프레임을 피하려고 각 구간의 안쪽만 검사한다. 무성 구간에 0 Hz를 채우고 평균하면 화자가 침묵할수록 평균 음높이가 떨어지는 이상한 보고서가 나온다. 결측값과 유효 프레임 비율을 함께 남기자. [librosa pYIN의 출력 정의](https://librosa.org/doc/main/generated/librosa.pyin.html)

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

**연습** 2장의 ‘아’와 ‘이’에서 같은 길이의 안정된 구간을 골라 위 그래프를 다시 만든다. 추정한 F0에 수직선을 배음 간격으로 놓고 스펙트럼과 비교한다. 성분이 약하거나 예측 곡선이 다른 봉우리를 잡은 프레임을 골라 보류 사유와 원음 시간을 남긴다.
