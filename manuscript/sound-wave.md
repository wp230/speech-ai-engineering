# 1장 소리의 크기와 높이는 파형 어디에 보일까?

책상에 마이크를 고정하고 일정한 높이로 모음을 길게 낸다고 하자. 목소리에 힘을 조금 더 주면 화면의 파형이 커진다. 다음에는 목소리 높이만 올린다. 파형에서 무엇을 재야 첫 변화와 두 번째 변화를 구별할 수 있을까?

## 한 지점에서 압력을 기록하기

스피커의 진동판이 앞으로 움직이면 가까운 공기가 압축된다. 뒤로 움직이면 압력이 낮아진다. 이 변화가 공기 중으로 전파된다. 마이크 앞 한 지점에서 압력이 평소보다 얼마나 높거나 낮은지를 시간 순서대로 그린 것이 음압 파형이다. 그림의 가로축은 시간이고 세로축은 압력의 변화량이다. 파형의 봉우리가 공기 입자의 이동 경로를 그린다고 해석하면 두 축을 혼동하게 된다. [OpenStax, University Physics 1권 17.1절](https://openstax.org/books/university-physics-volume-1/pages/17-1-sound-waves)

같은 부분이 되풀이되기까지 걸리는 시간을 **주기**라고 한다. 5밀리초마다 한 번 반복하면 1초에는 200번 반복한다. 주기 $T$를 초로 재면 주파수 $f=1/T$의 단위는 Hz다. 기준선에서 봉우리까지의 높이는 진폭이다. 순음은 두 값을 각각 바꿔 볼 수 있는 가장 간단한 모형이다.

$$x(t)=A\sin(2\pi ft).$$

여기서 $t$는 초, $A$는 진폭이다. $t$가 $1/f$만큼 늘면 사인 함수 안의 각도가 한 바퀴 돌아 원래 값이 된다. $A$를 두 배로 만들면 같은 시각의 높이가 모두 두 배가 된다. 어느 경우에 봉우리 사이 거리가 달라질지 다음 그림을 보기 전에 예상해 보자.

```{.python .input}
import matplotlib.pyplot as plt
import numpy as np

sample_rate = 16000
time = np.arange(320) / sample_rate
fig, axes = plt.subplots(3, 1, sharex=True, sharey=True, figsize=(7, 5))
for ax, (amplitude, hz) in zip(axes, [(0.4, 200), (0.8, 200), (0.4, 400)]):
    wave = amplitude * np.sin(2 * np.pi * hz * time)
    peaks = np.where((wave[1:-1] > wave[:-2]) & (wave[1:-1] > wave[2:]))[0] + 1
    period = time[peaks[1]] - time[peaks[0]]
    np.testing.assert_allclose([wave.max(), 1 / period], [amplitude, hz])
    ax.plot(time * 1000, wave)
    ax.plot(time[peaks] * 1000, wave[peaks], "o")
    ax.set_ylabel(f"{hz} Hz")
axes[-1].set_xlabel("Time (ms)")
fig.tight_layout()
plt.show()
```

세 그림의 축 범위는 같다. 가운데 그림에서는 점의 높이가 두 배가 되고 점 사이는 여전히 5밀리초다. 아래 그림에서는 점의 높이가 첫 그림과 같고 점 사이가 2.5밀리초로 줄어든다. 매번 세로축이 자동으로 확대되는 화면에서는 진폭 차이를 놓칠 수 있다. 두 녹음을 비교할 때는 축의 단위와 범위를 먼저 읽자.

## 200 Hz 성분을 빼도 5 ms마다 반복될까?

모음 파형을 확대해 가장 가까운 봉우리 둘에 점을 찍었다. 두 점 사이는 2.5 ms다. 이 거리만으로 기본주파수를 400 Hz라고 기록해도 될까? 첫 봉우리는 높고 두 번째 봉우리는 낮다. 그다음 높은 봉우리까지 가야 같은 모양이 돌아온다면 답이 달라진다. 주기를 잴 때는 점 하나의 높이가 다시 나타나는 시각보다 **파형의 한 구간 전체가 되풀이되는 가장 짧은 시간**이 중요하다.

400 Hz와 600 Hz인 두 순음을 합쳐 생각해 보자. 2.5 ms 뒤에 400 Hz 성분은 한 바퀴를 돌지만 600 Hz 성분은 한 바퀴 반을 돈다. 두 성분이 함께 출발 때의 위상으로 돌아오는 첫 시각은 5 ms 뒤다. 하나는 두 바퀴, 다른 하나는 세 바퀴를 돌았다. 합의 기본주파수는 200 Hz다. 두 순음을 생성하는 코드 어디에도 200 Hz 사인파를 더하는 줄은 없다. 이런 배음 관계를 가진 복합음에서는 빠진 기본 성분에 해당하는 높이가 들릴 수 있다. 아래 실험에서 검산하는 대상은 물리적인 반복 주기다. 지각한 높이를 알아보려면 사람이 듣고 답한 관찰이 따로 필요하다. [음향학 강의의 배음과 빠진 기본음 설명](https://acousticslab.org/RECA220/PMFiles/Module05.htm)

투명한 종이 두 장에 같은 파형을 그린 뒤 한 장을 오른쪽으로 민다고 생각하자. 겹쳐 있는 구간에서 두 선의 세로 좌표가 같다면 차이는 모든 점에서 0이다. 양수와 음수인 차이가 상쇄되지 않도록 각 차이를 제곱하고 평균한다. 16 kHz 녹음에서 2.5 ms는 40표본, 5 ms는 80표본이다. 두 이동에서 얻을 값을 먼저 예측하자.

```{.python .input}
rate = 16000
t = np.arange(640) / rate
second = np.sin(2 * np.pi * 400 * t)
third = 0.5 * np.sin(2 * np.pi * 600 * t)
mixture = second + third

def shift_error(x, lag):
    return np.mean((x[:-lag] - x[lag:])**2)

for lag in (40, 80, 160):
    print(lag, round(shift_error(mixture, lag), 4))
assert shift_error(mixture, 40) > 0.45
assert shift_error(mixture, 80) < 1e-20
assert shift_error(mixture, 160) < 1e-20

fig, axes = plt.subplots(2, 1, figsize=(6.4, 3.9), sharex=True, sharey=True)
for ax, lag in zip(axes, [40, 80]):
    ax.plot(1000*t[:160], mixture[:160], label="Original")
    ax.plot(1000*t[:160], mixture[lag:lag+160], "--",
            label=f"Shifted by {1000*lag/rate:g} ms")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_ylabel("Amplitude")
axes[-1].set_xlabel("Time (ms)")
fig.tight_layout()
plt.show()
```

80표본과 160표본에서 모두 차이가 거의 0이다. 반복되는 파형은 한 주기 뒤에도, 두 주기 뒤에도 겹친다. 따라서 두 점수만 보고 더 긴 160표본을 택하면 100 Hz를 얻는다. 실제 녹음에 작은 잡음이나 진동 변화가 섞이면 두 번째 주기 쪽이 계산상 미세하게 더 비슷할 수도 있다. 5장에서는 공개 모음 녹음에서 이런 선택 하나가 추정값을 절반으로 내리는 사례를 만난다.

**손으로 바꿔 보기** 600 Hz 성분의 진폭을 절반으로 줄였을 때 40표본 이동의 제곱 오차는 몇 배가 될까? 이 이동에서는 400 Hz 성분의 차이가 0이고 600 Hz 성분만 부호가 바뀐다. 따라서 진폭을 절반으로 줄이면 오차는 4분의 1이다. 아예 0으로 만들면 40표본 이동에서도 파형이 겹친다. 이 경우 남은 순음의 기본주파수는 400 Hz다. 무엇을 지웠는지에 따라 복합음의 주기가 유지될 수도, 달라질 수도 있다.

## 스피커 앞에 마이크를 두 개 놓으면

지금까지는 공기 중 한 지점을 골라 시간에 따라 읽었다. 이번에는 같은 순간에 여러 지점을 읽는다고 생각해 보자. 공기가 압축된 곳에서 진행 방향으로 이동하면 압력이 평상시 값으로 돌아오는 곳, 낮아진 곳, 다시 높아진 곳을 차례로 만난다. 같은 단계가 공간에서 한 번 되풀이되는 거리가 **파장**이다. 주기의 단위는 초, 파장의 단위는 미터다. [OpenStax의 음파와 음속](https://openstax.org/books/university-physics-volume-1/pages/17-2-speed-of-sound)

음속을 $c$, 한 번 반복하는 시간을 $T$라고 하면 그동안 파형은 $cT$만큼 이동한다. 따라서 $\lambda=cT=c/f$다. 이번 방의 음속을 $343\,\mathrm{m/s}$라고 두고 1,000 Hz 소리를 내면 주기는 1 ms, 파장은 0.343 m다. 200 Hz에서는 1초에 되풀이되는 횟수가 5분의 1이므로 한 주기 동안 진행하는 거리가 다섯 배인 1.715 m가 된다. 두 소리 모두 같은 공기에서 같은 속도로 이동한다는 가정을 썼다. 온도가 달라진 방에서도 정확히 같은 파장이 나올 것이라고 기대할 필요는 없다.

스피커에서 첫 번째 마이크보다 두 번째 마이크까지의 경로가 0.1715 m 더 길다면 어떨까? 도착 시간차는 $0.1715/343=0.0005$초다. 1,000 Hz에서는 반 주기다. 첫 번째 마이크에서 봉우리가 관찰되는 순간 두 번째 마이크에는 골이 도착한다. 200 Hz에서는 같은 지연이 한 주기의 10분의 1이다. 같은 거리 차이를 어느 주파수에서 보느냐에 따라 **위상 차이**가 달라진다.

## 같은 크기의 두 채널을 합쳤는데 왜 작아질까?

모노 입력만 받는 음성 모델에 스테레오 녹음을 넣으려고 두 채널의 평균을 취한다. 각 채널을 따로 들으면 충분히 큰데 평균에는 어떤 주파수가 거의 남지 않을 수 있다. 소리가 약해진 원인을 찾을 때에는 원본 두 채널과 평균을 모두 살펴보자.

첫 채널을 $x_1(t)=A\sin(2\pi ft)$로 쓰자. 두 번째는 $x_2(t)=A\sin(2\pi f(t-\tau))$다. 도착이 늦었을 뿐이고 진폭과 주파수는 같다. 두 신호를 더해 2로 나누면 삼각함수 덧셈 공식에서 다음 식이 나온다.

$$\frac{x_1(t)+x_2(t)}{2}
= A\cos(\pi f\tau)\sin(2\pi ft-\pi f\tau).$$

시간에 따라 진동하는 것은 오른쪽의 사인이다. 그 앞의 계수가 평균의 진폭을 정한다. $f\tau=0.5$이면 코사인이 0이어서 두 채널의 평균이 사라지고, $f\tau=1$이면 한 주기 늦게 도착한 신호가 다시 첫 채널과 겹친다. 다음 실습에서는 약화가 생기는 주파수를 직접 예측한 뒤 수치로 확인한다.

```{.python .input}
fs = 16000
t = np.arange(fs) / fs
delay = 0.0005
frequencies = [250, 500, 1000, 2000]
ratios = []
for f in frequencies:
    left = np.sin(2 * np.pi * f * t)
    right = np.sin(2 * np.pi * f * (t - delay))
    mono = (left + right) / 2
    relative_rms = np.sqrt(np.mean(mono**2) / np.mean(left**2))
    np.testing.assert_allclose(relative_rms, abs(np.cos(np.pi*f*delay)),
                               atol=1e-12)
    ratios.append(relative_rms)
    print(f, round(relative_rms, 3))

fig, ax = plt.subplots(figsize=(6.4, 3.1))
hz_grid = np.linspace(0, 4000, 501)
ax.plot(hz_grid, abs(np.cos(np.pi * hz_grid * delay)), label="Predicted ratio")
ax.scatter(frequencies, ratios, label="Measured on sine waves", color="#ab412c")
ax.set(xlabel="Frequency (Hz)", ylabel="Mono RMS / left RMS", ylim=(-.05, 1.1))
ax.legend()
fig.tight_layout()
plt.show()
```

250 Hz 순음은 평균을 낸 뒤 원래 RMS의 약 0.924배, 500 Hz는 0.707배가 된다. 1,000 Hz에서는 수치 오차 수준까지 내려갔다가 2,000 Hz에서는 1로 돌아온다. 그림의 깊은 골은 두 녹음에 소리가 없었다는 뜻이 아니다. 두 채널의 평균을 만들 때 그 성분이 상쇄된 결과다. 실제 방에서는 두 경로의 크기가 다르고 벽에서 반사된 소리도 섞여 골이 0까지 내려가지 않을 수 있다. [OpenStax의 파동 중첩과 위상](https://openstax.org/books/university-physics-volume-1/pages/16-5-interference-of-waves)

**고장 위치 찾기** 마이크 하나를 바꾼 뒤 ASR 오류가 늘었다고 하자. 이 실험만으로 원인을 확정할 수는 없다. 같은 문장의 왼쪽 채널, 오른쪽 채널, 두 채널 평균을 각각 저장한다. 원본 채널에서 이미 소리가 작은지, 평균을 낸 뒤에만 특정 소리가 약해지는지를 나누어 관찰한다. 5장에서는 복합음의 각 주파수 성분을 구해 이 비교를 눈으로 확인한다.

## 크기를 숫자 하나로 남길 때

사인파는 양과 음을 번갈아 지나므로 정수 개의 주기를 단순 평균하면 거의 0이다. 큰 소리와 작은 소리가 모두 0 근처라면 이 평균은 두 소리의 크기를 설명하기 어렵다. 각 표본을 제곱해 부호를 없애고 그 평균에 제곱근을 취하면 원래 신호와 같은 단위의 **실효값(RMS)**이 된다.

$$x_{\mathrm{rms}}=\sqrt{\frac{1}{N}\sum_{n=0}^{N-1}x[n]^2}.$$

정수 개의 주기를 포함하는 순음에서는 사인 제곱의 평균이 $1/2$이므로 RMS는 $A/\sqrt{2}$다. 어느 표본 한 개의 크기도 나머지보다 특별히 중요하지 않은 계산이다. 한편 녹음 장치의 허용 범위를 넘었는지 보려면 전체 실효값보다 가장 큰 절댓값도 중요하다. 조용한 녹음에 짧고 강한 충격음이 한 번 들어가면 두 지표가 서로 다른 이야기를 들려준다.

```{.python .input}
quiet_tone = .1 * np.sin(2 * np.pi * 200 * t)
with_click = quiet_tone.copy()
with_click[0] = .9
for name, signal in [("tone", quiet_tone), ("with click", with_click)]:
    rms = np.sqrt(np.mean(signal**2))
    peak = np.max(abs(signal))
    print(name, round(rms, 5), round(peak, 2))
np.testing.assert_allclose(np.sqrt(np.mean(quiet_tone**2)), .1 / np.sqrt(2))
assert (np.max(abs(with_click)) / np.max(abs(quiet_tone))) > 8.9
```

1초 녹음에서 피크는 0.1에서 0.9로 아홉 배가 된다. 반면 바뀐 것은 16,000개 가운데 한 표본이므로 RMS는 약 0.07071에서 0.07107로 조금만 올라간다. 이 효과는 측정 창의 길이에 의존한다. 충격음 주변 10 ms만 잘라 비교하면 그 한 표본이 전체 평균에서 차지하는 몫이 훨씬 커진다. 6장의 프레임과 33장의 원음 측정에서도 무엇을 분모에 넣었는지 먼저 살펴보자.

## 마이크 거리를 두 배로 하면 무엇이 절반이 될까?

한 녹음에서는 입과 마이크의 거리가 30 cm였고 다음에는 60 cm였다. 두 번째 WAV에서 모음이 작게 보인다. 목소리를 약하게 낸 것인지 마이크를 멀리 둔 효과인지 한 파일만으로는 알 수 없다. 우선 거리가 변했을 때 무엇을 예상할 수 있는지 계산하고, 그 예측이 맞으려면 어떤 가정이 필요한지 적어 보자.

모든 방향으로 같은 음향 파워 $P$를 내는 점음원을 가정한다. 소리를 흡수하거나 반사하는 물체가 없고 음원에서 충분히 떨어져 있다면 같은 파워가 반지름 $r$인 구면을 통과한다. 그 면적은 $4\pi r^2$이므로 단위 면적당 파워인 **음의 세기**는 $I=P/(4\pi r^2)$다. 거리를 두 배로 늘리면 세기는 4분의 1이다. 같은 매질을 지나는 진행파에서는 세기가 실효 음압의 제곱에 비례하므로, 이때 마이크 위치의 실효 음압은 절반이다. 반지름을 두 배로 늘렸을 때 어떤 양이 절반이고 어떤 양이 4분의 1인지 구분해야 한다. [OpenStax, 음의 세기와 거리](https://openstax.org/books/university-physics-volume-1/pages/17-3-sound-intensity)

두 실효 음압의 비를 데시벨로 적으면 $20\log_{10}(p_2/p_1)$이다. 같은 조건에서 두 세기의 비로 쓰면 $10\log_{10}(I_2/I_1)$이다. 위 예에서는 $20\log_{10}(1/2)$과 $10\log_{10}(1/4)$가 모두 약 −6.02 dB다. 진폭에 붙은 20은 ‘파워에 10을 곱한다’는 정의와 파워가 진폭의 제곱에 비례한다는 관계를 합친 결과다. 이 식으로 두 디지털 녹음의 RMS 비를 계산할 수도 있다. 그 경우에는 디지털 레벨의 **차이**를 보고한 것이다. 측정 체인의 보정 없이 두 디지털 RMS 값만으로 방 안의 절대 음압 레벨을 얻을 수 없다.

### 말은 작아지고 배경은 그대로일 때

조용한 녹음의 진폭만 절반으로 줄인 사본을 만든 뒤 음량을 두 배로 키우면 처음 숫자로 돌아온다. 그렇다면 실제 녹음에서 마이크가 멀어졌을 때도 사후에 이득만 올려 주면 될까? 가까운 마이크와 먼 마이크에 **같은 크기로** 들어오는 배경 성분이 있다고 하자. 이 가정에서는 멀어질 때 약해지는 것은 직접음뿐이다. 직접음만 반으로 줄어드는 관측과 녹음 전체에 절반의 이득을 곱한 관측을 구분해 보자.

```{.python .input}
demo_time = np.arange(16000) / 16000
direct_near = 0.2 * np.sin(2 * np.pi * 200 * demo_time)
background = 0.02 * np.sin(2 * np.pi * 700 * demo_time)
direct_far = direct_near / 2
near_mix = direct_near + background
far_mix = direct_far + background

def rms_level(values):
    return np.sqrt(np.mean(values ** 2))

def signal_noise_db(signal, noise):
    return 20 * np.log10(rms_level(signal) / rms_level(noise))

near_snr = signal_noise_db(direct_near, background)
far_snr = signal_noise_db(direct_far, background)
np.testing.assert_allclose([near_snr, far_snr], [20, 13.9794], atol=1e-4)
np.testing.assert_allclose(signal_noise_db(2 * direct_far, 2 * background),
                           far_snr)
np.testing.assert_allclose(2 * far_mix - near_mix, background, atol=1e-15)
print("near", round(near_snr, 2), "far", round(far_snr, 2))
```

가까운 곳에서 직접음 대 배경의 RMS 비는 10, 먼 곳에서는 5다. 먼 녹음을 두 배 키우면 말소리 성분은 원래 크기가 되지만 700 Hz 배경까지 두 배가 된다. 두 믹스의 차를 구한 마지막 단언문에는 그 여분의 배경 한 벌이 남는다. 입력을 직접 합성했기 때문에 여기서는 직접음과 배경을 따로 꺼내 정확한 신호 대 잡음비(SNR)를 구할 수 있었다. 하나로 섞인 실제 WAV에서는 원하는 소리와 배경의 원래 배열을 따로 알 수 없으므로 어느 구간과 가정으로 잡음을 추정했는지도 기록해야 한다.

**측정 노트** 책상에 스피커와 마이크를 놓고 같은 파일을 같은 출력 설정으로 재생한다. 거리 두 개를 적고, 각 거리에서 소리를 내는 구간과 재생 전 배경 구간을 따로 기록한다. 재생 파일, 장치 이득, 자동 음량 조절 사용 여부를 고정할 수 있는지 먼저 확인한다. 거리 두 배에서 정확히 −6.02 dB가 나오지 않았다면 곧바로 발성 차이라고 쓰지 말자. 방의 반사, 음원의 방향성, 배경의 변화는 모두 방금 유도한 점음원 조건에서 벗어난다. 독자의 첫 녹음에는 어느 가정을 통제했는지만 남겨도 21장에서 다른 마이크로 받은 녹음과 비교할 때 도움이 된다.

## 녹음으로 돌아가기

실습의 세로축은 임의 단위다. 같은 파형에 녹음기의 이득을 두 배 적용해도 가운데 그림을 얻을 수 있다. 파형의 높이만으로 말한 사람의 실제 음압을 복원하려면 마이크와 녹음 장치의 보정 정보가 필요하다. 실제 모음에서는 한 주기 안에 작은 봉우리가 여러 개 생길 수도 있다. 그때 인접한 봉우리마다 새 주기가 시작됐다고 세면 높이를 잘못 읽는다. 다음 장에서는 한 번의 반복 안에 여러 주파수 성분이 함께 나타나는 모음을 살펴본다.

## 스스로 확인하기

1. 100 Hz 순음을 20 ms 관찰할 때 완전한 주기는 몇 번 들어갈까? 진폭을 절반으로 줄여도 답이 같은 이유를 설명하고 첫 번째 실습의 주파수를 바꿔 확인하자.
2. 두 마이크의 경로 차이를 절반으로 줄이면 채널 평균이 처음으로 0이 되는 주파수는 어디로 옮겨가는가? 먼저 시간을 계산하고 위 그림에서 답을 확인한다.
3. 모음 녹음의 피크가 커졌는데 RMS는 거의 그대로다. 이 수치만으로 발성이 강해졌다고 판단하기 전에 확인할 시간 구간과 장치 설정을 각각 하나씩 적는다.
