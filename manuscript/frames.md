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

## 창을 길게 하면 어느 모음이 표에서 사라질까?

5장에서 *hod*의 40 ms를 분석할 때 주파수 눈금은 25 Hz였다. 같은 중심을 고정해 두고 20 ms로 줄이면 눈금은 50 Hz, 80 ms로 늘리면 12.5 Hz가 된다. 두 번째 변경에는 비용이 따른다. 중심 앞뒤로 각각 40 ms의 모음이 남아 있어야 한다. 모음의 전체 길이가 80 ms를 넘더라도 고른 중심이 한쪽에 가깝다면 창이 자음에 걸친다.

실제 파일 m04ih를 종이에 그려 보자. 모음의 시작은 96 ms, 끝은 323 ms, 첫 판독자가 고른 안정 시점은 111 ms다. 길이가 227 ms나 되는데도 중심에서 왼쪽 경계까지는 15 ms뿐이다. 20 ms 창은 [101, 121) ms라서 통과한다. 40 ms 창은 [91, 131) ms이므로 시작 부분 5 ms가 경계를 넘는다. 이 차이는 유성 여부를 판단하는 모델을 한 번도 실행하기 전에 정해진다. 20 ms 창에서 짧은 지연 규칙으로 얻은 후보는 134.5 Hz이고 연구 기록은 135 Hz였다. 40 ms와 80 ms에서는 이 중심에 대한 결과 칸을 비워 둔다. [Hillenbrand 자료의 timedata.dat와 vowdata.dat](https://github.com/santiagobarreda/hillenbrand_et_al_1995/tree/7fee5b548ad3898b1d0be3755253f1cb33ad083d)

```sh
uv run --locked python tools/pitch_candidates.py --archive h95-alldata.zip --window-ms 20 > pitch20.csv
uv run --locked python tools/pitch_candidates.py --archive h95-alldata.zip --window-ms 40 > pitch40.csv
uv run --locked python tools/pitch_candidates.py --archive h95-alldata.zip --window-ms 80 > pitch80.csv
```

해석 목표를 두 개 세워 보자. 단어 하나를 넣을 때마다 기준 F0와 5% 이내인 값을 몇 번 돌려받는가? 그리고 **같은 파일들끼리** 비교하면 창 길이에 따라 그 횟수가 어떻게 달라지는가? 세 파일의 행 수는 각각 1,668이다. 이번 실험에서 보류 사유는 모두 창이 모음 경계를 넘은 경우였다. 다음 표의 ‘일치’는 모두 5장에 나온 짧은 지연 규칙과 연구 F0의 비교다.

| 창 길이 | 눈금 간격 | 창 전체가 핵 안인 파일 | 그 파일에서 일치 | 세 길이 모두 측정 가능한 1,225건에서 일치 |
|---|---:|---:|---:|---:|
| 20 ms | 50 Hz | 1,657 | 1,540 | 1,161 |
| 40 ms | 25 Hz | 1,571 | 1,503 | 1,182 |
| 80 ms | 12.5 Hz | 1,225 | 1,186 | 1,186 |

모든 입력을 세면 20 ms 설정이 1,540건으로 가장 많은 일치값을 반환했다. 세 길이가 모두 통과한 녹음으로 한정하면 80 ms에서 1,186건, 20 ms에서 1,161건이다. 같은 표에서 이 두 문장을 모두 읽을 수 있다. 긴 창이 유리해 보일 때 짧은 창에서만 측정할 수 있던 녹음이 빠졌는지 확인해야 한다. 반대로 값이 많이 반환됐다는 사실만으로 개별 값의 정밀도가 높다고 단정할 수도 없다. CSV에서 파일 이름으로 집합을 교차시키면 입력을 고정하고 비교할 수 있다.

주파수 눈금 간격만으로 이 결과를 설명할 수도 없다. 지연을 고르는 계산은 5장의 FFT 최고점 규칙과 다르다. 예를 들어 16 kHz에서 160 Hz 목소리의 한 주기는 100표본이다. 20 ms 창의 320표본을 100표본 밀면 비교에 220쌍이 남고 80 ms의 1,280표본에서는 1,180쌍이 남는다. 비교에 참여하는 양은 증가하지만 그동안 실제 목소리의 높이가 변했을 가능성도 생긴다. 무엇이 달라졌는지 설명할 때에는 창 길이, 포함된 구간, 추정 방법을 같이 적자.

**실습** 자기 문장에서 모음의 양쪽 경계와 중심을 초로 적는다. 시작을 $a$, 끝을 $b$, 중심을 $c$라고 쓰고 창이 핵 안에 완전히 들어가는 최대 길이를 $2\min(c-a,b-c)$로 먼저 구한 뒤 세 길이의 결과를 예측한다. 로컬 WAV 모드는 연구 주석을 읽지 않으므로 이 검사는 독자가 직접 한다. 프로그램의 `status`가 `measured`라도 창이 자음에 걸쳤다면 그 모음의 비교표에서 보류하고, 어떤 경계를 넘었는지 기록한다.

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

## 마이크가 400개씩 보내 주지 않는다면

창 길이는 분석자가 정하지만 한 번에 도착하는 표본 수는 장치가 정한다. 첫 호출에서 239개, 두 번째에서 161개를 받았다고 하자. 둘을 합쳐 첫 창을 만들 수 있다. 그 뒤 400개를 전부 버리면 160번에서 시작해야 할 두 번째 창의 앞부분까지 사라진다. 첫 창을 출력한 뒤 버릴 양은 이동 간격인 160개다. 160번부터 399번까지의 240개는 다음 호출에서 다시 쓴다.

아래 코드는 아직 다음 창을 완성하지 못한 표본을 보관한다. 검산할 때는 제일 먼저 주파수 값 대신 **창의 시작 표본 번호**를 대조한다. 같은 입력에서 160번으로 시작해야 할 열이 400번으로 옮겨졌다면 FFT 내부를 아무리 점검해도 시간축 오류는 고쳐지지 않는다.

```{.python .input}
def stream_spectrum(chunks, width, hop):
    if not 0 < hop <= width:
        raise ValueError("Use overlapping or adjacent windows")
    pending = np.empty(0)
    start = 0
    window = np.hanning(width)
    for chunk in chunks:
        pending = np.concatenate((pending, chunk))
        while len(pending) >= width:
            yield start, np.fft.rfft(pending[:width] * window)
            pending = pending[hop:]
            start += hop

# 같은 녹음을 장치에서 서로 다른 크기로 받았다고 가정한다.
cuts = [239, 400, 401, 1234, 7777, 8000, 8001]
received = list(stream_spectrum(np.split(x, cuts), 400, 160))
expected_starts = np.arange(0, len(x) - 400 + 1, 160)
expected = np.stack([np.fft.rfft(x[s:s+400] * np.hanning(400))
                     for s in expected_starts])
np.testing.assert_array_equal([s for s, _ in received], expected_starts)
np.testing.assert_allclose(np.stack([v for _, v in received]), expected)
assert not list(stream_spectrum([x[:399]], 400, 160))
print("frames", len(received), "final start", received[-1][0])
```

이 1초 신호에서는 98개 열이 생기고 마지막 시작은 15,520번이다. 이 창이 읽는 마지막 표본은 15,919번이다. 녹음 끝에 남은 80개는 어느 완전한 새 창도 만들지 못한다. 마지막 호출이 끝났을 때 메모리에는 이 80개 외에 직전 창과 겹쳤던 표본도 남아 있으므로, 단순히 버퍼 길이를 출력해서 ‘분석에서 빠진 시간’이라고 부르면 틀린다. 끝을 0으로 채워 열을 하나 더 만드는 규약도 가능하다. 그때는 새 열에서 실제 녹음이 차지한 표본 수를 함께 적어야 한다.

**검산** 같은 녹음을 단 한 번에 전달해도 위의 98개 시작 번호와 복소 스펙트럼이 유지되어야 한다. 반대로 각 호출을 독립된 파일로 여기고 끝의 미완성 창을 버리면, 도착 크기가 우연히 달라졌다는 이유만으로 다른 특징을 얻게 된다. 25장에서 네트워크 패킷을 자를 때도 이 두 경계를 구분한다.

## 조각난 창을 이어 붙이면 원음이 돌아올까?

독자가 “국물”을 녹음하고 첫 음절과 두 번째 음절의 경계를 표시했다. 다른 사람이 그 표시를 확인하려면 경계 앞뒤를 다시 들을 수 있어야 한다. 만약 원음 대신 STFT만 보관했다면 무엇을 되돌릴 수 있을까? 앞에서 만든 `received`의 각 항목에는 시작 표본 번호와 **복소수** 스펙트럼이 들어 있다. 한 창을 역변환하면 그 창의 가중치가 곱해진 400개 표본이 나온다. 여기까지는 5장의 네 표본 역변환과 같은 연산이다.

먼저 창 두 개만 손으로 합쳐 보자. 어떤 시각의 원래 표본이 0.8이고 두 창의 가중치가 각각 0.25와 0.75라면 역변환 뒤 그 시각의 값은 0.2와 0.6이다. 이번에는 두 창의 가중치 합이 우연히 1이어서 더하면 0.8이 된다. 가중치가 0.5와 0.75라면 합이 1.25이고 결과가 1.0으로 부풀어 오른다. 창을 겹치게 배열했다는 사실만으로 원래 크기가 보존되지는 않는다.

다음 구현에서는 합성할 때도 분석 창과 같은 창을 한 번 더 곱한다. 앞의 0.25와 0.75 예에서 분자는 $0.2\times0.25+0.6\times0.75=0.5$다. 그 위치의 가중치 제곱합 $0.25^2+0.75^2=0.625$로 나누면 다시 0.8이다. 이 규칙을 전체 시간축에 적용하려면 원음과 같은 길이의 배열 두 개를 만든다. 하나에는 겹쳐진 표본을, 다른 하나에는 그 위치에서 실제로 더한 가중치의 제곱을 쌓는다. [SciPy의 STFT 복원 조건과 식](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.check_NOLA.html)

```{.python .input}
def recover_frames(spectra, window, length):
    weighted = np.zeros(length)
    weight_sum = np.zeros(length)
    for start, spectrum in spectra:
        interval = slice(start, start + len(window))
        from_fft = np.fft.irfft(spectrum, n=len(window))
        weighted[interval] += from_fft * window
        weight_sum[interval] += window**2
    reliable = weight_sum > 1e-12
    result = np.full(length, np.nan)
    result[reliable] = weighted[reliable] / weight_sum[reliable]
    return result, reliable

recovered, valid = recover_frames(received, np.hanning(400), len(x))
np.testing.assert_allclose(recovered[valid], x[valid], atol=1e-10)
np.testing.assert_array_equal(np.flatnonzero(~valid),
                              np.r_[0, 15919:16000])
print("recovered", valid.sum(), "unobserved", (~valid).sum())
```

복원 가능한 위치는 15,918개다. 시작점 0번과 마지막 완전한 창의 끝점 15,919번에는 Hann 가중치가 0이고, 15,920번부터 끝까지 80개는 완전한 창에 한 번도 들어가지 않았다. 출력에 `NaN`을 남기면 ‘자료에서 정할 수 없는 표본’과 ‘관측한 값이 우연히 0인 표본’을 구분할 수 있다. 부동소수점 계산에서는 0에 아주 가까운 수로 나누는 일도 피해야 하므로 코드가 허용한 분모의 하한까지 명시했다.

그렇다면 녹음 양 끝도 필요할 때에는 어떻게 해야 할까? 분석 전에 양쪽에 400개씩 0을 덧대자. 0을 넣은 길이를 기록해 두었다가 복원한 뒤 원본의 위치만 자른다. 원본의 0번 표본은 이제 확장된 배열의 400번에 있어서 창 가장자리 외에 다른 창의 안쪽에서도 관측된다.

```{.python .input}
margin = 400
padded = np.pad(x, (margin, margin))
padded_frames = stream_spectrum([padded], 400, 160)
padded_back, padded_valid = recover_frames(padded_frames, np.hanning(400),
                                           len(padded))
original_region = slice(margin, margin + len(x))
assert padded_valid[original_region].all()
np.testing.assert_allclose(padded_back[original_region], x, atol=1e-12)

opposite = list(stream_spectrum([-x], 400, 160))
np.testing.assert_allclose(abs(opposite[20][1]), abs(received[20][1]))
np.testing.assert_allclose(opposite[20][1], -received[20][1])
```

마지막 두 줄은 무엇을 저장할지 결정하는 데 쓰는 반례다. 모든 표본의 부호를 뒤집은 녹음은 입력 배열이 달라도 모든 창에서 같은 크기 스펙트럼을 갖는다. 따라서 크기만 남긴 스펙트로그램으로는 적어도 이 두 배열을 구별할 수 없다. 7장에서는 전력을 Mel 대역별로 합하면서 어떤 세부 차이가 더 사라지는지도 보게 된다. 33장의 발화 보조 실습이 나중에 원음의 정확한 구간을 들려줄 수 있는 이유는 그 특징을 거꾸로 풀어서가 아니라 원래 녹음과 표본 좌표를 함께 가지고 있기 때문이다.

## 네트워크 경계에서 방의 꼬리가 끊어진다면

5장의 두 표본 방에 짧은 입력 네 개를 보낸다. 샘플이 $[2,-1,3,1]$일 때 첫 두 표본만 먼저 왔다고 하자. 이 조각의 합성곱은 $[2,0,-0.5]$다. 다음 조각 $[3,1]$의 합성곱은 $[3,2.5,0.5]$다. 두 결과를 단순히 이어 붙이면 길이가 6인데 전체 입력의 합성곱 길이는 $4+2-1=5$다. 늘어난 한 칸은 실제로 시간이 더 흘렀다는 표시일까?

첫 출력의 마지막 −0.5는 원음 2번 시각에 도착해야 할 꼬리다. 둘째 출력의 첫 3도 원음 2번에 들어간다. 둘은 서로 다른 소리를 같은 시각에 더해야 하는 항이다. 따라서 올바른 합은 $[2,0,2.5,2.5,0.5]$다. 각 조각의 입력 시작 인덱스를 출력에서도 그대로 사용하는 방법을 겹쳐 더하기(overlap-add)라고 부른다. 6장의 STFT 복원에서 분석 창을 여러 번 곱한 효과를 보정했던 것과 달리 여기서 겹치는 양은 **필터의 기억 길이**가 결정한다. [SciPy의 overlap-add 합성곱](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.oaconvolve.html)

```{.python .input}
def convolve_chunks(chunks, impulse):
    if not len(impulse):
        raise ValueError("Use a non-empty impulse response")
    has_input = False
    tail = np.zeros(len(impulse) - 1)
    for chunk in chunks:
        if not len(chunk):
            continue
        has_input = True
        filtered = np.convolve(chunk, impulse)
        filtered[:len(tail)] += tail
        yield filtered[:len(chunk)]
        tail = filtered[len(chunk):]
    if has_input and len(tail):
        yield tail

short_input = np.array([2., -1., 3., 1.])
two_paths = np.array([1., .5])
pieces = list(convolve_chunks([short_input[:2], short_input[2:]], two_paths))
np.testing.assert_allclose(np.concatenate(pieces), [2., 0., 2.5, 2.5, .5])
print("output for two chunks and final tail", [p.tolist() for p in pieces])
```

각 호출에서 현재 입력 길이만큼만 내보내고 나머지를 다음 호출로 넘겼다. 마지막 실제 입력이 끝난 뒤에는 꼬리를 한 번 더 내보낸다. 이 마지막 한 번이 없다면 문장 끝의 반사음이 잘린다. 입력 길이에 딱 맞춘 파일이 필요한 7장의 비교 실험에서는 자른 길이와 사라진 부분의 에너지를 명시한다. 재생기처럼 방의 울림까지 끝까지 전달해야 하는 프로그램이라면 꼬리를 내보내야 한다.

### 한 패킷보다 응답이 길어도 같은가?

이 방식이 성립하려면 입력 조각이 방 응답보다 길어야 할까? 첫 조각을 오직 한 표본만 보냈다고 생각해 보자. 그 한 표본도 응답 길이 전체에 영향을 준다. 다음 한 표본을 받으면 아직 남은 이전 꼬리와 새 필터 출력을 겹치는 위치에 더하면 된다. 아래에서는 이동 간격을 규칙적으로 맞추지 않고 길이 1인 조각, 빈 조각, 응답보다 긴 조각을 섞어 시험한다.

```{.python .input}
rng_room = np.random.default_rng(13)
known_input = rng_room.normal(size=257)
known_room = np.zeros(17)
known_room[[0, 6, 16]] = [1., .4, -.2]
packets = np.split(known_input, [1, 2, 2, 12, 103, 104, 250])
whole = np.convolve(known_input, known_room)
streamed = np.concatenate(list(convolve_chunks(packets, known_room)))
np.testing.assert_allclose(streamed, whole, atol=1e-12)
forgetful = np.concatenate([np.convolve(p, known_room)[:len(p)]
                            for p in packets if len(p)])
different = np.flatnonzero(abs(forgetful - whole[:len(known_input)]) > 1e-10)
print("first disagreement", different[0], "omitted tail", len(whole) - len(known_input))
assert different[0] == 6
assert not list(convolve_chunks([np.empty(0)], known_room))
```

첫 차이가 패킷이 갈린 1번이나 2번이 아니라 6번에서 나타난다. 이 방에서 처음으로 0이 아닌 지연 성분이 여섯 표본 뒤에 오기 때문이다. 6번 시각에는 첫 표본의 반사가 도착해야 하지만 상태를 잊은 처리기는 그 값을 갖고 있지 않다. ‘마지막 몇 글자가 사라진다’는 버그를 만났을 때에도 글자 단위부터 살피기 전에 표본 단위에서 청크 경계를 통과한 결과를 비교할 수 있다.

**어디까지 기다릴 것인가?** 길이 2,320인 방 응답을 8 kHz에서 사용하면 마지막 입력 이후의 완전한 꼬리는 최대 2,319표본, 약 290 ms다. 그렇다고 시스템이 첫 출력을 내기 전에 반드시 290 ms를 기다려야 하는 것은 아니다. 인과적인 필터의 첫 출력은 첫 입력과 응답의 첫 계수로 계산할 수 있다. 실제 대기는 처리기를 몇 표본씩 호출하는지에도 달려 있다. 25장의 서비스 지연 예산을 세울 때 첫 출력의 대기, 마지막 꼬리의 길이, 배치가 차기를 기다린 시간을 별도로 기록해 보자.

## ‘사’의 마찰음이 끝난 시각은 스펙트로그램의 어느 열인가?

서울 코퍼스의 ‘집에 사골 국물 끓이는’ 구간을 다시 열자. 2장에서는 ‘사’의 처음과 끝에서 각각 30 ms를 잘라 비교했다. 이제 두 조각 **사이**를 들여다본다. 연구진의 음소 줄에서 마찰음 `s0`가 끝나고 모음 `aa`가 시작하는 시각은 원본 녹음 기준 384.873187초다. 3장에서 꺼낸 `gukmul-context.wav`의 첫 표본은 원본의 8,479,465번 표본이다. 두 좌표계를 맞추면 경계가 발췌본의 6,989번 표본, 곧 약 316.96 ms에 놓인다. [서울 코퍼스의 녹음과 전사 체계](https://doi.org/10.13064/KSSS.2015.7.2.103)

![같은 한국어 ‘사’의 스펙트로그램. 위는 10 ms, 아래는 50 ms Hann 창이다. 세로 점선은 연구진이 표시한 같은 음소 경계다.](figures/seoul-boundary-windows.png)

그림은 3장의 발췌본에서 다음 명령으로 다시 그릴 수 있다.

```sh
uv run --locked python tools/boundary_windows.py gukmul-context.wav my-spectrogram.png
```

두 그림 모두 이동 폭은 약 5 ms이고 FFT는 2,048점이다. 세로축 눈금과 색 범위도 같다. 위 그림의 215–255 ms 부근을 보면 높은 주파수의 에너지가 여러 열에 걸쳐 나타난다. 아래 그림의 330–360 ms 부근을 보면 모음의 낮은 배음이 가로줄로 갈라진다. 같은 주파수 눈금을 쓴 두 그림이 다르게 보이는 것은 한 열을 만들 때 실제로 관찰한 표본 수가 다르기 때문이다. 공통 눈금까지 영을 채워도 짧은 창의 실제 관찰 시간이 길어지지는 않는다.

세로 점선과 가장 가까운 열 하나가 경계를 ‘소유’한다고 생각해 보자. 그림 아래에서 그 열 왼쪽에 있으면 전부 마찰음일까? 표본 6,989의 앞뒤를 **모두** 보는 열을 세면 답이 달라진다. 아래 표에서는 창 시작을 포함하고 끝을 제외하며 창의 중심은 첫 표본과 마지막 표본 위치의 평균으로 정했다. 22,050 Hz에서 5 ms와 10 ms에 해당하는 이동 폭은 반올림하면 각각 110표본과 220표본이다.

| 창 길이 | 이동 폭 | 경계 양쪽을 보는 열 수 | 경계에 가장 가까운 열 중심 |
|---:|---:|---:|---:|
| 10 ms | 5 ms | 2 | 319.25 ms |
| 10 ms | 10 ms | 1 | 314.26 ms |
| 25 ms | 5 ms | 5 | 316.78 ms |
| 25 ms | 10 ms | 2 | 321.77 ms |
| 50 ms | 5 ms | 10 | 319.30 ms |
| 50 ms | 10 ms | 5 | 314.31 ms |

이 표에서 316.78 ms가 원 주석과 가장 가깝다. 그렇다고 그 열이 경계를 가장 정확히 *발견했다*는 뜻일까? 이 계산은 소리의 값조차 읽지 않았다. 이미 아는 표본 번호를 주어진 창의 격자에 대조했을 뿐이다. 정확히 이 구별을 확인하려고 아래 셀은 녹음 표본 수, 표본율, 원 주석 좌표만 받아 계산한다.

```{.python .input}
import numpy as np

rate_hz = 22050
cut = round(384.87318733491 * rate_hz) - 8479465
assert cut == 6989
for window_ms in (10, 25, 50):
    width = round(rate_hz * window_ms / 1000)
    for step_ms in (5, 10):
        step = round(rate_hz * step_ms / 1000)
        left = np.arange(0, 37302 - width + 1, step)
        spans_cut = (left < cut) & (left + width > cut)
        center = left + (width - 1) / 2
        nearest = center[np.argmin(abs(center - cut))]
        print(window_ms, step_ms, spans_cut.sum(), round(1000*nearest/rate_hz, 2))
```

### 원 주석을 가리고 시험하기

‘3 kHz 위의 성분이 줄면 모음이 시작됐다고 하자’는 가설을 세워 보자. 260–370 ms 구간에서 처음으로 고주파 비중이 0.25 미만인 열을 찾는다. 25 ms 창, 5 ms 이동에서 고른 중심은 261.90 ms였다. 원 주석보다 약 55.06 ms 빠르고 탐색을 시작하자마자 조건을 만족했다. 고주파 성분이 그림에 보이는 것과 전체 에너지 중 큰 비율을 차지하는 것은 다른 관찰이다. 이 사례에서 문턱을 주석에 맞게 다시 조정하더라도 같은 문턱이 처음 듣는 사람에게서 통할지는 새 녹음으로 시험해야 한다.

```python
import numpy as np
import soundfile as sf

waveform, rate = sf.read("gukmul-context.wav")
assert waveform.shape == (37302,) and rate == 22050
width, step = round(rate * .025), round(rate * .005)
frames = np.lib.stride_tricks.sliding_window_view(waveform, width)[::step]
spectrum = np.fft.rfft(frames * np.hanning(width), axis=1)
squared = abs(spectrum)**2
freq = np.fft.rfftfreq(width, 1/rate)
share = squared[:, freq >= 3000].sum(1) / np.maximum(squared.sum(1), 1e-20)
center_s = (np.arange(len(frames))*step + (width - 1)/2) / rate
matches = np.flatnonzero((center_s >= .260) & (center_s <= .370) & (share < .25))
print(None if not len(matches) else round(center_s[matches[0]]*1000, 2))
```

**연습** 발췌본의 시작 표본을 실수로 110표본 늦게 기록했다고 하자. 파형에 손대지 않았다면 스펙트로그램은 그대로이지만 점선은 약 4.99 ms 왼쪽으로 옮겨진다. 오차가 한 번의 프레임 이동과 비슷하다. 다른 분석기의 그림과 경계를 비교할 때 파일의 원점, 창의 위치 규약, 검출기 출력 중 무엇부터 맞춰야 하는지 표본 단위로 설명해 보자.

## 음높이를 유지하면서 문장을 짧게 만들 수 있을까?

4장에서 배열을 짧게 만든 뒤 원래 표본율로 재생했더니 음높이도 올라갔다. 이제 1초짜리 200 Hz 순음을 0.8초로 줄이되 한 주기는 여전히 5 ms가 되게 해 보자. 결과에는 약 160주기가 들어가야 한다. 원음의 200주기를 모두 좁은 시간에 넣으면 이미 답이 달라진다. 위상 보코더(phase vocoder)는 입력의 어느 시각을 읽을지와 출력의 진동을 얼마나 진행시킬지를 각각 계산한다. [Ellis의 위상 보코더 설명](https://www.ee.columbia.edu/~dpwe/resources/matlab/pvoc/)

STFT의 한 칸을 복소수로 쓰면 크기와 각도를 얻는다. 창 길이가 $N$, 이동 폭이 $H$표본이면 정확히 $k$번째 주파수 칸 중심에서 진동하는 순음은 창을 한 번 옮길 때 $2\pi kH/N$ 라디안 진행한다. 실제 각도가 이 예상과 얼마나 어긋나는지 재면 칸 중심에서 살짝 벗어난 성분도 추적할 수 있다. 단, 각도는 한 바퀴 돌면 같은 수로 보인다. 그래서 두 각도의 차에서 예상량을 뺀 뒤 이를 $-\pi$와 $\pi$ 사이의 대표 각도로 돌려놓는다.

```{.python .input}
import numpy as np

rate, width, hop, k = 16000, 256, 64, 3
expected = 2*np.pi*k*hop/width
observed = np.angle(np.exp(2j*np.pi*200*hop/rate))
residual = np.angle(np.exp(1j*(observed-expected)))
frequency = (expected+residual)*rate/(2*np.pi*hop)
print(round(observed, 3), round(residual, 3), round(frequency, 1))
```

이 예에서 칸의 중심은 187.5 Hz다. 관측한 각도 차는 약 −1.257 라디안이지만 한 바퀴를 감안한 잔차는 약 +0.314 라디안이다. 출력 한 칸에 예상량과 이 잔차를 더하면 200 Hz가 나온다. 음높이를 보존하려고 원신호에서 정보를 가져오는 방식이다. 실제 음성에서는 한 칸에 여러 성분이 섞이므로 이 해석은 근사다.

### 출력의 시계를 한 칸씩 진행시키기

1.25배속에서 출력의 0, 1, 2, 3번째 열이 읽을 입력 위치는 0, 1.25, 2.5, 3.75다. 예컨대 2.5에서는 입력 2열과 3열의 크기를 절반씩 섞는다. 출력의 각도는 앞서 누적한 값으로 정하고 다음 출력까지 한 번의 이동 폭에 해당하는 각도만큼 더한다. 이렇게 만든 복소수 열을 원래 이동 폭으로 역변환한다. 실습 도구는 1,024표본 창과 256표본 이동을 사용하고 마지막에 목표 길이로 맞춘다. 한 번에 한 성분의 위상을 추적하는 이 단순한 구현에서는 타격음 같은 순간적 변화가 흐려질 수 있다. [librosa 구현과 적용 한계](https://librosa.org/doc/0.11.0/generated/librosa.phase_vocoder.html)

```bash
uv run --locked python tools/change_speed.py gukmul-context.wav speed-125 --center .349 --speed 5/4 --figure
```

3장의 서울 코퍼스 발췌본을 써도 되고 자신의 단일 채널 WAV와 들리는 모음의 중심 시각을 써도 된다. 새 출력 폴더에는 원음, 단순 배속, 위상 보코더 결과가 같은 표본율로 저장된다. 세 파일을 순서대로 듣고 한 모음의 높이와 자음의 시작을 따로 비교하자. 18장에서는 이 폴더의 측정표와 그림을 읽는다.

| 입력 신호와 속도 | 단순 배속 | 위상 보코더 |
|---|---:|---:|
| 16 kHz, 1초, 200 Hz 순음, 1.25배 | 12,800표본, 250 Hz | 12,800표본, 200 Hz |
| 같은 순음, 0.8배 | 20,000표본, 160 Hz | 20,000표본, 200 Hz |
| 8,000번에 임펄스 하나, 1.25배 | 최대 절댓값 위치 6,400 | 최대 절댓값 위치 6,656 |

**경계의 검산** 마지막 줄의 입력은 0.5초에만 한 표본이 솟은 파형이다. 길이가 0.8배가 되면 그 점은 0.4초로 옮겨질 것이라고 예상할 수 있다. 단순 배속에서는 예상이 맞았다. 위상 보코더의 최대점은 0.416초였다. 입력 점을 7,900번이나 8,200번으로 옮겨 다시 계산하면 최대점과 예상 위치의 차이도 달라진다. 문장 길이가 정확히 맞아도 원래의 음소 경계를 비율 하나로 옮긴 곳에 실제 사건이 놓이는지는 따로 확인해야 한다.

## 표의 321번 줄은 WAV의 몇 초인가?

2장에서 마이크 파형과 후두 파형을 같은 40 ms만큼 잘랐다. 이제 연구진이 제공한 F0 표에서 여기에 해당하는 줄을 찾으려 한다. 이 표에는 Hz, 유성 확률, 크기 추정값, 상관값이 있고 시각 열은 없다. 기술 보고서는 기준표 추출에 사용한 창 길이를 32 ms, 창 이동을 10 ms로 적었다. 첫 줄의 시각을 어디에 놓을지 명시하지 않고 두 파일의 321번 줄을 바로 비교하면 어떤 가정을 하게 될까? [PTDB-TUG 기술 보고서의 추출 명령과 열 정의](https://www2.spsc.tugraz.at/databases/PTDB-TUG/DOCUMENTATION/PTDB-TUG_REPORT.pdf)

WAV 표본을 0번부터 세고 첫 32 ms 창이 0초에서 시작한다고 가정하자. 그러면 창 **중앙에 붙인 명목 시각**은 16 ms다. 이 교재에서는 기준표의 0번 줄을 여기에 놓는 비교 규약을 사용한다. 행 $i$의 시각은 $t_i=0.016+0.010i$초다. 이는 각 행의 표지를 정하는 선택이다. 후두 신호에 적용한 필터와 추출기의 내부 지연까지 실험으로 잰 값은 아니다. 그래서 뒤에서 이 규약을 좌우로 10 ms 움직여 본다.

마이크에서는 비교 시각을 중심으로 앞뒤 20 ms씩, 총 40 ms를 쓴다. 기준표가 한 줄을 만드는 데 쓴 창과 마이크에서 한 값을 추정하는 데 쓴 창의 길이가 다르다. 비교를 가능하게 하는 공통 키는 배열의 모양이 아니라 **파일 이름과 원본 시계에 놓은 중심 시각**이다.

| 기준표의 행 | 명목 중심 | 16 kHz 마이크에서 쓰는 표본 [시작, 끝) | F01_sa1 기준 F0 |
|---:|---:|---:|---:|
| 320 | 3.216초 | [51,136, 51,776) | 유성 표지 없음 |
| 321 | 3.226초 | [51,296, 51,936) | 229.13 Hz |
| 322 | 3.236초 | [51,456, 52,096) | 229.12 Hz |

예를 들어 행 321의 중심 표본은 $3.226 \times 16000=51616$이다. 프레임의 길이가 짝수여서 시작 표본을 포함하고 끝 표본을 제외하면 정확히 640개다. 한 칸 앞뒤로 움직일 때마다 160개를 새로 읽고 480개는 직전 창과 공유한다. 따라서 이웃한 두 줄의 판단을 독립적인 녹음 두 건으로 세면 실제보다 많은 관찰을 했다고 착각하기 쉽다.

```{.python .input}
def frame_span(row, first_center_ms):
    mid = (first_center_ms + 10 * row) * 16
    return mid - 320, mid + 320

assert frame_span(321, 16) == (51296, 51936)
assert frame_span(321, 6) == frame_span(320, 16)
assert frame_span(321, 26) == frame_span(322, 16)
```

### 10 ms 어긋난 표를 진짜 음성에 대보기

기준표는 고정하고 마이크 창만 10 ms 먼저, 명목 위치, 10 ms 나중에 읽자. 2장에서 살펴본 F01_sa1의 행 321에 대해 세 위치에서 얻은 주기성 점수는 각각 0.291, 0.657, 0.832다. 가장 이른 위치에서도 코드가 후보로 내놓은 값은 약 296 Hz다. 주기성 점수가 0.70 이상일 때에만 후보를 채택하면 이 셋 중 마지막 위치에서만 약 235 Hz를 보고한다. 18장에서는 **후보를 구한 단계**와 **독자에게 그 숫자를 보여 주기로 결정한 단계**를 따로 검사한다.

녹음 하나를 한 칸 밀면 우연히 맞을 수도 있다. 전체 20명에게서 동일한 두 문장을 고르고, 세 배치에서 모두 완전한 창을 얻을 수 있는 기준 행만 남겼다. 아래 명령에서 6, 16, 26은 첫 행의 시각을 나타내는 밀리초다. 처음 한 번 원자료를 받으면 다음 실행은 같은 파일을 읽는다.

```sh
uv run --locked python tools/ptdb_pitch.py ptdb --fetch --offset-ms 6 > early.csv
uv run --locked python tools/ptdb_pitch.py ptdb --offset-ms 16 > nominal.csv
uv run --locked python tools/ptdb_pitch.py ptdb --offset-ms 26 > late.csv
```

| 첫 행의 명목 시각 | 기준이 무성인데 마이크 후보를 채택 | 기준이 유성인데 후보를 보류 | 양쪽이 유성이고 주파수 차이가 기준의 20% 초과 |
|---:|---:|---:|---:|
| 6 ms | 779 | 1,246 | 165 |
| 16 ms | 655 | 1,122 | 156 |
| 26 ms | 668 | 1,135 | 153 |

분모는 세 줄 모두 29,627행이다. 원본 시각을 움직였지만 평가 대상인 기준 유성 행 수 7,291은 같다. 첫 줄과 둘째 줄을 비교하면 기준 유성 행을 놓친 횟수가 124번 달라진다. 따라서 두 모델의 차이를 해석하기 전에 창마다 어느 시각을 비교했는지부터 확인해야 한다. 마지막 열만 보면 가장 늦은 배치에서 오류 건수가 가장 작다. 이 열에는 양쪽이 모두 유성이라고 한 행만 들어오므로, 이 숫자 하나로 최적 배치를 정할 수 없다.

**자기 녹음으로 해 보기** 모노 WAV의 후보를 다음 명령으로 출력하고 처음 연속으로 값이 채택된 행 세 개를 찾는다. 첫 행의 `center_s`를 기준으로 앞뒤 20 ms의 파형을 다시 그려 보자. 파일의 첫 부분에 완전한 창이 없으면 그 행은 건너뛴다. 빈 `accepted_hz`는 그 중심에서 숫자 제시를 보류했다는 뜻이다. 자신의 파일에는 후두 기준표가 없으므로 위 표의 정답률을 자기 목소리에 옮겨 적을 수 없다.

```sh
uv run --locked python tools/track_recording.py my-sentence.wav > my-track.csv
```
