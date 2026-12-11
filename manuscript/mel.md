# 7장 모델 입력의 한 열에서 원음을 다시 찾을 수 있을까?

6장의 한 프레임에 201개 주파수 눈금이 있다. 이웃한 눈금의 전력을 삼각형 가중치로 더하면 몇 개의 대역으로 요약할 수 있다. 아래에서는 HTK Mel 눈금에서 등간격인 점을 Hz로 되돌려 삼각형의 경계를 잡는다. 대역 면적 정규화는 끄고 자연로그를 취한다. 필터의 종류, 패딩, 로그 밑이 다르면 같은 녹음으로도 값이 달라진다. [librosa Mel 필터의 htk 및 norm 옵션](https://librosa.org/doc/0.11.0/generated/librosa.filters.mel.html)

```{.python .input}
import os
import wave
import librosa
import numpy as np

fs = 16000
x = np.sin(2*np.pi*200*np.arange(fs)/fs)
if os.environ.get('SPEECH_WAV'):
    with wave.open(os.environ['SPEECH_WAV'], 'rb') as src:
        if (src.getnchannels(), src.getsampwidth()) != (1, 2):
            raise ValueError('Expected mono 16-bit PCM WAV')
        fs = src.getframerate()
        x = np.frombuffer(src.readframes(src.getnframes()), dtype='<i2') / 32768
width, hop, bands = 400, 160, 24
if len(x) < width:
    raise ValueError('Record at least 400 samples')
frames = np.lib.stride_tricks.sliding_window_view(x, width)[::hop]
window = np.hanning(width)
power = abs(np.fft.rfft(frames*window, axis=1))**2
edges_mel = np.linspace(0, 2595*np.log10(1+fs/1400), bands+2)
edges = 700*(10**(edges_mel/2595)-1)
freq = np.fft.rfftfreq(width, 1/fs)
filters = []
for left, center, right in zip(edges, edges[1:], edges[2:]):
    filters.append(np.maximum(0, np.minimum((freq-left)/(center-left),
                                            (right-freq)/(right-center))))
features = np.log(np.maximum(np.asarray(filters) @ power.T, 1e-10))
reference = librosa.feature.melspectrogram(y=x, sr=fs, n_fft=width, hop_length=hop,
    window=window, center=False, n_mels=bands, htk=True, norm=None, dtype=np.float64)
np.testing.assert_allclose(features, np.log(np.maximum(reference, 1e-10)), atol=1e-7)
k = len(frames)//2
print(features.shape, (k*hop/fs, (k*hop+width)/fs))
```

출력 행은 Mel 대역이고 열은 시간이다. 마지막 두 수는 가운데 열이 참조하는 원음 구간의 시작과 끝(끝은 미포함)이다. 이 계산에서는 양끝을 패딩하지 않고 완전한 프레임만 사용한다. 실제 표본율을 읽었으므로 400표본이 차지하는 시간은 파일마다 달라질 수 있다.

## 한 칸을 손으로 채우기

삼각형 필터 하나가 이웃 주파수 눈금 세 개에 0.5, 1, 0.5의 가중치를 준다고 하자. 첫 프레임에서 해당 눈금의 전력이 순서대로 4, 9, 16이면 이 대역의 에너지는 $0.5\times4+1\times9+0.5\times16=19$다. 둘째 프레임에서 전력이 16, 9, 4로 뒤집혀도 결과는 19다. 한 대역의 출력이 같다는 사실만으로 양끝 두 주파수의 원래 전력을 복원할 수 없다. 다른 대역에도 걸친 주파수 성분은 그 대역의 결과에 다시 기여할 수 있다.

위 코드에서 필터 행렬 $B$는 24행 201열이다. 한 시각의 전력 벡터 $p_t$는 길이 201이고 $Bp_t$는 길이 24다. 모든 시각을 열 방향으로 쌓으면 행렬 곱 한 번이 각 시간에 같은 필터를 적용한다. 여기서 정의한 로그 Mel은 각 대역 에너지와 작은 양수 중 큰 쪽을 택한 뒤 자연로그를 취한다. 로그를 먼저 취해 더하면 앞의 손계산과 다른 값이 나온다.

```{.python .input}
weights = np.array([.5, 1., .5])
example_power = np.array([4., 9., 16.])
band_energy = weights @ example_power
log_after = np.log(band_energy)
log_before = weights @ np.log(example_power)
assert band_energy == weights @ example_power[::-1] == 19.
assert not np.isclose(log_after, log_before)
print(round(log_after, 3), round(log_before, 3))
```

두 결과는 약 2.944와 4.277이다. 모델이 앞의 계산으로 만든 특징으로 학습됐다면 코드에서 한 줄의 순서만 바꿔도 입력의 의미가 달라진다. 눈금과 필터 수가 같아 출력의 모양만 검사하는 테스트는 이 차이를 잡지 못한다. 앞 셀에서 직접 구현한 행렬을 라이브러리 결과와 값까지 대조한 이유다. [librosa의 Mel 필터 정의와 정규화](https://librosa.org/doc/0.11.0/generated/librosa.filters.mel.html)

## 같은 파일에서 열 수가 달라지는 이유

가장 첫 창을 0번 표본에서 시작하고 끝을 채우지 않는다고 하자. 길이 $L$, 창 길이 $N$, 이동 간격 $H$일 때 마지막 창의 시작 $kH$는 $kH+N\le L$을 만족해야 한다. $L\ge N$이면 0번부터 시작하므로 열 수는 $1+\lfloor(L-N)/H\rfloor$다. 15장에서 쓸 FLEURS 녹음은 74,880표본이다. $N=400$, $H=160$을 대입하면 466열이다.

라이브러리의 중앙 정렬을 켜 좌우를 각각 200표본씩 채우면 같은 입력에서 $1+\lfloor L/H\rfloor=469$열이 된다. 첫 열의 중심도 달라진다. 앞 설정에서는 녹음의 12.5 ms 지점이지만 중앙 정렬의 첫 열은 0초에 중심을 둔다. 설정이 다른 두 특징 행렬의 200번 열을 같은 구간이라고 놓고 비교하면 시작 위치에서부터 어긋난다. [librosa STFT의 center와 pad_mode](https://librosa.org/doc/0.11.0/generated/librosa.stft.html)

```{.python .input}
L, N, H = 74880, 400, 160
assert 1 + (L-N)//H == 466
assert 1 + L//H == 469
last_stop = (466-1)*H + N
assert L-last_stop == 80
print(last_stop, "of", L, "samples")
```

80표본, 즉 마지막 5 ms는 이 설정의 어떤 완전한 창에도 들어가지 않았다. 이 꼬리를 보존할지는 애플리케이션의 결정이다. 25장 전송 버퍼에서는 끝 표본까지 보낼 수 있고, 그 위의 특징 추출기는 또 따로 패딩 정책을 적용할 수 있다. 전달된 표본 수와 모델이 실제 본 표본 수를 한 숫자로 기록하면 이 차이가 가려진다.

**연습** 3장에서 만든 WAV 경로를 `SPEECH_WAV`로 지정해 셀을 실행한다. 출력한 구간을 음성 편집기에서 선택해 듣고 청취 전사에 표시한다. 로그 Mel의 한 열이 단어 하나를 의미한다고 가정했을 때 어디서 문제가 생기는지 설명하자.

## 내 문장의 한 프레임 듣기

“국물이 뜨거워요”를 한 번 녹음하고 모노 16비트 PCM WAV로 저장한다. 먼저 ‘국물’이 들리는 시간을 초 단위로 어림잡는다. 저장소 루트에서 아래 명령을 실행하고 0.2를 자신의 시각으로 바꾼다. 결과 폴더는 새 이름을 쓴다.

```sh
uv run --locked python tools/inspect_recording.py my-sentence.wav my-analysis --time 0.2
```

이 명령은 4장과 7장에 인쇄한 Python 셀을 그대로 실행한다. 출력 폴더의 `log-mel.npy`에는 문장 전체의 특징이, `frame.json`에는 선택한 열의 번호와 시작 및 끝 표본이 들어 있다. `frame.wav`는 그 열에 해당하는 원음 표본을 잘라 낸 파일이다. 25 ms만으로 단어를 판별하기 어렵다면 문장 전체로 돌아가 앞뒤를 들어 보자. 시간 구간을 찾는 데 성공하는 것과 그 안의 음소를 알아듣는 일은 서로 다른 과제다.

![실제 4.68초 한국어 발화. 위쪽 파형에 표시한 2.000–2.025초 구간은 아래 로그 Mel 행렬의 200번 열을 만든다.](figures/fleurs-frame-map.png)

그림은 FLEURS 한국어 검증 발화 1648번에서 `--time 2`로 만든 `frame-map.png`다. 위쪽 띠는 400표본 전부가 차지하는 폭을 보여 준다. 아래 점선은 그 창의 중심인 2.0125초다. 인접한 열은 10 ms마다 생기므로 한 열을 화면에서 그리는 폭과 그 열이 입력에서 참조한 25 ms는 다르다. 색 막대는 각 대역의 자연로그 에너지다. 이 값을 마이크 앞에서 측정한 음압 레벨이나 발음의 정확도로 읽을 수 없다. [Google FLEURS 데이터 카드, CC BY 4.0](https://huggingface.co/datasets/google/fleurs)

**‘다시 찾기’와 ‘복원하기’** 위 실습에서 짧은 WAV를 얻을 수 있는 까닭은 원음 파일과 표본 번호를 가지고 있었기 때문이다. 원음의 부호를 전부 뒤집으면 복소 DFT 계수의 부호도 뒤집히지만 절댓값 제곱은 같다. 필터를 적용하고 로그를 취해도 모든 값이 같다. 이 두 입력 중 어느 것이었는지 로그 Mel만으로 결정할 수 없다는 짧은 반례다. 23장의 보코더가 특징에서 새 파형을 생성하는 일과 원본 파일의 특정 구간을 그대로 잘라 내는 일을 이 기준으로 구분해 보자.

## 한 프레임을 실제 받침 주석과 대조하기

3장에서 남긴 `gukmul-word.wav`는 원본의 표본율 22,050 Hz를 유지한다. 지금까지 쓴 400표본 창과 160표본 이동을 그대로 적용해 보자. 먼저 25 ms와 10 ms가 그대로일지 예측한다. 분석기는 표본 수를 그대로 사용하므로 각 창은 약 18.14 ms, 이동은 약 7.26 ms다. 16 kHz로 바뀌었다고 가정하고 초로 환산하면 사람 주석과 어긋난다.

```sh
uv run --locked python tools/inspect_recording.py gukmul-word.wav analysis-word --time 0.135
```

9,517표본에서 57개 열이 생긴다. 선택된 열의 인덱스는 18이고, 어절 녹음의 2,880번부터 3,280번 직전까지 본다. 3장에서 어절 시작은 원본의 8,491,333번이었다. 두 시작 번호를 더해 이 프레임을 **원래 대화** 속으로 돌려보자.

```{.python .input}
source_start = 8491333
sample_range = (source_start + 18*160, source_start + 18*160 + 400)
absolute = np.array(sample_range) / 22050
assert sample_range == (8494213, 8494613)
assert 385.21053 < absolute[0] < absolute[1] < 385.27622
print("seconds in conversation", absolute.round(5))
```

원본 385.22508–385.24322초다. 구간 전체가 연구진이 받침 ㅇ(`ng`)으로 표시한 385.21053–385.27622초 안에 든다. 저장한 `frame.wav`와 원본 FLAC의 위 400표본을 각각 정수로 읽어 대조했을 때 모두 같았다. 이 확인에는 원음 표본 외에 연구진의 독립적인 음소 표지가 필요하다. Mel 행렬에서 ㅇ을 읽어 내거나 로그 Mel 값만으로 원래 위상을 복원한 결과는 아니다.

**다음 열 예측하기** 선택 시각을 바로 뒤 음소 ㅁ의 시작 근처로 옮겨 보자. 한 열의 시작이 새 음소보다 이르고 끝이 새 음소보다 늦다면 그 프레임에는 두 음소의 표본이 섞인다. 음소별 분류기에 학습 표지를 줄 때 이 열을 앞 음소, 뒤 음소, 또는 경계 보류 중 어디에 넣을지 먼저 정하고 결과를 비교한다.

## Mel 대역 스물네 개를 열세 개의 MFCC로 적으면

하나의 프레임에 있는 24개 값은 낮은 대역부터 높은 대역까지 정렬되어 있다. 이 순서를 따라가며 곡선을 그려 보자. 낮은 대역부터 높은 대역까지 모두 밝은 프레임이 있다. 다른 프레임은 낮은 쪽이 밝고 높은 쪽이 어둡다. 세 번째는 이웃 대역끼리 번갈아 밝고 어둡다. 세 프레임의 차이를 ‘전체 높이’, ‘완만한 변화’, ‘빠른 굴곡’에 해당하는 좌표로 적을 수 있을까?

이산 코사인 변환(DCT)은 정해진 코사인 모양과 관측한 곡선의 내적을 차례로 계산한다. 길이 $M$인 대역 벡터에서 0번 모양은 상수다. 1번은 한쪽 끝에서 반대쪽 끝까지 천천히 바뀌고, 번호가 커질수록 대역 사이에서 더 자주 부호가 바뀐다. 여기서 ‘빠르다’는 **한 프레임 안의 대역 번호**를 따라 변하는 속도다. 말하는 동안 초당 몇 번 떨렸는지를 재는 5장의 Hz와 구분하자. [SciPy DCT의 Type II 정의와 정규화](https://docs.scipy.org/doc/scipy/reference/generated/scipy.fft.dct.html)

대역이 둘뿐인 경우는 손으로 계산할 수 있다. 두 로그 대역 값을 $(a,b)$라고 두자. 정규 직교 기저에서 두 계수는 $(a+b)/\sqrt{2}$와 $(a-b)/\sqrt{2}$다. 두 값이 함께 1만큼 높아지면 첫 계수만 $\sqrt{2}$만큼 커지고, 두 값이 서로 바뀌면 둘째 계수의 부호만 바뀐다. 첫 계수만 보관했다면 $(1,3)$과 $(3,1)$의 구별이 사라진다. 이제 같은 계산을 실제 24대역에 적용한다.

```{.python .input}
band_index = np.arange(bands)
order = np.arange(bands)[:, None]
dct_matrix = np.sqrt(2 / bands) * np.cos(
    np.pi * (band_index + 0.5) * order / bands
)
dct_matrix[0] /= np.sqrt(2)
np.testing.assert_allclose(dct_matrix @ dct_matrix.T, np.eye(bands),
                           atol=1e-13)

# 앞의 자연로그 전력을 dB 전력으로 바꾼다. 기준 전력은 1이다.
log_power_db = features * (10 / np.log(10))
coefficients = dct_matrix @ log_power_db
mfcc13 = librosa.feature.mfcc(S=log_power_db, n_mfcc=13,
                              dct_type=2, norm="ortho")
np.testing.assert_allclose(coefficients[:13], mfcc13, atol=1e-10)
np.testing.assert_allclose(dct_matrix.T @ coefficients, log_power_db,
                           atol=1e-10)
```

여기서는 앞에서 계산한 로그 Mel 행렬을 직접 넘겼다. 라이브러리에 파형부터 넘기면 기본 창 길이, Mel 필터, 기준과 바닥값에 따라 앞 단계부터 다른 실험이 될 수 있다. 24개 좌표를 24개 모두 사용하면 원래의 **로그 대역 값**을 되찾을 수 있다. 이것으로 6장의 복소 스펙트럼이나 원음까지 돌아오지는 않는다. 이미 대역을 합치는 단계와 전력을 구하는 단계에서 서로 다른 입력이 같은 출력으로 모였기 때문이다. [librosa MFCC의 입력 S와 DCT 옵션](https://librosa.org/doc/0.11.0/generated/librosa.feature.mfcc.html)

### 지운 좌표의 효과를 따로 보기

열세 개만 보관하면 나머지 열한 개의 좌표를 0으로 두는 셈이다. 두 로그 대역 곡선을 일부러 달리 만들어 보자. 첫 곡선은 앞에서 선택한 녹음의 가운데 프레임이다. 다른 곡선을 만들 때는 첫 곡선에 17번 코사인 모양을 더한다. 정규 직교한다는 말은 서로 다른 두 모양의 내적이 0이라는 뜻이다. 따라서 17번 모양을 아무리 뚜렷하게 그려도 0번부터 12번 좌표에는 차이가 거의 보이지 않을 것이다.

```{.python .input}
first_curve = log_power_db[:, k]
second_curve = first_curve + 12 * dct_matrix[17]
first_coords = dct_matrix @ first_curve
second_coords = dct_matrix @ second_curve
np.testing.assert_allclose(first_coords[:13], second_coords[:13], atol=1e-10)
np.testing.assert_allclose(second_coords[17] - first_coords[17], 12)
approximation = dct_matrix[:13].T @ first_coords[:13]
lost_energy = np.sum((first_curve - approximation) ** 2)
np.testing.assert_allclose(lost_energy, np.sum(first_coords[13:] ** 2),
                           atol=1e-10)
print("bands", bands, "retained", len(first_coords[:13]),
      "discarded norm", round(np.sqrt(lost_energy), 3))
```

출력의 마지막 수는 해당 프레임을 13개 계수로 근사했을 때 잃은 로그 대역 벡터의 유클리드 길이다. 다른 프레임을 택하면 이 수는 달라진다. 그 숫자가 작다는 것만으로 사람이 두 소리를 같게 듣는다거나 인식기의 전사가 유지된다고 결론 내릴 수는 없다. 이 실험에서 직접 검산한 것은 어떤 대역 차이를 열세 좌표가 표현할 수 있는지다.

**내 녹음에 적용하기** 유성 모음과 마찰음으로 들리는 구간에서 각각 한 프레임을 고른다. 원래의 24대역 곡선과 4개, 13개, 24개 좌표로 돌아온 곡선을 같은 축에 그린다. 가장 먼저 사라지는 굴곡의 대역 번호와 원음의 표본 범위를 같이 남긴다. 모든 대역에 6 dB를 더한 뒤 다시 계산해서 어느 계수에 차이가 모이는지도 확인한다. 이 규약에서는 0번 계수에 $6\sqrt{24}$가 더해져야 한다.

## 같은 문장을 네 가지 환경에서 관찰하기

교실에서 녹음한 문장은 잘 인식됐는데 복도에서는 전사가 달라졌다. 마이크의 위치, 말한 속도, 주위 사람들의 목소리가 한꺼번에 바뀌었다면 한 쌍의 녹음만으로 어느 요인이 작용했는지 설명하기 어렵다. 이번에는 발화를 한 번만 녹음하고 그 파일에서 네 조건을 만든다. 실험 노트에 **무엇을 고정했고 무엇만 바꿨는지** 적어 두면 15장에서 전사가 달라졌을 때도 같은 질문을 이어 갈 수 있다.

| 파일 | 방 응답을 한 번 더 적용 | 배경 말소리를 더함 | 대조할 파일 |
|---|---|---|---|
| `dry.wav` | 아니오 | 아니오 | 나머지 세 조건의 출발점 |
| `room.wav` | 예 | 아니오 | dry와 비교해 방 응답의 효과 관찰 |
| `noise.wav` | 아니오 | 예 | dry와 비교해 배경의 효과 관찰 |
| `both.wav` | 예 | 예 | room과 비교해 배경의 효과를 다시 관찰 |

여기서 dry는 원래 녹음에 있던 방이나 배경을 제거했다는 뜻이 아니다. 다른 조건을 만들기 **전의 기준 신호**라는 이름이다. 실제 방의 영향을 흉내 낼 때에는 5장에서 본 합성곱을 사용한다. VOiCES 연구진이 방에서 녹음한 짧은 충격음과 배경 말소리를 PyTorch 튜토리얼에 실린 8 kHz 파일에서 읽는다. 독자가 녹음한 문장은 로컬에서 처리하고, 스크립트는 정해진 공개 자료 두 개만 내려받아 해시를 확인한다. [VOiCES의 자료 설명](https://iqtlabs.github.io/voices/Lab41-SRI-VOiCES_README/) / [PyTorch의 음성 증강 실습과 파일 이름](https://docs.pytorch.org/audio/stable/tutorials/audio_data_augmentation_tutorial.html)

### 무엇을 같은 크기로 맞출 것인가?

원래 녹음이 16 kHz여도 네 조건 모두 같은 8 kHz로 재표집한다. 8 kHz에 없는 높은 대역을 원래 조건에만 남겨 두면 배경 외에 대역폭까지 동시에 바뀐다. 충격음 파일의 1.010초 이상 1.300초 미만 구간에서 2,320개 표본을 꺼내 방 응답으로 사용한다. 합성곱 뒤에는 원본 길이까지만 남긴다. 따라서 발화 끝에서 생긴 꼬리 일부가 제외될 수 있다. 스크립트는 잘라 낸 꼬리가 전체 합성곱 출력의 제곱합에서 차지한 비율도 기록한다.

다음에는 방을 적용한 말소리의 RMS를 기준 말소리 수준으로 맞춘다. 규약을 이렇게 정하면 두 말소리에 같은 배경 배열을 더했을 때 문장 전체의 신호 대 잡음비가 같다. 원하는 SNR이 $s$ dB이고 말소리와 배경의 실효값이 각각 $R_x$, $R_b$라면 배경에 곱할 값은 $R_x/(R_b10^{s/20})$이다. $s=10$이면 배경의 진폭을 말소리 실효값의 약 0.316배로 맞춘다. 최종 네 배열 가운데 피크가 너무 큰 것이 있으면 모두 같은 비율로 줄여 PCM16에서 포화를 피한다. 조건마다 따로 피크를 맞추면 이 네 파일에서 의도한 크기 관계까지 바뀐다.

```sh
uv run --locked python tools/room_conditions.py example-ko.wav rooms --snr-db 10
```

서론에서 만든 `example-ko.wav` 또는 독자의 문장 경로를 첫 인수에 넣고 새 폴더 이름을 두 번째에 준다. 기본 음성 실습 환경으로 실행할 수 있다. 네 WAV는 같은 시점에서 시작해 같은 수의 표본으로 끝난다. `conditions.json`에는 입력 해시, 표본 수, 꼬리의 에너지 비율이 있다. `snr_db`는 요청한 값이고 `pcm16_snr_db`는 저장한 정수에서 각 배경을 다시 빼서 구한 값이다. 너무 작은 소리가 양자화로 사라져 유한한 비를 구할 수 없으면 해당 측정값은 `null`이다. `conditions.png`에는 해당 파일로 만든 그림이 있다. 배경 원본의 길이는 5초다. 그보다 긴 문장에서는 같은 배경을 처음부터 반복하므로 반복 경계에서 생긴 변화와 실제 환경의 변화를 구분해야 한다.

![실측 방 응답과 같은 한국어 문장 네 조건의 프레임 RMS](figures/fleurs-room-conditions.png)

윗그림의 0 ms는 **잘라 낸 응답의 시작점**이다. 마이크까지 소리가 이동한 실제 시간을 0에서부터 잰 축은 아니다. 아랫그림은 FLEURS 한국어 1648번 녹음의 25 ms 구간을 10 ms 간격으로 옮기며 계산한 RMS다. 선마다 같은 세로축과 같은 원음 시각을 썼다. 4.68초 녹음은 네 조건에서 모두 37,440표본이었고, 파일 길이를 맞추느라 생략한 꼬리는 전체 합성곱 에너지의 약 0.36%였다. 0.36%라는 비율만으로 끝 음절이 명료한지 알 수는 없다. 끝부분을 다시 듣고 어느 표본부터 잘렸는지를 따로 적어야 한다.

### 전체에서 10 dB인데 왜 한 구간에서는 배경이 더 클까?

네 파일을 따로 보관한 덕분에 검산할 방법이 생긴다. noise에서 dry를 빼면 실제로 더한 배경을 얻는다. 독립적으로 PCM16에 반올림했으므로 이 차에는 양자화 오차가 조금 섞인다. 다음 코드는 같은 좌표를 써서 **전체 문장**과 **선택 프레임**의 비를 구한다. 저장소 루트에서 조건 파일을 만든 다음 실행한다.

```python
from pathlib import Path
import numpy as np
import soundfile as sf

folder = Path("rooms")
dry, rate = sf.read(folder / "dry.wav")
mixed, mixed_rate = sf.read(folder / "noise.wav")
assert rate == mixed_rate and dry.shape == mixed.shape
background = mixed - dry

def ratio_db(speech, noise):
    return 10 * np.log10(np.sum(speech**2) / np.sum(noise**2))

print("whole recording", ratio_db(dry, background))
for seconds in (1., 2.):
    start = round(seconds * rate)
    stop = start + round(.025 * rate)
    if stop <= len(dry):
        print(seconds, ratio_db(dry[start:stop], background[start:stop]))
```

공개 예제 전체에서는 9.9999 dB였다. 그러나 1.000–1.025초는 21.78 dB, 2.000–2.025초는 −1.02 dB였다. 같은 볼륨으로 섞었는데 음수까지 나온 이유는 말소리와 배경의 크기가 시간에 따라 다르게 변하기 때문이다. 한 파일에 적힌 ‘10 dB’를 모든 음소가 같은 조건에서 전달됐다는 설명으로 바꾸면 특히 작은 구간의 어려움을 놓친다. 자기 파일에서 두 성분 중 하나가 완전히 0인 구간은 유한한 비를 정할 수 없으므로 별도로 표시한다.

**15장에 넘길 기록** 가장 차이가 클 것으로 예상하는 단어 하나를 전사 결과를 보기 전에 적는다. 네 조건의 파일 이름, 기준 녹음의 표본율, 예상한 단어의 대략적인 시각도 남긴다. 전체 SNR이 같아도 해당 단어의 어떤 25 ms를 골랐는지에 따라 관찰값이 달라지는지 확인한다.

## 파형을 0으로 채웠는데 특징의 끝값이 왜 0이 아닐까?

이 장의 첫 실습은 24개의 HTK Mel 대역을 쓰고 원음 안에 온전히 들어온 창만 센다. 그런데 Whisper tiny에 4.68초의 WAV를 넣으면 80행 3,000열이 나온다. 10 ms 간격으로 4.68초를 읽었는데 열이 3,000개라는 사실부터 설명해 보자. 15장과 27장의 고정된 전처리기는 16 kHz의 입력을 30초, 곧 480,000표본으로 채운다. 400표본 Hann 창의 중심을 160표본씩 옮기고 마지막 경계 열을 버린다. 따라서 모델에 건네는 행렬에는 실제 발화 끝보다 뒤에 놓인 열도 있다. 이 설정에서 원음 표본에 대응하는 마스크는 앞의 468열에 1을 준다. 이는 창 안에서 1표본이라도 소리가 났는지를 검사한 값과는 다르다. [Transformers 4.53.3의 Whisper 특징 추출기](https://huggingface.co/docs/transformers/v4.53.3/en/model_doc/whisper#transformers.WhisperFeatureExtractor)

전력 행렬에 80개의 Slaney Mel 필터를 곱한 값을 $E$라고 하자. 구현은 $L=\log_{10}(\max(E,10^{-10}))$을 구하고, 그 녹음의 모든 대역과 모든 시각에서 가장 큰 $L$을 $m$으로 둔다. 출력은 $(\max(L,m-8)+4)/4$다. 예를 들어 한 녹음의 최대 전력이 1이면 $m=0$이고 원래 전력이 완전히 0인 칸의 최종 값은 −1이다. 다른 녹음의 최대 전력이 0.1이면 $m=-1$이고 똑같이 조용한 칸에서 −1.25가 나온다. 구간 하나의 특징에 다른 시각의 최댓값도 관여한다. [해당 버전 전처리의 로그와 범위 제한 구현](https://github.com/huggingface/transformers/blob/v4.53.3/src/transformers/models/whisper/feature_extraction_whisper.py)

```{.python .input}
def scale_whisper_power(energy):
    logs = np.log10(np.maximum(energy, 1e-10))
    return (np.maximum(logs, logs.max()-8) + 4) / 4

np.testing.assert_allclose(scale_whisper_power(np.array([1., 0.])), [1., -1.])
np.testing.assert_allclose(scale_whisper_power(np.array([.1, 0.])), [.75, -1.25])
```

### 공식 추출기와 직접 만든 행렬 대조하기

4장의 `speech-float.wav`와 `speech-pcm16.wav`를 같은 폴더에 둔다. 아래 코드를 `check_features.py`로 저장한 뒤 `uv run --locked --group asr python check_features.py`로 실행한다. 필터는 Slaney 눈금과 면적 정규화를 사용하고 Hann 창은 주기형으로 만든다. 직접 계산한 24만 칸과 공식 추출기 출력을 모두 대조한다. 어느 한 그림이 눈으로 비슷해 보인다는 판단보다 강한 검산이다. 이 구현은 실습용 모노 파일 하나, 16 kHz, 최대 30초에 맞췄다.

```python
import librosa
import numpy as np
import soundfile as sf
from transformers import WhisperFeatureExtractor

extractor = WhisperFeatureExtractor()
weights = librosa.filters.mel(sr=16000, n_fft=400, n_mels=80,
                              htk=False, norm="slaney")
window = np.hanning(401)[:-1]

def whisper_features(wave):
    padded = np.pad(wave, (0, 480000 - len(wave)))
    centered = np.pad(padded, (200, 200), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(centered, 400)[::160][:-1]
    power = abs(np.fft.rfft(frames * window, axis=1))**2
    log_mel = np.log10(np.maximum(weights @ power.T, 1e-10))
    return (np.maximum(log_mel, log_mel.max()-8) + 4) / 4

def compare_inputs(path):
    wave, rate = sf.read(path, dtype="float32")
    assert rate == 16000 and wave.ndim == 1 and 0 < len(wave) <= 480000
    api = extractor(wave, sampling_rate=rate, return_attention_mask=True)
    model_input = api.input_features[0]
    manual = whisper_features(wave)
    np.testing.assert_allclose(manual, model_input, atol=2e-5, rtol=1e-5)
    return model_input, api.attention_mask[0]

a, mask_a = compare_inputs("speech-float.wav")
b, mask_b = compare_inputs("speech-pcm16.wav")
assert a.shape == b.shape == (80, 3000)
np.testing.assert_array_equal(mask_a, mask_b)
d = abs(a-b)
print(int(mask_a.sum()), np.unravel_index(d.argmax(), d.shape))
print(float(d.max()), float(d[:, -1].max()), float(d[:, :468].mean()))
```

CPU에서 측정한 두 모델 입력의 최대 절대 차이는 약 0.01217이었다. 이 차이가 난 위치는 0부터 세어 Mel 대역 62, 시간 열 69다. 69번 열의 중심은 약 0.69초이므로 4장의 원음에서 어느 부근을 펼쳐 볼지 알 수 있다. 앞의 468열 전체에서 절대 차이의 평균은 약 0.000786이다. 이 값들은 모델 특징의 단위다. 원음에서 측정한 반 눈금 $1/65536$과 단위가 달라 두 숫자의 단순한 비를 신호 이득으로 부를 수 없다.

맨 마지막 열은 두 파일 모두에서 0으로 채운 PCM만 본다. 그런데 특징값은 원본에서 약 −1.011239, PCM16에서 약 −1.011243으로 조금 달랐다. 각 파일의 로그 범위를 정한 최댓값이 반올림의 영향을 다르게 받았기 때문이다. 마지막 열의 서로 다른 값을 보고 문장 끝에 추가 발음이 검출됐다고 기록하면 안 된다. 9장에서는 두 특징 배열을 같은 인식기에 넣은 뒤 어느 출력 단계에서 다른 토큰이 처음 선택됐는지 비교한다.

**연습** 직접 만든 변환에서 $m$을 각 시간 열마다 계산하도록 바꿔 보자. 완전히 조용한 열에서 어떤 값이 될지 먼저 손으로 계산한다. 코드에서 `np.testing.assert_allclose`가 실패한다면 입력 WAV와 텐서의 모양이 같은데도 왜 기존 Whisper에 그대로 넣을 수 없는지 설명해 보자.

## 파형을 절반으로 줄이면 모델 입력도 절반이 될까?

1장의 실험에서 표본을 절반으로 줄이면 RMS도 절반이 되었다. 그런데 15장의 한국어 wav2vec2 모델은 각 녹음에서 평균을 빼고 크기를 조절한 파형을 받는다. 녹음 길이를 $N$, 표본 평균을 $\mu$, 분산을 $v=N^{-1}\sum_n(x_n-\mu)^2$라고 쓰면 이 체크포인트의 변환은 다음과 같다. 아래 $10^{-7}$은 이번에 사용한 Transformers 구현의 값이다. [Wav2Vec2 특징 추출기의 4.53.3 구현](https://github.com/huggingface/transformers/blob/v4.53.3/src/transformers/models/wav2vec2/feature_extraction_wav2vec2.py)

$$
z_n = \frac{x_n-\mu}{\sqrt{v+10^{-7}}}.
$$

모든 표본에 양수 $a$를 곱하면 평균은 $a\mu$, 분산은 $a^2 v$가 된다. 상수항이 없다면 분모에서 $a$가 나와 분자의 $a$와 약분된다. 그러나 상수항이 있는 실제 식에서 정규화한 출력의 표준편차는 $\sqrt{a^2 v/(a^2 v+10^{-7})}$이다. 아주 작은 소리까지 항상 표준편차 1이 된다고 예측하면 틀린다. 한편 완전히 일정한 입력에서는 분자가 모든 표본에서 0이어서 출력도 0이다.

‘집에 사골 국물 끓이는’을 16 kHz로 변환한 27,068표본에서 분산은 약 0.00043056이었다. $a^2 v=10^{-7}$을 만족하는 이득은 약 0.01524다. 이 이득에서 출력 표준편차를 먼저 손으로 구하자. 근호 안의 분자와 상수항이 같으므로 $1/\sqrt{2}$다. 이보다 작은 이득부터는 원음의 미세한 레벨 변화도 정규화 결과에 크게 반영된다.

| 16 kHz 파형에 한 조작 | 입력 RMS | 정규화 뒤 표준편차 | 원래 경로와 달라진 최상위 프레임 수 / 84 |
|---|---:|---:|---:|
| 원래 입력 | 0.020750 | 0.999884 | 0 |
| 0.5배 | 0.010375 | 0.999536 | 0 |
| 0.01배 | 0.000207 | 0.548610 | 0 |
| 16배, 부동소수점 그대로 | 0.331999 | 약 1.000000 | 0 |
| 16배, −1과 1에서 자름 | 0.317441 | 약 1.000000 | 2 |

16배이되 자르지 않은 행은 모델 입력 전의 연산을 통제하기 위한 메모리 속 부동소수점 배열이다. 정수 PCM 녹음기의 최대 눈금을 넘는 값을 저장했다고 가정하지 않는다. 마지막 행에서는 같은 16배 이득을 준 뒤 눈금을 넘은 483표본을 끝값으로 잘랐다. 이때의 전사는 “집에 사고공물 끓리는”으로 바뀌었다. 4장에서는 클리핑으로 봉우리의 형태가 달라진다고 예측했다. 이 실제 문장에서는 두 행의 정규화 뒤 표준편차가 거의 같은데도 최상위 프레임 두 곳과 최종 전사가 달라졌다.

```sh
uv run --locked --group asr python tools/ctc_gain.py gukmul-context.wav
```

실습 도구는 각 입력을 체크포인트의 특징 추출기에 통과시키고 위 식을 직접 계산해 모든 표본을 대조한다. 다시 모델을 실행해 프레임마다 가장 높은 ID가 원래와 달라졌는지 센다. 0.01배 조건은 정규화된 입력이 크게 달라졌는데도 이번 파일의 최상위 ID 84개는 그대로였다. 최상위 ID가 같아도 나머지 후보의 점수까지 같다고 할 수 있을까? 13장의 A와 B처럼 순위 아래의 후보도 비교하려면 ID만 저장한 로그에 무엇을 더 남겨야 하는지 적어 보자.

**반례 만들기** 앞 실험은 신호와 이미 섞여 있던 배경을 함께 줄였다. 마이크에서 멀어진 화자의 목소리만 작아지고 주변 소음은 그대로인 상황을 재현하는가? 7장의 방 및 배경 실습에서 깨끗한 음성과 배경을 따로 준비하고 음성 쪽에만 이득을 적용한다면 신호 대 잡음비부터 달라진다. 두 실험을 비교할 때 어느 단계의 배열에 이득을 주었는지 남겨야 같은 조건으로 되돌아갈 수 있다.

## 80개 대역이라는 정보만으로 입력을 재현할 수 있을까?

14장에서 사용할 작은 영어 Zipformer의 입력 모양은 ‘시간 프레임 수 × 80’이다. 15장의 Whisper도 예제 설정에서 Mel 대역 80개를 받는다. 그렇다면 지금까지 만든 스펙트로그램에서 삼각형 개수만 80으로 늘려 어느 모델에든 넣을 수 있을까? 숫자 ‘two’ 한 건을 골라 모델이 요구하는 입력의 첫 표본부터 따라가자. 아래 두 파일은 같은 화자가 같은 숫자를 따로 녹음한 것이다. [Free Spoken Digit Dataset의 고정된 녹음](https://github.com/Jakobovski/free-spoken-digit-dataset/tree/26eb9aaf76e81b692f806f9140c2d2777410d7a1/recordings)

```python
from urllib.request import urlretrieve

base = "https://raw.githubusercontent.com/Jakobovski/free-spoken-digit-dataset/"
rev = "26eb9aaf76e81b692f806f9140c2d2777410d7a1"
for name in ("2_jackson_0.wav", "2_jackson_1.wav"):
    urlretrieve(base + rev + "/recordings/" + name, name)
```

첫 파일의 8 kHz 표본 3,990개를 저역통과 필터를 사용하는 다상 재표본화로 16 kHz의 7,980개로 바꾼다. 25 ms 창과 10 ms 이동은 각각 400표본과 160표본이다. 이 모델의 특징 추출기는 창이 양끝에 걸쳐도 프레임을 만든다. 0번 창의 중심을 80번에 놓으므로 첫 창이 요청하는 구간은 $[80-200,80+200)$이다. 음수 번호를 만났을 때 왼쪽 끝 표본을 거울에 댄 것처럼 반사하면 −1번은 0번, −2번은 1번이 된다. 첫 120표본은 거울에 비친 값이다. 한편 20번 창의 구간은 $[3080,3480)$이고 실제 입력 안에 모두 들어 있다. 양끝의 규칙과 내부의 규칙을 각각 한 번씩 시험하는 이유다. [Kaldi 호환 구현의 프레임 위치 및 창 처리](https://github.com/csukuangfj/kaldi-native-fbank/blob/b09e686fe2084732ddd30d1ef80acfc0f13eaf01/kaldi-native-fbank/csrc/feature-window.cc)

### 창을 곱하기 전에 바뀌는 숫자

400표본을 꺼낸 뒤 그 창의 평균을 뺀다. 다음에 각 표본에서 직전 표본의 0.97배를 뺀다. 이 전처리를 **프리엠퍼시스**라고 한다. 이웃 값이 거의 같으면 결과가 작고 부호가 빨리 바뀌면 차이가 커진다. 예를 들어 평균을 이미 뺀 세 값이 1, 1, −1이면 두 번째 출력은 0.03, 세 번째는 −1.97이다. 창 첫 자리에서는 그 자리 자신을 직전 값으로 쓴다. 전체 문장을 먼저 차분한 뒤 창을 자른 코드와는 창의 첫 값부터 계산 규칙이 다르다.

그 뒤 Hann 창을 원소별로 0.85제곱한 Povey 창을 곱한다. 512점 FFT의 전력을 구해 20 Hz에서 7,600 Hz 사이의 80개 삼각 필터로 합산한다. 이 구현은 Mel 눈금 위에서 삼각형 양쪽 기울기를 계산한다. 주파수를 Hz에 그대로 놓고 양쪽 기울기를 정한 앞 실습과 구별하자. 마지막은 자연로그다. 합산 전력이 부동소수점 32비트의 기계 엡실론보다 작으면 그 엡실론을 넣은 뒤 로그를 취한다. 0을 넣은 구간에서도 로그가 유한한 이유를 이제 소스의 한 줄에서 확인할 수 있다. [삼각 필터 계산](https://github.com/csukuangfj/kaldi-native-fbank/blob/b09e686fe2084732ddd30d1ef80acfc0f13eaf01/kaldi-native-fbank/csrc/mel-computations.cc) / [전력의 하한과 로그](https://github.com/csukuangfj/kaldi-native-fbank/blob/b09e686fe2084732ddd30d1ef80acfc0f13eaf01/kaldi-native-fbank/csrc/feature-fbank.cc)

```sh
uv run --locked --group transducer python tools/zipformer_features.py 2_jackson_0.wav --frame 20
```

도구는 공식 구현과 NumPy로 직접 계산한 구현에 같은 16 kHz 배열을 준다. 전체 50 × 80칸에서 최대 절대차는 약 0.000311, 평균 절대차는 0.00000820이었다. 공식 출력 중 하한에 놓인 칸은 310개다. 다음으로 나머지 계산을 고정하고 직접 구현에서만 차분 계수를 0으로 바꾼다. 그러면 특징 행렬의 모양은 그대로인데 20번 창의 값이 아래처럼 달라진다.

| Mel 대역 번호 | 공식 입력 | 프리엠퍼시스를 생략한 입력 |
|---|---:|---:|
| 0 | −9.9754 | −3.9253 |
| 10 | −2.0160 | 2.0796 |
| 40 | 0.8981 | 1.6859 |
| 79 | −11.4702 | −12.8145 |

![숫자 two의 20번 창에서 80개 Mel 대역의 로그 에너지. 점은 독립적으로 계산한 NumPy 결과이고 파선은 프리엠퍼시스를 생략한 결과다.](figures/zipformer-fbank.png)

첫 대역의 차이는 약 6.05인데 마지막 대역에서는 차이의 부호마저 바뀐다. 상수 하나를 더하거나 빼서 두 입력을 일치시킬 수 없다. 모델 입력을 재현할 때는 모양과 평균뿐 아니라 **같은 시각의 같은 대역끼리** 뺀 최대 오차도 함께 확인하자.

**풀이가 있는 문제** 양끝에서 반사를 하지 않고 완전한 창만 허용하면 7,980표본에서 몇 열이 남을까? $1+\lfloor(7980-400)/160\rfloor=48$이다. 열 두 개만 빠진다고 해서 기존 50열에서 첫 열과 끝 열을 잘라 내면 될까? 새 첫 창을 0번에서 시작하면 그 중심은 200번이다. 원래 창의 중심은 80, 240, 400번 순이어서 200번과 일치하는 열이 없다. 14장의 인코더 실험에는 반사 규칙까지 확인한 원래 50열을 전달한다.
