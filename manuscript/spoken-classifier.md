# 10장 처음 듣는 화자의 숫자를 구별할 수 있을까?

어떤 사람이 ‘둘’을 말한 녹음으로 학습한 모델이 같은 사람의 다음 녹음을 맞혔다. 이제 이 모델을 다른 사람에게 건네도 될까? 같은 사람의 두 녹음은 음색과 녹음 환경을 공유할 수 있다. 새 화자에 대한 질문에 답하려면 평가용 화자를 먼저 정하고 그 사람의 소리를 학습에서 빼야 한다.

여기서는 영어 숫자 0, 1, 2를 사용한다. FSDD는 화자의 이름, 숫자와 녹음 번호를 파일 이름에 담고 있어 분할을 눈으로 점검할 수 있다. 독자의 한국어 발음 성능은 별도로 평가해야 한다. [FSDD 원본과 파일명 규약](https://github.com/Jakobovski/free-spoken-digit-dataset/tree/26eb9aaf76e81b692f806f9140c2d2777410d7a1)

## 누가 무엇을 말했는가?

아래 코드는 고정된 데이터 버전을 내려받아 세 숫자의 녹음을 고른다. 학습 도중에 평가 녹음을 들여다보지 않도록 jackson을 평가 화자로 미리 정한다. 실습의 첫 출력에서 화자별 파일 수가 서로 맞는지 확인하자. 같은 버전의 ZIP을 이미 받았다면 환경 변수 `SPEECH_FSDD_ZIP`에 경로를 지정해 재사용할 수 있다. 두 경로 모두 같은 해시 검사를 거친다.

```{.python .input}
from collections import Counter
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path, PurePosixPath
import requests
from zipfile import ZipFile
import wave

import numpy as np
import librosa
import torch
from torch import nn

revision = "26eb9aaf76e81b692f806f9140c2d2777410d7a1"
url = f"https://codeload.github.com/Jakobovski/free-spoken-digit-dataset/zip/{revision}"
if os.environ.get("SPEECH_FSDD_ZIP"):
    payload = Path(os.environ["SPEECH_FSDD_ZIP"]).read_bytes()
else:
    response = requests.get(url, timeout=90)
    response.raise_for_status()
    payload = response.content
assert sha256(payload).hexdigest() == "beaca4fb849cad13103b2cffba913b3d7fdb5f15222da4ddd07187b3c38a757a"
bank = librosa.filters.mel(sr=8000, n_fft=200, n_mels=24, htk=True, norm=None)
window = np.hanning(200)
features, labels, speakers = [], [], []
recorded_frames = []
with ZipFile(BytesIO(payload)) as archive:
    for name in sorted(archive.namelist()):
        path = PurePosixPath(name)
        if path.parent.name != "recordings" or path.suffix != ".wav":
            continue
        digit, speaker, take = path.stem.split("_")
        if int(digit) > 2:
            continue
        with wave.open(BytesIO(archive.read(name))) as src:
            assert (src.getframerate(), src.getsampwidth(), src.getnchannels()) == (8000, 2, 1)
            samples = np.frombuffer(src.readframes(src.getnframes()), dtype="<i2") / 32768
        clip = np.zeros(8000)
        count = min(len(clip), len(samples))
        clip[:count] = samples[:count]
        frames = np.lib.stride_tricks.sliding_window_view(clip, 200)[::80]
        power = abs(np.fft.rfft(frames * window, axis=1))**2
        features.append(np.log(np.maximum(bank @ power.T, 1e-8)))
        recorded_frames.append(max(0, 1 + (count - len(window)) // 80))
        labels.append(int(digit))
        speakers.append(speaker)
print(sorted(Counter(speakers).items()))
```

200개 표본은 8 kHz에서 25 ms다. 7장의 16 kHz 예제에서 쓰던 프레임 길이를 절반으로 줄여 같은 시간을 관찰했다. 한 입력은 24개 대역과 98개 시간 프레임으로 구성된다. 1초보다 짧은 파일은 뒤를 0으로 채우고 긴 파일은 자른다. 마지막 음소가 잘리거나 여백 길이가 단서가 될 수 있는 전처리 선택이다.

## 짧은 패턴을 찾아 모으기

합성곱 커널은 여러 시간과 대역 위치에서 같은 가중치를 사용한다. 첫 층이 국소 패턴의 존재를 점수로 내면, 이어지는 평균 풀링이 그 점수가 주변에서 얼마나 유지되는지를 요약한다. 마지막 선형층은 이를 세 숫자의 점수로 변환한다. 정규화에 들어가는 평균과 표준편차는 학습 화자에서만 계산한다. [PyTorch Conv2d 입력과 출력](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html)

```{.python .input}
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
x = torch.tensor(np.stack(features), dtype=torch.float32).unsqueeze(1)
y = torch.tensor(labels)

def evaluate_speaker(name):
    torch.manual_seed(7)
    held_out = torch.tensor([speaker == name for speaker in speakers])
    train_x, train_y = x[~held_out], y[~held_out]
    mean = train_x.mean(dim=(0, 3), keepdim=True)
    scale = train_x.std(dim=(0, 3), keepdim=True).clamp_min(1e-5)
    train_x = (train_x - mean) / scale
    test_x = (x[held_out] - mean) / scale
    net = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(),
                        nn.AvgPool2d(2), nn.Conv2d(8, 12, 3, padding=1),
                        nn.ReLU(), nn.AdaptiveAvgPool2d((4, 3)),
                        nn.Flatten(), nn.Linear(144, 3))
    optimizer = torch.optim.Adam(net.parameters(), lr=0.003)
    for epoch in range(10):
        for ids in torch.randperm(len(train_y)).split(32):
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(net(train_x[ids]), train_y[ids])
            loss.backward()
            optimizer.step()
    net.eval()
    with torch.no_grad():
        predictions = net(test_x).argmax(dim=1)
    truth = y[held_out]
    matrix = torch.bincount(truth * 3 + predictions, minlength=9).reshape(3, 3)
    return len(train_y), matrix

n_train, matrix = evaluate_speaker("jackson")
assert n_train == 750 and matrix.sum() == 150
assert matrix.sum(dim=1).tolist() == [50, 50, 50]
print("rows = reference, columns = prediction")
print(matrix)
errors = matrix.clone()
errors.fill_diagonal_(0)
if errors.max() > 0:
    row, column = divmod(int(errors.argmax()), 3)
    print(f"most frequent error: {row} -> {column}, {errors[row, column]} examples")
```

## 혼동행렬을 읽는 순서

행의 합은 실제 해당 숫자의 파일 수다. 예를 들어 첫 행의 세 번째 칸은 실제 ‘zero’를 ‘two’라고 예측한 횟수다. 대각선 합을 150으로 나누면 정확도를 얻는다. 이 평가 집합에서는 세 범주의 빈도가 같아 하나의 범주만 항상 찍는 기준선이 1/3이다. 정확도와 함께 가장 큰 비대각선 칸을 읽으면 다음에 어떤 녹음을 들어 봐야 할지 결정할 수 있다.

검토본의 고정 환경에서 대각선은 50, 1, 0이었다. 정답 150건 중 51건을 맞혀 정확도는 34%였다. 특히 ‘two’ 50건 전부를 ‘zero’로 읽었다. 모델이 처음 듣는 한 사람에게 거의 한 범주만 반환했다는 것이 이 실험의 결과다. 파일이 있는 그대로 재현된다는 사실과 학습 결과가 쓸 만하다는 판단을 구분하자. 이 행렬을 본 뒤 전처리를 조정하면 jackson은 개발용 화자가 된다. 개선을 보고할 최종 평가에는 다시 분리한 화자가 필요하다.

**연습** 시험 화자를 바꾸기 전에 같은 코드를 다시 실행해 행렬이 재현되는지 확인하자. 이어 여섯 명을 한 명씩 제외하는 실험으로 확장하자. 한 사람에서 크게 틀리는 숫자가 모든 사람에게도 어려운지, 잘라 낸 파일이나 짧은 녹음에 오류가 몰리는지 구별해 기록한다. 화자 한 명의 점수는 서비스 사용자 전체에 대한 정확도 추정값으로 부족하다.

## 시험 화자를 여섯 번 바꿔 보면

방금 확인한 34%의 분모는 녹음 150건이지만, 그 녹음을 만든 시험 화자는 한 사람이다. 이제 여섯 명을 한 명씩 번갈아 시험 화자로 두자. 한 차례가 끝나면 모델과 최적화 상태를 버린다. 다음 화자가 이전 차례의 학습 자료에 있었기 때문이다. 표준화에 쓰는 대역별 평균과 표준편차도 차례마다 남은 다섯 사람의 녹음에서 다시 구한다. 위에서 만든 함수를 그대로 사용하면 모델 초기화부터 이 계산을 반복할 수 있다. 여기서는 학습 횟수와 가중치 초기화 규칙을 여섯 번 모두 고정한다.

```{.python .input}
by_speaker = {"jackson": matrix}
for name in sorted(set(speakers) - {"jackson"}):
    count, fold = evaluate_speaker(name)
    assert count == 750 and fold.sum(dim=1).tolist() == [50, 50, 50]
    by_speaker[name] = fold

pooled = torch.stack(list(by_speaker.values())).sum(dim=0)
assert pooled.sum() == 900
for name in sorted(by_speaker):
    fold = by_speaker[name]
    print(name, int(fold.diag().sum()), "/", int(fold.sum()))
print(pooled)
```

Windows CPU에서 같은 시드로 얻은 결과는 아래와 같다. 시험 녹음은 매 차례 150건이고 각 녹음은 한 번만 시험에 나온다. 예를 들어 lucas가 시험 차례에 낭독한 파일은 그 차례의 평균, 표준편차와 경사 계산 어디에도 들어가지 않는다.

| 시험 화자 | 맞힌 수 / 전체 | 정확도 |
|---|---:|---:|
| george | 73 / 150 | 48.7% |
| jackson | 52 / 150 | 34.7% |
| lucas | 100 / 150 | 66.7% |
| nicolas | 92 / 150 | 61.3% |
| theo | 89 / 150 | 59.3% |
| yweweler | 68 / 150 | 45.3% |
| 여섯 차례 합계 | 474 / 900 | 52.7% |

화자 한 명의 점수는 34.7%에서 66.7%까지 달랐다. 고정 Linux 빌드에서 앞서 본 51/150과 Windows에서 얻은 jackson의 52/150도 한 건 차이가 났다. 두 실행에서 정답 2를 모두 0으로 보낸 현상은 공통이었다. 따라서 이 실습은 플랫폼을 바꾸었을 때 모든 예측이 일치한다고 가정하지 않는다. 먼저 시험 집합과 행의 합이 같은지, 그다음 어느 칸의 값이 달라졌는지 확인한다.

합친 행렬의 마지막 행은 Windows에서 $(92,64,144)$였다. 여섯 화자의 ‘two’ 300건 중 144건을 맞혔다. jackson에서 전부 틀렸다는 관측을 모든 화자로 넓혔다면 이 144건을 설명할 수 없었을 것이다. 반대로 전체 평균만 적으면 한 사람에게 특정 숫자를 전혀 제공하지 못한 실패가 감춰진다. 어느 화자에게 어떤 오류가 집중됐는지 더 살피려면 합하기 전의 여섯 행렬로 돌아간다. 이 여섯 사람을 보고 새로운 모델을 선택했다면 마지막에는 다시 손대지 않은 화자의 자료가 필요하다.

## 시간축 정렬의 이득을 화자별로 세기

여섯 사람의 영어 숫자 발화를 입력하면 분류기가 사람을 기억해서 맞힐 수도 있다. 이번에는 한 사람의 녹음을 시험할 때 그 사람의 녹음을 기준 목록에서 전부 제외한다. 입력은 0부터 9까지의 고립 단어다. 한 숫자마다 나머지 다섯 화자의 0번 녹음 하나씩, 모두 50개의 기준 녹음을 놓는다. 시험에는 빠진 사람의 47, 48, 49번 녹음을 사용한다. 각 사람당 10종 × 3회 = 30건이고 여섯 사람을 차례로 시험하면 180건이다. 같은 원본을 편집한 사본은 이 비교에 없다. [FSDD의 녹음과 파일명 규약](https://github.com/Jakobovski/free-spoken-digit-dataset/tree/26eb9aaf76e81b692f806f9140c2d2777410d7a1)

한 녹음에서 짧은 음향 벡터들을 시간 순서대로 뽑아 다른 사람의 기준 녹음과 견준다. 첫 분류기는 두 녹음을 처음부터 끝까지 일정한 비율로 맞춘다. 두 번째는 단어 안의 어떤 소리는 더 길게, 어떤 소리는 더 짧게 대응시킨다. 어느 녹음의 이름을 고를지는 두 조건 모두 평균 거리가 가장 작은 후보로 정한다. 12장에서 이 거리를 손으로 계산한다. 먼저 예측해 보자. 두 번째 방식이 어느 한 사람에게 유리하다면 나머지 사람에게도 유리할까?

| 시험에서만 비교할 화자 | 시험 건수 | 일정한 비율로 정렬한 정답 | DTW로 정렬한 정답 |
|---|---:|---:|---:|
| george | 30 | 9 | 6 |
| jackson | 30 | 29 | 28 |
| lucas | 30 | 25 | 21 |
| nicolas | 30 | 16 | 17 |
| theo | 30 | 18 | 23 |
| yweweler | 30 | 17 | 20 |
| 합계 | 180 | 114 | 115 |

각 행은 **그 사람이 기준 목록에 없었던 회차**를 가리킨다. 여섯 회차의 기준 목록은 서로 다르다. 전체 정답은 하나 늘었다. 이제 114건의 정답이 모두 유지되고 새로 한 건만 맞았다고 가정해 보자. 실제 같은 파일의 두 판정을 짝지어 세면 양쪽 모두 맞은 것은 92건, 새로 맞은 것은 23건, 새로 틀린 것은 22건, 모두 틀린 것은 43건이다. 두 합계만 적으면 45건의 정오가 바뀌었다는 사실을 잃는다.

| 시험 녹음 | 목표 | 일정한 비율의 최근접 기준 | DTW의 최근접 기준 |
|---|---|---|---|
| 0_theo_48 | zero | jackson의 two | yweweler의 zero |
| 0_lucas_47 | zero | theo의 zero | jackson의 two |

첫 행의 정답 쪽 거리는 10.320에서 6.592로 크게 내려갔다. 원래 앞서던 two도 7.889에서 6.744로 내려갔으나 순위가 바뀌었다. 둘째 행은 같은 원리가 반대 방향으로 작용한 파일이다. **분류기에서 중요한 것은 후보 사이의 순위**다. DTW가 모든 파일 쌍에서 직선 경로 이하의 거리를 보장하더라도 더 많은 정답까지 보장하지는 않는다. 고립된 숫자 열 개 가운데 하나를 반드시 고르는 설정이라, 잡음만 있는 파일을 주어도 이름 하나가 나온다는 한계도 있다. [180건의 예측과 선택된 기준 녹음](https://github.com/wp230/speech-ai-engineering/blob/main/experiments/digit-dtw.csv)

**연습** 결과 CSV에서 두 방법이 모두 틀린 43건을 고른다. 두 방법이 같은 오답을 냈는지까지 알려면 어느 열을 비교해야 할까? 화자별로 시험 건수가 같아 전체 정답률과 화자 정답률의 단순 평균은 일치한다. 일부 녹음이 빠진 상황에서도 두 평균이 일치할 조건을 설명해 보자.

### 한 건 더 맞혔다는 차이는 얼마나 흔들릴까?

직선으로 시간을 맞춘 분류기가 114개, 시간을 늘이고 줄인 분류기가 115개를 맞혔다. 관측한 차이는 $100(115-114)/180$, 약 +0.56퍼센트포인트다. 여기서 “180번이나 시험했다”는 말의 단위에 주목하자. 마이크 앞에 앉은 사람은 여섯 명이고, 한 사람이 30번씩 말했다. 우연히 어떤 녹음을 더 자주 시험했을 때와, 어떤 사람의 녹음이 더 자주 들어왔을 때를 같은 방식으로 계산해도 될까?

먼저 파일 한 개에 두 방법의 결과를 **짝지어** 적는다. 직선 방법만 맞히면 −1, 두 방법의 정오가 같으면 0, 유연한 방법만 맞히면 +1이다. 180장 카드에 이 수를 하나씩 적으면 −1은 22장, 0은 135장, +1은 23장이다. 평균은 방금 계산한 차이와 같다. 직선 방법의 정답 목록에서 한 장을 뽑고 유연한 방법의 목록에서 따로 한 장을 뽑으면 전혀 다른 화자의 'zero'와 'eight'가 한 쌍이 될 수도 있다. 그러면 같은 파일을 두 번 판정한 실험 설계가 사라진다.

**녹음을 다시 뽑는 실험** 카드 한 장을 무작위로 뽑아 점수를 읽고 원래 자리에 돌려놓는다. 이렇게 180번 뽑아 평균을 구한다. 원래 시험에 없는 새 음성이 생기지는 않는다. 대신 관측된 녹음이 더 많이, 혹은 덜 들어갔다면 평균이 얼마나 달라질지 묻는다. 한 번 뽑은 뒤 합계의 분포는 세 점뿐이다. 두 번째 뽑기까지의 합이 +2일 확률은 $(23/180)^2$이다. 합이 0이 되려면 두 번 모두 0이거나, +1과 −1을 어느 순서로든 한 번씩 뽑아야 한다. 확률을 곱하고 같은 합에 해당하는 경우를 더하는 절차를 180번 되풀이하면 난수 없이 분포를 계산할 수 있다. 5장에서 본 이산 합성곱이 여기서는 확률을 더하는 연산으로 쓰인다.

**화자를 다시 뽑는 실험** 이번에는 카드 한 장에 그 사람의 녹음 30개를 통째로 올린다. 여섯 장의 정답 수 차이는 이름순으로 −3, −1, −4, +1, +5, +3이다. 예를 들어 theo를 두 번 뽑으면 그의 차이 +5도 두 번 더한다. 여섯 자리를 복원추출로 채우는 순서는 $6^6=46{,}656$가지다. 아래 코드는 첫 두 사람이 같은 경우도, 여섯 사람을 정확히 한 번씩 뽑는 경우도 모두 포함한다.

```{.python .input}
from itertools import product
import numpy as np

speaker_gain = [-3, -1, -4, 1, 5, 3]
gain_totals = np.array([sum(draw) for draw in product(speaker_gain, repeat=6)])
assert len(gain_totals) == 46656
bounds = np.quantile(gain_totals, [.025, .975], method="inverted_cdf")
assert bounds.tolist() == [-14, 16]
print(100 * bounds / 180)
```

![같은 정답 파일에서 녹음을 다시 뽑았을 때와 화자를 다시 뽑았을 때의 정확도 차이 누적 분포. 가로 점선은 2.5%와 97.5% 위치를 가리킨다.](figures/paired-speakers.png)

그림의 세로값은 가로축의 차이 *이하*가 나온 비율이다. 아래 점선에서 출발해 곡선이 처음 닿는 가로좌표를 읽으면 2.5백분위수다. 위 점선에서도 같은 작업을 한다. 파일을 뽑으면 두 경계는 −6.67과 +7.78퍼센트포인트, 화자를 뽑으면 −7.78과 +8.89퍼센트포인트다. 두 분포 모두 0의 양쪽에 걸친다. 표본을 뽑는 방식을 명시하지 않으면 +0.56이라는 값 하나에서 이 차이를 읽을 수 없다. 실제 ASR 평가에서 같은 화자의 발화 간 의존성을 고려하는 이유는 블록 단위 부트스트랩 연구에서도 다룬다. [Liu와 Peng의 ASR 블록 부트스트랩 연구](https://www.isca-archive.org/interspeech_2020/liu20c_interspeech.html)

```sh
uv run --locked python tools/paired_speakers.py --figure my-speaker-intervals.png
```

이 계산에서는 180개 파일의 예측을 고정했다. 화자를 다시 뽑을 때 참조 음성을 새로 고르거나 모델을 다시 학습하지 않았다. 여섯 사람이 더 큰 화자 집단에서 무작위로 뽑혔다는 보장도 없다. 따라서 그림은 *관측된 화자 구성을 바꾼 민감도*로 읽는다. 예컨대 원래 시험표에서 theo만 제외하고 나머지 다섯 사람을 한 번씩 세면 순증가는 −4개다. 평균이 0.56퍼센트포인트 높아졌다는 사실만으로 다음 화자가 어느 쪽에서 이득을 볼지 결정할 수 없다.

**풀이가 있는 문제** 모든 화자의 녹음을 그대로 한 벌씩 복제해 파일 수만 360개로 만들었다. 정확도 차이는 어떻게 될까? 분자와 분모가 두 배라서 그대로다. 사람 여섯 명을 단위로 다시 뽑으면 각 카드의 분자와 분모도 함께 두 배여서 분포 전체가 그대로다. 복제본까지 서로 독립인 파일로 취급하고 360번 뽑는다면? 한 번 뽑을 때의 분포는 여전히 같은데 평균에 들어가는 뽑기 수만 늘어 범위가 좁아진다. 녹음이 한 건도 새로 들어오지 않았다는 사실과 맞춰 보자.

## CNN이 없어도 풀리는 부분부터 재 보기

900건 중 474건을 맞혔다는 숫자에는 비교 기준이 더 필요하다. 아무 입력도 보지 않고 매번 같은 숫자를 내면 이 데이터에서는 300건을 맞힌다. 그렇다면 녹음에서 시간 순서를 전부 지워도 얼마나 맞힐 수 있을까? 학습이 빠르고 예측 근거를 꺼내 볼 수 있는 분류기를 하나 만들어 CNN과 같은 화자 분할에 놓자.

한 발화의 로그 Mel 행렬에서 각 대역을 시간에 따라 평균내면 24개 값이 남는다. 훈련 자료에서 같은 숫자를 읽은 사람들의 벡터를 다시 평균하면 숫자마다 중심 벡터 하나를 얻는다. 시험 발화를 같은 방식으로 요약해 세 중심까지의 제곱거리 $d_j=\sum_b (x_b-\mu_{jb})^2$를 구하고 가장 가까운 숫자 $j$를 선택한다. 여기에는 시간 순서와 프레임별 변화가 직접 들어갈 자리가 없다.

낮은 대역과 높은 대역 두 개만 있는 경우를 손으로 풀어 보자. 숫자 A의 중심이 $(2,0)$, B의 중심이 $(0,2)$이고 관측은 $(1.5,0.5)$다. A까지 제곱거리는 $0.25+0.25=0.5$, B까지는 $2.25+2.25=4.5$다. 이제 24차원에서도 덧셈 항만 늘어난다. 거리의 단위는 로그 대역 값의 제곱이므로 이 실습에서 얻은 중심 간 거리를 사람 사이의 생리적 차이로 해석할 수는 없다.

### 녹음이 끝난 뒤의 여백

1초로 채운 특징 전체를 평균내면 실제 녹음 길이에 따라 로그 바닥값인 프레임이 섞인다. 이를 확인하려고 두 번 계산한다. 한 번은 98개 모든 프레임을 평균내고, 다른 한 번은 원본 파일의 표본만으로 창이 완성된 프레임까지만 평균낸다. 뒤의 계산에도 원래 파일 안에 녹음된 정적 구간은 남는다. 사람의 음성이 실제로 시작하고 끝난 지점을 추정하는 17장의 VAD와는 측정 대상이 다르다.

```{.python .input}
assert min(recorded_frames) > 0
all_means = np.stack([f.mean(axis=1) for f in features])
recorded_means = np.stack([f[:, :n].mean(axis=1)
                           for f, n in zip(features, recorded_frames)])
digit_ids = np.array(labels)
speaker_names = np.array(speakers)

def centroid_predictions(vectors, held_name):
    is_test = speaker_names == held_name
    centers = np.stack([vectors[~is_test & (digit_ids == digit)].mean(axis=0)
                        for digit in range(3)])
    distance = ((vectors[is_test, None, :] - centers[None, :, :])**2).sum(axis=2)
    return distance.argmin(axis=1), digit_ids[is_test]

correct_by_rule = [0, 0]
for name in sorted(set(speakers)):
    correct = []
    for rule, vectors in enumerate([all_means, recorded_means]):
        guesses, truth = centroid_predictions(vectors, name)
        assert len(guesses) == 150
        hits = int(np.count_nonzero(guesses == truth))
        correct_by_rule[rule] += hits
        correct.append(hits)
    print(name, *correct)
print("total / 900", correct_by_rule)
```

**결과를 읽는 순서** 첫 번째 열과 두 번째 열에서 달라진 것은 평균에 넣은 프레임의 범위다. 두 경우 모두 각 시험 화자의 150개 녹음을 세 중심을 만드는 데서 제외했다. 한 사람이 어느 조건에서 많이 개선되고 다른 사람이 악화됐다면 두 현상을 함께 기록한다. 두 열의 차이만으로 그 원인이 화자의 발음인지, 파일 길이인지, 마이크나 배경인지 판정할 수는 없다. 같은 발화에 녹음 종료 뒤 여백만 다른 사본을 만들어 비교하면 다음 실험에서 한 가지 원인을 분리할 수 있다.

Windows CPU에서 전체 평균으로 맞힌 수는 409/900, 원본에 완전히 포함된 창만 평균내면 353/900이었다. 그런데 화자별로는 방향이 같지 않았다. nicolas는 91/150에서 50/150으로 줄었고 yweweler는 50/150에서 72/150으로 늘었다. 전체 평균 방식이 이 표에서 더 많은 파일을 맞혔다는 것만으로 여백이 낭독한 숫자의 안정적인 단서라고 말하기 어렵다. 새 기기가 녹음 끝을 다른 방식으로 자르면 그 단서도 바뀔 수 있다. 같은 분할에서 CNN은 474/900을 맞혔다. 이 비교에는 특징을 모으는 방식과 학습 방법이 함께 달라졌으므로 65건의 차이를 시간 순서 하나의 효과로 돌릴 수 없다.

**여백만 늘리는 검산** 한 대역에서 원래 로그 특징이 $a$인 프레임 하나를 관찰했다고 하자. 이후에 로그 바닥값 $b$인 프레임 세 개를 붙이면 전체 평균은 $(a+3b)/4$가 되고, 관측 프레임만 센 평균은 계속 $a$다. 이 예를 실제 24개 대역에 동시에 적용해 보자.

```{.python .input}
observed = features[0][:, :recorded_frames[0]]
floor_frames = np.full((observed.shape[0], 3), np.log(1e-8))
extended = np.concatenate((observed, floor_frames), axis=1)
observed_avg = observed.mean(axis=1)
expected_avg = (observed_avg * observed.shape[1] + 3*np.log(1e-8)) / extended.shape[1]
np.testing.assert_allclose(extended.mean(axis=1), expected_avg)
np.testing.assert_allclose(extended[:, :observed.shape[1]].mean(axis=1), observed_avg)
```

이 검산은 원음에 새 소리를 더하지 않고 특징 행렬 뒤에 완전히 빈 프레임만 붙였다. 원음의 끝에 0표본을 더한 뒤 STFT부터 다시 계산하면 신호와 여백이 섞이는 경계 창도 새로 생길 수 있다. 6장의 창 범위를 기록해 둬야 두 실험을 같은 것으로 혼동하지 않는다.

## 0.8을 넘으면 사용자에게 바로 보여 줘도 될까?

숫자 후보와 함께 점수를 화면에 표시한다고 하자. ‘0’에 0.99라는 숫자가 붙으면 독자는 비슷한 경우 백 번 중 아흔아홉 번 정도 맞힐 것이라고 기대할 수 있다. 가장 가까운 중심을 찾는 분류기는 후보의 순서를 제공한다. 그 순서를 확률처럼 읽으려면 점수 크기와 관측된 정답률도 대조해야 한다. 이번에는 같은 900건을 용도 셋으로 나눠, 분류기가 똑같은 숫자를 출력해도 확인 화면으로 보내는 건수가 어떻게 바뀌는지 측정한다.

세 중심까지의 제곱거리에 마이너스를 붙여 점수 $z_j=-d_j$로 쓴다. 양수 $T$로 나눈 뒤 softmax를 적용하면 $p_j=\exp(z_j/T)/\sum_k\exp(z_k/T)$다. 모든 후보에 같은 양수로 나누므로 순서는 그대로다. 두 후보만 있는 손계산에서 점수 차이가 4라면 첫 후보의 확률은 $1/(1+\exp(-4/T))$다. $T=1$에서는 약 0.982, $T=4$에서는 약 0.731이다. 두 경우 모두 첫 후보가 이기지만 0.8을 넘는 경우는 첫째뿐이다. 온도 조정이라는 이름은 $T$가 커질수록 확률이 여러 후보로 퍼지는 데서 이해할 수 있다. Guo 등은 학습된 분류기의 출력에 이 방법을 적용했다. 여기서는 거리 기반 분류기의 점수 크기를 시험한다. [Guo 등의 온도 조정 연구](https://proceedings.mlr.press/v70/guo17a.html)

**훈련, 조정, 평가의 역할** george, lucas, nicolas, yweweler의 녹음 600건으로 세 숫자의 중심만 구한다. 이미 정한 여백 포함 평균을 쓴다. theo의 150건에서는 후보 온도 여섯 개를 비교해 정답에 준 평균 음의 로그 확률이 가장 작은 온도를 고른다. jackson의 150건은 선택이 끝난 뒤 한 번 평가한다. 앞에서 보고한 다섯 화자 훈련과 달리 이번 중심은 네 화자로 만들었다. 어느 단계에서 누구의 정답을 보았는지가 바뀌므로 두 표의 차이를 온도 하나의 효과로 읽지 않도록 하자.

```{.python .input}
from scipy.special import log_softmax

speaker_names = np.asarray(speakers)
targets = np.asarray(labels)
pool = np.stack([f.mean(axis=1) for f in features])
calibrate = speaker_names == "theo"
evaluate = speaker_names == "jackson"
fit = ~(calibrate | evaluate)
centers = np.stack([pool[fit & (targets == digit)].mean(axis=0) for digit in range(3)])
scores = -((pool[:, None, :] - centers[None, :, :])**2).sum(axis=2)

def assess(indices, temperature):
    logp = log_softmax(scores[indices] / temperature, axis=1)
    truth = targets[indices]
    best = logp.argmax(axis=1)
    loss = -logp[np.arange(len(truth)), truth].mean()
    accepted = logp.max(axis=1) >= np.log(.8)
    correct = best == truth
    return loss, int(correct.sum()), int(accepted.sum()), int((correct & accepted).sum())

grid = [1, 4, 16, 64, 256, 1024]
chosen = min(grid, key=lambda temperature: assess(calibrate, temperature)[0])
print("calibration losses", [round(assess(calibrate, t)[0], 3) for t in grid])
assert chosen == 256
assert (fit.sum(), calibrate.sum(), evaluate.sum()) == (600, 150, 150)
for value in [1, chosen]:
    print(value, assess(evaluate, value))
assert assess(evaluate, 1)[1:] == (50, 150, 50)
assert assess(evaluate, chosen)[1:] == (50, 1, 1)
```

theo에서 여섯 온도의 평균 손실은 작은 온도부터 58.294, 14.612, 3.831, 1.416, 1.066, 1.077이었다. 그래서 256을 고른다. 거리의 단위와 범위가 달라지면 이 숫자도 달라진다. 손실 계산에는 `log_softmax`를 사용해 작은 확률을 먼저 0으로 반올림한 뒤 로그를 취하는 문제를 줄였다. [SciPy의 log_softmax 계산](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.log_softmax.html)

| jackson의 녹음 150건 | 평균 음의 로그 확률 | 전체 정답 | 0.8 이상인 건수 | 그중 정답 |
|---|---:|---:|---:|---:|
| 원래 점수, $T=1$ | 110.182 | 50 | 150 | 50 |
| 조정한 점수, $T=256$ | 1.054 | 50 | 1 | 1 |

처음에는 150건 모두에서 최대 확률이 0.8을 넘었다. 그중 100건은 틀렸다. 온도를 바꾸자 평균 손실은 크게 줄었지만 분류가 맞은 녹음은 여전히 50건이다. ‘0.8 이상에서 100% 정답’이라고만 쓰면 150건 중 한 건에 대한 관찰이라는 사실이 사라진다. 나머지 149건을 모두 확인 화면으로 보낸다면 거의 모든 입력에서 추가 행동을 요구하는 셈이다. 한 모델을 검토할 때에는 전체 정답, 문턱을 넘은 건수, 그 안의 정답, 사용자에게 돌아가는 확인 요청을 함께 세자.

**설계 문제** 모든 후보 점수가 정확히 같으면 $T$에 관계없이 세 확률 모두 $1/3$이다. 이 모델은 언제나 0.8 문턱에서 보류되고 정답의 평균 음의 로그 확률은 $\log 3$이다. 위 표에서 1.054가 이 기준보다 얼마나 낮은지 계산해 보자. 30장에서 발화 보조기의 후보 선택 화면을 설계할 때 이 숫자 세 개짜리 영어 실험의 0.8을 그대로 채택할 근거는 없다. 거기서 다시 측정해야 할 대상은 사용자가 고른 전달문과 수정에 든 행동 수다.

## 길이가 다른 발화를 같은 길이의 벡터로 읽기

숫자 분류기는 발화당 한 개의 숫자 이름을, 21장의 화자 모델은 발화당 한 개의 화자 벡터를 낸다. ‘five’를 빠르게 말한 파일과 천천히 말한 파일의 표본 수는 다르다. 뒤에 붙일 선형층의 가중치를 두 파일이 공유하려면, 프레임 수가 달라도 폭이 일정한 표현을 만들어야 한다. 가장 간단한 방법은 시간축을 따라 각 특징의 평균을 구하는 것이다.

어떤 특징이 세 프레임에서 1, 1, 1을 기록했다. 다른 녹음에서는 0, 1, 2를 기록했다. 평균은 둘 다 1이지만 두 번째 녹음에서만 특징이 흔들린다. 평균 뒤에 표준편차를 이어 붙이면 이 차이를 보존할 수 있다. 특징이 $D$개면 출력의 폭은 $2D$다. 아래 셀은 뒤집은 순서와 흔들림이 다른 경우를 각각 계산한다.

```{.python .input}
import torch

frames = torch.tensor([[[1.], [1.], [1.]], [[0.], [1.], [2.]]])
def pool_frames(frames):
    return torch.cat([frames.mean(dim=1), frames.std(dim=1)], dim=-1)

summary = pool_frames(frames)
print(summary)
torch.testing.assert_close(summary, torch.tensor([[1., 0.], [1., 1.]]))
torch.testing.assert_close(summary, pool_frames(frames.flip([1])))
```

두 번째 행의 표준편차는 1이다. PyTorch 기본값은 편차 제곱합을 $T-1$로 나눈다. 이 예에서는 $(1+0+1)/(3-1)=1$이다. 프레임이 하나만 남은 경우 이 계산의 분모는 0이다. 짧은 입력까지 지원하려면 프레임을 만드는 층이 얼마나 줄이는지와 통계량에 몇 프레임이 필요한지 함께 확인해야 한다.

**실제 모델 안에서 찾기** 21장의 WavLM 화자 모델은 시간 문맥을 읽는 층을 지나 마지막 TDNN 출력에 이 연산을 적용한다. FSDD의 `5_george_8` 파일 하나를 모델에 넣어 중간 텐서와 마지막 출력을 측정했다. 앞부분의 표본율은 16 kHz다. 다음 표는 이 녹음 한 개의 경로다. [Transformers 4.53.3의 WavLMForXVector 구현](https://github.com/huggingface/transformers/blob/v4.53.3/src/transformers/models/wavlm/modeling_wavlm.py)

| 위치 | 관찰한 배열 모양 | 한 행이 나타내는 것 |
|---|---|---|
| 리샘플링한 원음 | 6,480 | 시간 순서의 음압에 대응하는 수치 |
| 마지막 TDNN 출력 | 1 × 6 × 1,500 | 한 녹음에 문맥 특징 여섯 프레임 |
| 평균과 표준편차를 결합한 출력 | 1 × 3,000 | 특징 좌표마다 요약값 두 개 |
| 선형층을 지난 화자 임베딩 | 1 × 512 | 녹음 전체를 대조하는 벡터 |

마지막 TDNN 출력을 따로 받아 평균과 표준편차를 붙인 뒤 모델의 같은 선형층에 넣으면, 모델이 반환한 임베딩과의 최대 절대차는 이 실행에서 0이었다. 여섯 *특징 프레임*을 역순으로 놓고 요약하면 최대 절대차는 $1.8\times10^{-7}$ 이내였다. 합산 순서에 따른 부동소수점 오차 규모다. 여기서 원음을 거꾸로 재생해도 화자 점수가 같을 것이라고 예측하면 중간 단계를 빠뜨리게 된다. 특징 프레임을 만드는 신경망이 먼저 순서와 문맥을 읽기 때문이다.

**연습** 길이 셋과 길이 다섯인 특징열을 묶어 배치로 계산하려고 짧은 배열 끝에 0 두 개를 채웠다. 원래 [1, 1, 1]이었던 특징의 평균을 손으로 다시 계산하고, 유효한 길이까지만 계산했을 때와 대조하자. 앞단에서 프레임 수가 줄었다면 원음의 표본 개수를 그대로 특징 배열의 마스크 길이로 쓸 수 있을까?
