# 10장 처음 듣는 화자의 숫자를 구별할 수 있을까?

어떤 사람이 ‘둘’을 말한 녹음으로 학습한 모델이 같은 사람의 다음 녹음을 맞혔다. 이제 이 모델을 다른 사람에게 건네도 될까? 같은 사람의 두 녹음은 음색과 녹음 환경을 공유할 수 있다. 새 화자에 대한 질문에 답하려면 평가용 화자를 먼저 정하고 그 사람의 소리를 학습에서 빼야 한다.

여기서는 영어 숫자 0, 1, 2를 사용한다. FSDD는 화자의 이름, 숫자와 녹음 번호를 파일 이름에 담고 있어 분할을 눈으로 점검할 수 있다. 독자의 한국어 발음 성능은 별도로 평가해야 한다. [FSDD 원본과 파일명 규약](https://github.com/Jakobovski/free-spoken-digit-dataset/tree/26eb9aaf76e81b692f806f9140c2d2777410d7a1)

## 누가 무엇을 말했는가?

아래 코드는 고정된 데이터 버전을 내려받아 세 숫자의 녹음을 고른다. 학습 도중에 평가 녹음을 들여다보지 않도록 jackson을 평가 화자로 미리 정한다. 실습의 첫 출력에서 화자별 파일 수가 서로 맞는지 확인하자.

```{.python .input}
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import PurePosixPath
from urllib.request import urlopen
from zipfile import ZipFile
import wave

import numpy as np
import librosa
import torch
from torch import nn

revision = "26eb9aaf76e81b692f806f9140c2d2777410d7a1"
url = f"https://codeload.github.com/Jakobovski/free-spoken-digit-dataset/zip/{revision}"
with urlopen(url, timeout=90) as response:
    payload = response.read()
assert sha256(payload).hexdigest() == "beaca4fb849cad13103b2cffba913b3d7fdb5f15222da4ddd07187b3c38a757a"
bank = librosa.filters.mel(sr=8000, n_fft=200, n_mels=24, htk=True, norm=None)
window = np.hanning(200)
features, labels, speakers = [], [], []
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
