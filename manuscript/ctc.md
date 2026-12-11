# 13장 ‘가가’ 사이에 왜 빈 기호가 필요할까?

음성 인식 모델이 세 프레임 각각에서 두 가지 선택에 확률을 매겼다고 하자.

| 기호 | 한 프레임에서의 선택 | 확률 |
| --- | --- | ---: |
| `가` | 글자 후보를 낸다 | 0.6 |
| `blank` | 빈 기호를 낸다 | 0.4 |

CTC에서 빈 기호를 선택한 프레임은 최종 전사에 글자를 더하지 않는다. 소리가 이어지는 중에도 모델은 빈 기호를 낼 수 있다.

## 경로에서 글자 읽기

먼저 연속해서 나온 같은 기호를 하나로 합친 뒤, 빈 기호를 지운다. 경로 `가 가 가`에서는 세 기호가 하나로 합쳐져 전사가 **가**가 된다. 경로 `가 blank 가`에서는 두 글자가 떨어져 있어 둘 다 살아남는다. 마지막에 빈 기호를 지우면 전사는 **가가**가 된다.

입력이 주어졌을 때 경로 확률은 프레임별 선택 확률의 곱이고, 목표 전사의 확률은 그 전사를 만드는 경로 확률의 합이다. [Graves 외, 2006, §3.1](https://www.cs.toronto.edu/~graves/icml_2006.pdf)

## 여덟 경로의 확률 더하기

손으로 먼저 세어 보자. 여덟 경로 중 빈 전사는 `blank blank blank` 하나(0.064), ‘가가’는 `가 blank 가` 하나(0.144)다. 남은 여섯 경로가 모두 ‘가’를 만들므로 그 확률은 1 − 0.064 − 0.144 = 0.792다.

```{.python .input}
from collections import defaultdict
from itertools import groupby, product
from math import prod, log
import torch

p = (0.4, 0.6)  # blank, 가
mass = defaultdict(float)
for path in product(range(2), repeat=3):
    target = tuple(token for token, _ in groupby(path) if token != 0)
    mass[target] += prod(p[token] for token in path)
    print(path, "->", target)
log_probs = torch.tensor(p, dtype=torch.float64).log().repeat(3, 1, 1)
criterion = torch.nn.CTCLoss(blank=0, reduction="sum")
for target, expected in [((1,), 0.792), ((1, 1), 0.144)]:
    assert abs(mass[target] - expected) < 1e-12
    loss = criterion(log_probs, torch.tensor(target), (3,), (len(target),))
    assert abs(loss.item() + log(expected)) < 1e-10
    print(target, round(mass[target], 3), round(loss.item(), 4))
```

코드에서 0은 빈 기호, 1은 ‘가’다. 라이브러리 입력의 세 축은 시간 3, 배치 1, 기호 2이다. 손계산과 비교하려고 로그 확률을 넣고 목표 길이로 나누지 않는 손실을 선택했다. 실제 문장에서는 프레임이 하나 늘 때마다 열거할 경로가 늘어난다. 이 예제의 열거는 정의를 검산하기 위한 것이다. [PyTorch CTCLoss, 입력과 reduction](https://docs.pytorch.org/docs/stable/generated/torch.nn.CTCLoss.html)

**연습** 두 프레임만으로 ‘가가’를 낼 수 있을까? 네 경로를 적어 보고 왜 반복 글자에는 프레임이 하나 더 필요한지 설명하자.


## 100프레임을 여덟 경로처럼 셀 수 있을까?

13장 첫 문제에서 경로 하나의 확률을 계산한 뒤 같은 전사를 만드는 경로를 모았다. 매 프레임에서 둘 중 하나를 고른다면 100프레임의 경로 수는 $2^{100}$이다. 하지만 전사가 ‘가’인 경로끼리는 **지금까지 어디까지 읽었는가**가 같으면 남은 프레임에서 할 수 있는 선택도 같다. 그 순간까지 쌓인 확률을 미리 더해서 가지고 가자.

목표 ‘가’의 앞뒤에 빈 기호를 붙이면 세 칸이 된다. 첫 칸은 아직 글자가 시작되지 않은 상태, 둘째는 ‘가’를 내는 중인 상태, 셋째는 그 글자를 마친 상태다. 첫 프레임 전에는 첫 칸에만 1을 놓는다. 첫 프레임을 읽으면 0.4가 첫 칸에 남고 0.6이 둘째 칸으로 간다. 셋째 칸에는 아직 도착할 수 없다. 다음 프레임에서 둘째 칸으로 올 수 있는 이전 상태는 첫째와 둘째다. 이 둘의 합에 현재 ‘가’의 확률 0.6을 곱한다.

| 소비한 프레임 | 시작 빈칸 | 글자 ‘가’ | 끝 빈칸 |
|---:|---:|---:|---:|
| 0 | 1 | 0 | 0 |
| 1 | 0.4 | 0.6 | 0 |
| 2 | 0.16 | 0.6 | 0.24 |
| 3 | 0.064 | 0.456 | 0.336 |

세 번째 행까지는 세 칸의 합이 1이다. 마지막 행은 합이 0.856이다. 없어진 0.144는 어디로 갔을까? 이미 끝 빈칸에 도달했다가 다시 ‘가’를 낸 경로다. 이 경로의 전사는 ‘가가’이므로 이 표에 다음 칸이 없다. 목표 ‘가’를 완성한 마지막 두 칸만 더하면 $0.456+0.336=0.792$다. 경로 하나의 확률이 0.792였던 적은 없다. [Graves 외의 CTC 전방 계산, 3.2절](https://www.cs.toronto.edu/~graves/icml_2006.pdf)

### 한 칸을 건너도 되는 조건

목표가 ‘가나’라면 다섯 칸의 순서는 빈칸, 가, 빈칸, 나, 빈칸이다. ‘가’에서 곧바로 ‘나’로 건너도 축약 결과는 ‘가나’다. 그런데 목표 ‘가가’에서 같은 이동을 허용하면 연속한 두 ‘가’가 하나로 합쳐진다. 따라서 두 칸 전에서 건너오는 길은 현재 칸이 실제 글자이고 두 칸 전 글자와 다를 때만 열어 둔다. 제자리에 남는 길과 한 칸 전에서 들어오는 길은 그대로 둔다. [Hannun의 CTC 정렬과 추론 그림](https://distill.pub/2017/ctc/)

```{.python .input}
import numpy as np

def ctc_forward(probabilities, target):
    states = [0]
    for token in target:
        states.extend([token, 0])
    table = np.zeros((len(probabilities) + 1, len(states)))
    table[0, 0] = 1.0
    for t, frame in enumerate(probabilities, start=1):
        for s, token in enumerate(states):
            incoming = table[t-1, s]
            if s >= 1:
                incoming += table[t-1, s-1]
            if s >= 2 and token != 0 and token != states[s-2]:
                incoming += table[t-1, s-2]
            table[t, s] = frame[token] * incoming
    return table, table[-1, -2:].sum()

three = np.tile([0.4, 0.6], (3, 1))
steps, one = ctc_forward(three, [1])
np.testing.assert_allclose(steps[-1], [0.064, 0.456, 0.336])
np.testing.assert_allclose(one, mass[(1,)])
np.testing.assert_allclose(ctc_forward(three, [1, 1])[1], mass[(1, 1)])
np.testing.assert_allclose(ctc_forward(three, [])[1], mass[()])
```

전사가 비어 있으면 표는 빈 기호 한 칸이다. 마지막 줄의 슬라이스는 이때도 존재하는 한 칸만 더한다. 전사에 토큰이 $U$개면 칸은 $2U+1$개이고, 매 프레임마다 각 칸에서 읽는 이전 값은 최대 세 개다. 따라서 계산량은 프레임 수와 칸 수의 곱에 비례한다. 수업에서는 경로가 막히는 순간을 눈으로 보려고 표를 전부 남겼다. 마지막 확률만 필요하다면 이전 행과 현재 행만 보관해도 된다.

### 손실이 무한대일 때 처음 볼 것

‘가가’와 ‘가나’는 둘 다 목표 길이가 2다. 하지만 두 프레임으로 ‘가나’를 만드는 경로는 있고 ‘가가’를 만드는 경로는 없다. 목표 토큰 수에 이웃한 같은 토큰 쌍의 수를 더하면 가능한 경로에 필요한 최소 프레임 수가 된다. 여기서 길이는 WAV의 표본 수가 아니라 **인코더가 줄인 뒤의 프레임 수**다. 14장에서 이 두 길이를 직접 계산한다.

```{.python .input}
two_frames = np.array([[0.2, 0.5, 0.3], [0.4, 0.2, 0.4]])
for tokens, expected_prob in [([1, 2], 0.2), ([1, 1], 0.0)]:
    _, probability = ctc_forward(two_frames, tokens)
    np.testing.assert_allclose(probability, expected_prob)
    logits = torch.from_numpy(two_frames).log()[:, None, :]
    measured_loss = criterion(logits, torch.tensor(tokens), (2,), (2,)).item()
    if probability:
        np.testing.assert_allclose(measured_loss, -log(probability))
    else:
        assert measured_loss == float("inf")
    print(tokens, probability, measured_loss)
```

‘가나’의 유일한 경로 확률은 $0.5\times0.4=0.2$다. ‘가가’의 경로 확률 합은 0이고 음의 로그 손실은 무한대다. 입력 길이와 정답 토큰을 보지 않고 학습률만 낮춘다면 이 예제의 결과는 바뀌지 않는다. 반대로 길이가 충분한 긴 발화에서도 많은 작은 확률을 계속 곱하면 컴퓨터가 표현할 수 있는 범위보다 작아질 수 있다. 이것은 경로가 존재하지 않는 경우와 다른 고장이다. 실제 구현이 로그 확률을 받는 이유를 9장의 안정적인 로그 합 계산과 연결해 보자.

**검산 문제** 빈 기호 확률 0.6, ‘가’ 확률 0.4인 두 프레임을 만들어 보자. 프레임마다 가장 큰 값만 고르면 두 번 다 빈 기호를 고른다. 그러나 빈 전사의 질량은 $0.6^2=0.36$이고 ‘가’의 질량은 나머지 0.64다. 위 함수로 두 값을 확인하고, ‘가장 확률이 큰 경로’와 ‘확률 합이 가장 큰 전사’를 평가할 때 각각 무엇을 비교했는지 적어 보자.
