# 13장 · ‘가가’ 사이에 왜 빈 기호가 필요할까?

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

**연습** · 두 프레임만으로 ‘가가’를 낼 수 있을까? 네 경로를 적어 보고 왜 반복 글자에는 프레임이 하나 더 필요한지 설명하자.

