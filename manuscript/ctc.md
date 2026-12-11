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

세 번째 행까지는 세 칸의 합이 1이다. 마지막 행은 합이 0.856이다. 없어진 0.144는 어디로 갔을까? 이미 끝 빈칸에 도달했다가 다시 ‘가’를 낸 경로다. 이 경로의 전사는 ‘가가’이므로 이 표에 다음 칸이 없다. 목표 ‘가’를 완성한 마지막 두 칸만 더하면 $0.456+0.336=0.792$다. 경로 하나의 확률이 0.792였던 적은 없다. [Graves 외의 CTC 전방 계산, 4.1절](https://www.cs.toronto.edu/~graves/icml_2006.pdf)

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

## ‘가’가 언제 나왔는지 몰라도 어느 점수를 올릴 수 있을까?

녹음의 전사는 ‘가’다. 세 프레임 중 어디에 ‘가’라고 표시할지 사람은 알려 주지 않았다. 그렇다면 학습기는 첫 프레임과 가운데 프레임에 똑같은 방향의 수정을 요구할까? 처음에는 두 프레임 모두 ‘가’의 확률이 0.6이지만, 같은 전사에 기여하는 경로를 모으면 서로 다른 답이 나온다.

가운데에서 ‘가’를 낸 경로를 모두 모으면 확률의 합은 0.6이다. 나머지 두 자리에서 빈 기호나 ‘가’ 중 무엇을 골라도 가운데 글자와 이어져 전사는 ‘가’다. 한편 첫 자리에서 ‘가’를 낸 경로의 합도 처음에는 0.6이지만, 여기에는 목표를 ‘가가’로 만드는 `가 blank 가`가 들어 있다. 목표가 정확히 ‘가’인 경로만 남기면 $0.6-0.144=0.456$이다. 마지막 자리의 계산도 첫 자리와 같다.

이제 전사가 ‘가’라는 조건을 붙인다. 남은 전체 질량은 앞 절에서 계산한 0.792다. 이를 분모로 쓰면 각 프레임이 ‘가’를 맡을 조건부 확률을 얻는다. 이 값을 $q_t$라고 쓰자. 정렬이 여러 개여도 경로 확률로 가중한 한 줄의 학습 신호를 만들 수 있다.

| 프레임 | ‘가’를 내며 목표를 만족하는 질량 | 조건부 확률 $q_t$ | 원래 확률에서 $q_t$를 뺀 값 |
|---|---:|---:|---:|
| 첫째 | 0.456 | 0.5758 | +0.0242 |
| 가운데 | 0.600 | 0.7576 | −0.1576 |
| 마지막 | 0.456 | 0.5758 | +0.0242 |

마지막 열이 9장에서 다룬 점수의 기울기다. 한 프레임의 softmax 직전 ‘가’ 점수를 $z_t$, 그 프레임이 ‘가’를 낼 확률을 $p_t$라고 하자. 경로 하나를 알고 있다면 음의 로그 손실의 미분은 그 경로가 ‘가’를 낸 자리에서 $p_t-1$, 빈 기호를 낸 자리에서 $p_t$다. 여러 경로 확률을 합한 뒤 음의 로그를 취해 미분하면 각 경로가 차지한 확률 몫으로 이 두 값을 평균하게 된다. 따라서 $(p_t-1)q_t+p_t(1-q_t)=p_t-q_t$다. 기울기를 빼는 방향으로 한 걸음 움직이면 가운데의 ‘가’ 점수는 올라가고 양 끝의 점수는 조금 내려간다. 독립적인 세 점수를 둔 이 계산에서 출발해, 실제 모델은 역전파로 여러 프레임이 공유하는 인코더 가중치까지 갱신한다. [Graves 등의 CTC 출력 미분, 식 16](https://www.cs.toronto.edu/~graves/icml_2006.pdf)

```{.python .input}
initial = torch.tensor([[.4, .6]] * 3, dtype=torch.float64).log()
scores = initial.clone().requires_grad_()

def loss_for_ga(z):
    frame_logp = z.log_softmax(dim=1)[:, None, :]
    return criterion(frame_logp, torch.tensor([1]), (3,), (1,))

loss_for_ga(scores).backward()
conditional = torch.tensor([.456, .600, .456], dtype=scores.dtype) / .792
torch.testing.assert_close(scores.grad[:, 1], .6 - conditional)
torch.testing.assert_close(scores.grad[:, 0], -scores.grad[:, 1])
print("ga gradients", scores.grad[:, 1].tolist())

step = torch.zeros_like(initial)
step[1, 1] = 1e-4
difference = (loss_for_ga(initial + step) - loss_for_ga(initial - step)) / 2e-4
torch.testing.assert_close(difference, scores.grad[1, 1])
```

가운데 점수만 작게 올린 손실과 작게 내린 손실도 직접 비교했다. 빈 기호와 ‘가’ 점수의 기울기 합은 매 프레임에서 0이다. 두 점수에 같은 수를 더하면 softmax 확률이 변하지 않는 성질로 한 번 더 검산할 수 있다. 이 표는 현재 모델과 목표 전사에서 계산한 후보의 몫이다. 사람이 발음을 시작한 실제 시각을 표시하는 주석으로 사용하려면 17장의 시간 경계 검토가 따로 필요하다.

**연습** 목표를 ‘가가’로 바꾸자. 이번에는 살아남는 경로가 하나다. ‘가’의 조건부 확률은 순서대로 1, 0, 1이다. 따라서 ‘가’ 점수의 기울기는 −0.4, +0.6, −0.4가 되어야 한다. 목표 텐서와 목표 길이만 바꾸어 부호까지 확인해 보자. 같은 원래 확률에서 가운데 프레임의 갱신 방향이 뒤집힌 이유를 경로 그림 위에 표시한다.

## 빈 기호, 공백, 끝 기호는 서로 어디에 쓰일까?

지금까지는 손으로 센 실험의 빈 기호를 0이라고 정했다. 실제 체크포인트에서도 0일까? 15장의 한국어 CTC 모델에서 ‘가’의 ID는 26이고 빈 기호에 쓰는 패딩 ID는 1204다. 단어 사이를 나누는 토큰은 또 다른 ID인 859다. ‘사골 국물’을 모델의 토크나이저에 넣으면 $[467,905,859,167,232]$가 된다. 859는 최종 문장에서 공백을 만들어야 하고 1204는 CTC 경로를 읽으면서 사라진다. 이 둘을 같은 ‘빈칸’이라고 불렀다면 어느 쪽을 지워야 할지 정할 수 없다. [한국어 CTC 체크포인트의 어휘 파일](https://huggingface.co/kresnik/wav2vec2-large-xlsr-korean/blob/629c9a3501c10ba128bf3fa1eebb12af3be03f61/vocab.json)

같은 정수 배열도 **경로인지, 이미 정한 목표 토큰열인지**에 따라 읽는 규칙이 다르다. `[26,26]`이 인코더 두 프레임의 선택이라면 CTC 축약 뒤 ‘가’다. 이미 사람이 정한 목표 토큰열이라면 ‘가가’다. 목표를 디버깅하면서 CTC 프레임 경로를 읽는 기본 동작으로 출력하면 학습 데이터에 있던 반복 글자를 사람이 스스로 없애고 그 원인을 인식기에서 찾게 된다. [Transformers의 Wav2Vec2 CTC 토크나이저](https://huggingface.co/docs/transformers/v4.53.0/model_doc/wav2vec2)

다음은 저장소의 ASR 환경에서 실행할 수 있는 코드다. 두 모델 모두 가중치를 실행할 필요 없이 토크나이저 파일만 있으면 이 질문을 확인할 수 있다. 특수 시작 및 언어 토큰 수가 섞이지 않도록 텍스트를 부호화할 때 `add_special_tokens=False`로 정한다.

```python
from transformers import AutoTokenizer

ctc_tok = AutoTokenizer.from_pretrained(
    "kresnik/wav2vec2-large-xlsr-korean",
    revision="629c9a3501c10ba128bf3fa1eebb12af3be03f61"
)
text_ids = ctc_tok("가가", add_special_tokens=False).input_ids
assert text_ids == [26, 26]
assert ctc_tok.decode(text_ids) == "가"
assert ctc_tok.decode(text_ids, group_tokens=False) == "가가"
assert ctc_tok.decode([26, ctc_tok.pad_token_id, 26]) == "가가"
```

### 한 토큰이 한 음절이라는 가정 깨기

Whisper의 다국어 토크나이저로 ‘집에 사골 국물 끓이는’를 부호화하면, 특수 토큰을 제외하고 10개가 나온다. 같은 문장에서 CTC의 한국어 토크나이저는 12개를 냈다. 띄어쓰기를 뺀 한글 음절 수는 9다. 서로 다른 수가 나온 것은 같은 문자열을 어디서 끊는지와 공백을 어떤 토큰에 담는지가 다르기 때문이다. Whisper의 토큰 하나는 온전한 음절을 담을 수도, 공백과 음절을 함께 담을 수도, 음절 하나를 구성하는 바이트의 일부만 담을 수도 있다. [Whisper의 고정된 토크나이저 파일](https://huggingface.co/openai/whisper-tiny/blob/169d4a4341b33bc18d8881c4b69c2e104e1cc0af/tokenizer.json)

| Whisper 토큰 ID | 그 토큰이 담은 16진 바이트 | 문장 안에서 읽는 방법 |
|---:|---|---|
| 4744 | 20 EC 82 AC | 공백과 ‘사’를 함께 읽는다 |
| 1155 | EA B3 | ‘골’의 첫 두 바이트라 다음 조각을 기다린다 |
| 101 | A8 | 바로 앞 조각과 합쳐 ‘골’이 된다 |
| 13858 | 20 EA B5 AD | 공백과 ‘국’을 함께 읽는다 |
| 28386 | EB AC BC | 한 음절 ‘물’이다 |
| 20813 | EC 9D B4 EB 8A 94 | 두 음절 ‘이는’를 한 번에 읽는다 |

‘골’의 앞 조각과 뒤 조각을 합치기 **전에** 각각 화면 문자열로 바꾸면 어떻게 될까? UTF-8은 한 글자가 여러 바이트를 쓸 수 있다. `EA B3`만 읽었을 때는 아직 필요한 세 번째 바이트가 없고, `A8`만 따로 읽으면 앞부분이 없는 연속 바이트다. 둘을 각자 대체 문자로 바꾼 뒤 문자열끼리 더해도 원래의 ‘골’은 돌아오지 않는다. 다음 셀은 편집기와 폰트에 영향을 받지 않도록 대체 문자를 유니코드 번호로 출력한다. [UTF-8 바이트열의 정의, RFC 3629 3절](https://www.rfc-editor.org/rfc/rfc3629#section-3)

```{.python .input}
pieces = [bytes.fromhex("ea b3"), bytes.fromhex("a8")]
separate = "".join(piece.decode("utf-8", errors="replace") for piece in pieces)
combined = b"".join(pieces).decode("utf-8")
assert [ord(char) for char in separate] == [0xfffd, 0xfffd]
assert combined == "골"
print([f"U+{ord(char):04X}" for char in separate], combined)
```

화면에서 깨진 글자를 보았을 때에는 어느 단계에서 대체가 발생했는지 좁혀 보자. 위 실험은 정상적인 토큰열을 잘못된 경계에서 문자열로 바꾼 경우다. 바이트열 전체를 합쳐도 끝이 불완전한 경우는 또 다르다. 실제 스트리밍 화면에서는 토큰 ID, 원래 바이트열, 전체 디코더가 낸 문자열을 같은 시점에 비교하면 세 경우를 나눌 수 있다.

**검산** 문장 전체의 Whisper ID는 `[19041,1517,4744,1155,101,13858,28386,9770,241,20813]`이다. 1155 뒤에서 두 조각으로 자른 뒤 각각 읽는 경우와 전체를 한 번에 읽는 경우를 비교한다. CTC의 반복 축약을 이 배열에도 임의로 적용하면 왜 잘못인지, 반대로 CTC 프레임 경로에서 반복을 모두 보존하면 왜 잘못인지 한 문장씩 적는다.
