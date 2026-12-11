# 11장 한 프레임에 앞뒤 소리를 어떻게 반영할까?

세 프레임의 특징이 차례로 $(1,0), (0,1), (1,0)$이라고 하자. 첫 프레임과 셋째 프레임은 똑같이 생겼다. 문장 전체를 받은 모델은 처음 위치의 표현을 만들 때 마지막 위치까지 참고할 수 있다. 지금 막 첫 프레임을 받은 시스템이라면 사용할 수 있는 정보가 달라진다.

## 한 행을 손으로 읽기

프레임 행렬을 $X$라고 놓고 이 예제에서는 질의 $Q$, 키 $K$, 값 $V$가 모두 $X$와 같다고 두자. 보통 이 셋은 학습된 서로 다른 선형변환에서 나온다. $QK^T$의 첫 행은 $[1,0,1]$이다. 열은 ‘어느 위치를 참고할 것인가’를 가리킨다. 각 점수를 키 차원의 제곱근으로 나누고 행별 softmax를 취하면 양수이고 합이 1인 가중치를 얻는다. 이 가중치로 값들을 더한 것이 출력이다. [D2L의 scaled dot-product attention](https://d2l.ai/chapter_attention/attention-scoring.html)

```{.python .input}
import torch

x = torch.tensor([[1., 0.], [0., 1.], [1., 0.]])
score = x @ x.T / x.shape[1]**0.5
full = score.softmax(dim=-1)
future = torch.ones_like(score, dtype=torch.bool).triu(diagonal=1)
causal = score.masked_fill(future, -float("inf")).softmax(dim=-1)
torch.testing.assert_close(causal[0], torch.tensor([1., 0., 0.]))
torch.testing.assert_close(causal[-1], full[-1])
print("full", full @ x, "causal", causal @ x, sep="\n")
```

첫 행의 미래 두 위치를 지우면 첫 출력은 정확히 $(1,0)$이다. 마지막 행에서는 미래가 없어 두 방식의 결과가 같다. 마스크는 어떤 값이 사라졌는지만 바꾸지 않는다. 남은 위치의 가중치 합이 다시 1이 되므로 그 비율도 바뀐다. softmax를 먼저 구한 뒤 미래 위치를 단순히 0으로 치환해 보면 차이가 드러난다.

**연습** 두 번째 값 벡터만 두 배로 바꾸되 $Q$와 $K$는 그대로 둔다. 첫 출력이 달라지는 경우를 마스크 유무에 따라 예측하자. 이 실험은 25장에서 스트리밍 모델의 미래 문맥을 제한할 때 다시 사용한다.

## 두 종류의 마스크를 분리해 보기

8장의 짧은 녹음을 세 프레임짜리 배열에 담았을 때 뒤의 두 칸은 여백이었다. 스트리밍에서 가리는 미래 프레임과 달리, 여백에는 앞으로 기다려도 소리가 도착하지 않는다. 첫 마스크는 이미 받은 소리 중 지금 시각에서 볼 수 있는 범위를 제한하고, 두 번째 마스크는 해당 녹음에 실제로 들어 있던 프레임 수를 표시한다. 훈련할 때 두 조건을 모두 쓸 수 있다. [D2L의 attention scoring과 masking](https://d2l.ai/chapter_attention/attention-scoring.html)

키가 세 개이고 그중 두 번째가 마지막 실제 소리라고 하자. 마지막 여백의 값 벡터를 $(100,100)$으로 바꿔 본다. 제대로 가려져 있다면 유효한 출력은 바뀌지 않아야 한다. 여백도 배열 모양을 맞추기 위해 입력으로 주어진다. 그 자리를 숫자 0으로 채웠다는 사실만으로는 softmax가 그 위치에 확률을 배분하는 일을 막을 수 없다.

```{.python .input}
valid_keys = torch.tensor([True, True, False])
allowed = (~future) & valid_keys[None, :]
attention = score.masked_fill(~allowed, -torch.inf).softmax(dim=-1)
changed_values = x.clone()
changed_values[2] = 100.
valid_queries = slice(0, 2)
torch.testing.assert_close((attention @ x)[valid_queries],
                           (attention @ changed_values)[valid_queries])
torch.testing.assert_close(attention[:2].sum(dim=1), torch.ones(2))
print(attention[:2])
```

유효한 질의만 두 줄을 읽는다. 첫 줄에는 1, 0, 0이 남는다. 둘째 줄에서는 이미 받은 두 프레임 사이에 가중치가 나뉜다. 세 번째 질의 자체는 이 녹음에 존재하지 않으므로 결과의 평균이나 손실에 포함하지 않는다. 입력이 완전히 빈 녹음이면 모든 키가 가려져 softmax의 분모에 기여할 값이 없다. 이 경우를 녹음 단계에서 따로 처리하거나 빈 입력 처리 규약을 정해야 한다.

## 음성의 시간축과 문자의 시간축

지금까지는 한 음성 행렬로 질의와 키를 모두 만들어 가중치가 $T\times T$였다. 텍스트를 한 글자씩 생성하는 모델에서는 질문하는 쪽의 길이가 다를 수 있다. 세 음성 프레임을 기억하고 두 문자 위치에서 각각 어느 프레임을 참고할지 묻는다면 가중치는 $2\times3$이다. 행마다 합이 1이지만 열마다 합이 1일 필요는 없다. 두 글자가 모두 같은 음성 프레임을 강하게 참고할 수도 있다.

```{.python .input}
queries = torch.tensor([[1., 0.], [1., 0.]])
cross = (queries @ x.T / x.shape[1]**.5).softmax(dim=1)
assert cross.shape == (2, 3)
torch.testing.assert_close(cross.sum(dim=1), torch.ones(2))
torch.testing.assert_close(cross[0], cross[1])
print("column sums", cross.sum(dim=0))
```

두 질의가 같아서 두 행도 같다. 이 행렬에서 문자별로 가장 큰 칸 하나를 고르면 우연히 같은 위치가 선택될 수 있다. 행렬만으로 음소의 시작과 끝을 읽기 어려운 이유다. 13장의 CTC는 같은 정렬 질문에 시간 순서와 축약 규칙을 넣어 다르게 답한다.

## 합성기가 ‘two’를 읽을 때 어느 입력 토큰에 가중치를 줄까?

음성 인식에서 디코더의 질문은 “다음 글자를 만들 때 어떤 소리를 참조할까?”였다. 음성 합성에서는 반대로 “다음 소리 특징을 만들 때 입력 글자 중 어디를 참조할까?”라고 물을 수 있다. 23장의 SpeechT5 예제로 두 축을 실제로 보자. 입력 텍스트는 영어 단어 `two`다. 토크나이저는 어절 시작 표지, t, w, o, 종료 표지의 다섯 토큰을 만들었다. 시작 표지는 입력에 가청 침묵이 한 구간 들어 있다는 뜻이 아니다. [SpeechT5 모델 설명](https://huggingface.co/docs/transformers/v4.53.3/model_doc/speecht5)

디코더는 한 단계마다 Mel 프레임을 두 개씩 예측했다. 이 실행은 아홉 단계에서 끝났다. 교차 어텐션 배열의 축은 층 6개, 층마다 헤드 12개, 디코더 단계 9개, 입력 토큰 5개였다. 맨 뒤 다섯 칸은 같은 단계에서 한 헤드가 입력 위치에 나눠 준 가중치다. 입력이 처음부터 주어져 있으므로 텍스트의 마지막 위치도 먼저 볼 수 있다. 23장에서 생성 길이를 바꾸면 이 배열의 어느 축부터 달라질지 미리 예상해 보자.

![SpeechT5가 two를 합성한 실행에서 마지막 디코더 층의 교차 어텐션. 두 패널은 같은 입력에 대한 서로 다른 헤드다.](figures/tts-attention.png)

그림은 아래에서 위로 읽는다. 가로축은 텍스트 위치이고 세로축은 한 번에 두 음향 프레임을 내는 디코더 단계다. 두 패널은 같은 0–1 색 눈금을 쓴다. 첫 단계에서 0번 헤드는 w 위치에 약 0.575를, 1번 헤드는 t 위치에 약 0.946을 준다. 어느 그림 하나를 골라 첫소리가 w 또는 t였다고 적어도 될까? 한 헤드는 가중치를 자기 값 벡터들에 적용한다. 다른 헤드의 출력과 결합되고 남은 층과 보코더를 지난 뒤에야 실제 파형이 만들어진다. 게다가 텍스트 t, w, o는 이 단어의 세 음소와 일대일 대응하는 기호가 아니다.

| 마지막 층의 헤드 | 디코더 단계 | 어절 시작 | t | w | o | 종료 |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 5 | 0.002 | 0.213 | 0.548 | 0.230 | 0.007 |
| 1 | 5 | 0.007 | 0.171 | 0.378 | 0.392 | 0.052 |
| 0 | 8 | 0.001 | 0.000 | 0.001 | 0.015 | 0.983 |
| 1 | 8 | 0.002 | 0.000 | 0.000 | 0.019 | 0.979 |

표는 소수 셋째 자리에서 반올림했다. 0.000으로 보이는 칸에도 작은 양수가 있을 수 있다. 다섯째 단계에 두 헤드는 다르게 분포하고, 여덟째에는 둘 다 종료 토큰의 표현을 강하게 참조한다. 그렇지만 여덟째 단계가 끝난 뒤에도 디코더는 한 번 더 실행된다. **입력의 마지막 토큰에 주의를 주는 일과 출력 생성을 멈추는 일**에 서로 다른 연산이 쓰인다는 사실을 23장의 종료 점수에서 확인한다. [측정한 단계별 가중치](https://github.com/wp230/speech-ai-engineering/blob/main/experiments/speecht5-stop.json)

**연습** 그림에서 헤드의 최댓값만 남기면 다섯째 단계의 1번 헤드는 o를 가리킨다. w와 o의 가중치 차이는 약 0.014다. 한 칸의 승자를 음소 경계라고 해석할 때 이 차이를 잃게 된다. 다시 표를 가리고, ‘모델 안에서 실제 읽은 값’과 ‘원음에서 사람이 확인해야 할 경계’를 나눠 설명해 보자.

## 네트워크 패킷이 끊기면 기억도 끊길까?

온라인 받아쓰기에서 서버는 앞부분을 처리한 뒤 뒷부분을 받는다. 앞부분을 기억하는 방법 하나는 새 프레임이 올 때마다 같은 갱신식을 적용해 상태 벡터 하나를 다음 시각으로 넘기는 것이다. 순환 신경망에서는 이전 상태와 새 입력에 가중치를 곱하고 합쳐 새 상태를 만든다. 가장 작은 실험으로 비선형 함수를 생략한 상태 하나를 써 보자. 첫 상태는 0이고 $h_t=0.5h_{t-1}+x_t$다. [D2L의 순환 신경망과 은닉 상태](https://d2l.ai/chapter_recurrent-neural-networks/rnn.html)

첫 프레임에만 1이 들어오고 다음 세 프레임이 0이면 상태는 1, 0.5, 0.25, 0.125가 된다. 마지막 값에서 출발해 거슬러 보면 첫 입력의 기여가 그동안 세 번 반으로 줄었다. 이번에는 처음 두 프레임이 첫 패킷, 뒤의 두 프레임이 둘째 패킷으로 왔다고 하자. 둘째 패킷 시작에서 상태를 0으로 초기화한 경우와 0.5를 넘겨준 경우의 마지막 출력부터 예상해 보자.

```{.python .input}
def read_chunk(chunk, initial, retain):
    history = []
    state = initial
    for frame in chunk:
        state = retain * state + frame
        history.append(state)
    return torch.stack(history), state

pulse = torch.tensor([1., 0., 0., 0.], requires_grad=True)
whole, last = read_chunk(pulse, 0., 0.5)
front, memory = read_chunk(pulse[:2], 0., 0.5)
back, _ = read_chunk(pulse[2:], memory, 0.5)
reset_back, _ = read_chunk(pulse[2:], 0., 0.5)
torch.testing.assert_close(torch.cat((front, back)), whole)
torch.testing.assert_close(reset_back, torch.zeros(2))
last.backward()
torch.testing.assert_close(pulse.grad, torch.tensor([.125, .25, .5, 1.]))
print("states", whole.detach().tolist(), "sensitivity", pulse.grad.tolist())
```

출력에서 가장 오래된 입력의 기울기는 0.125, 마지막 입력의 기울기는 1이다. 같은 계수를 서른 번 거치면 $0.5^{30}$이다. 단순한 반복 곱셈 하나만으로도 오래된 프레임이 출력과 학습 신호에 미치는 영향이 작아질 수 있다. 반대로 계수를 1보다 크게 고정하면 거듭 곱하는 동안 커질 수 있다. 이 실험의 수치가 모든 순환망의 실제 기울기는 아니다. 어떤 연산이 반복된 효과인지 확인하기 위해 가중치 하나만 남겨 두었다.

### 언제 잊을지 정하는 값

LSTM의 셀 상태에는 옛값을 얼마나 보존할지 정하는 망각 게이트와 새 후보를 얼마나 넣을지 정하는 입력 게이트가 있다. 한 좌표에서 셀 상태는 $c_t=f_t c_{t-1}+i_t g_t$로 갱신된다. $f_t$가 1에 가깝고 새 정보가 거의 들어오지 않는 동안에는 이전 값이 여러 시각에 걸쳐 남을 수 있다. 실제 LSTM에서는 게이트를 입력과 이전 은닉 상태에서 학습하고, 별도의 출력 게이트를 거쳐 외부에 보일 상태도 정한다. [D2L의 LSTM 셀과 게이트 계산](https://d2l.ai/chapter_recurrent-modern/lstm.html)

앞의 예에서 $c_1=1$을 썼다고 하자. 뒤 세 시각에 들어오는 새 값이 0일 때 망각 게이트가 매번 0.5이면 마지막 셀은 0.125이고, 매번 0.99이면 약 0.9703이다. 두 경우 모두 들어온 패킷 수는 두 개다. 패킷 개수가 기억 길이를 결정한다면 이 차이를 설명할 수 없다. 25장에서 새 연결이나 새 발화를 시작할 때 어떤 상태를 보존하고 어떤 상태를 초기화하는지 명시하는 이유다.

| 시간 문맥을 쓰는 방법 | 다음 조각을 받을 때 보존할 정보의 예 | 이 장의 검산 |
|---|---|---|
| 한 방향 순환 갱신 | 직전 은닉 상태, LSTM에서는 셀 상태도 포함 | 이어서 처리한 출력이 전체 입력을 한 번에 읽은 출력과 같은가 |
| 인과적 자기 어텐션 | 이미 허용된 위치의 키와 값, 위치 정보 | 같은 문맥 범위에서 미래 프레임만 바꿨을 때 앞 출력이 유지되는가 |
| 양방향 문맥 | 뒤쪽 실제 입력 또는 모델이 정한 미래 문맥 | 필요한 미래가 오기 전에 낸 중간 전사와 최종 전사가 언제 달라지는가 |

**검산 문제** 첫 패킷 끝에서 `memory.detach()`를 다음 패킷에 넘겨 보자. 상태의 숫자는 같으므로 순방향 출력은 유지된다. 그러나 마지막 상태에서 첫 패킷의 입력으로 돌아가는 미분 경로는 끊긴다. 수치가 바뀌는 ‘초기화’와 학습 경로만 끊는 ‘분리’를 구분해서 표에 적어 보자.

## 앞 프레임을 다시 계산하지 않고 같은 출력을 낼 수 있을까?

인과적 어텐션에서는 첫 두 프레임을 처리한 뒤 셋째 프레임이 와도 앞 두 출력은 변하지 않아야 한다. 셋째 출력에는 여전히 앞 두 위치의 키와 값이 필요하다. 그렇다면 첫 두 입력을 다시 모델에 넣는 대신 **그때 계산해 둔 키와 값**을 읽을 수 있을까? 이 저장 공간을 키 및 값 캐시(KV cache)라고 한다. 보관할 값과 마스크가 같을 때에만 한 번에 읽은 결과와 수치가 일치한다. [Transformers의 캐시와 위치 설명](https://huggingface.co/docs/transformers/v4.53.0/cache_explanation)

한 프레임씩 받는다고 해서 무조건 과거를 한 칸만 보아야 하는 것은 아니다. 예를 들어 세 번째 프레임이 질의일 때 키 0, 1, 2를 모두 참조하도록 학습했다면 캐시도 그 세 위치를 제공해야 한다. 반대로 묶음 두 개를 한꺼번에 받았다고 해서 그 묶음 안에서 뒤의 입력까지 모두 허용하면 처음 의도한 인과성이 사라진다. 다음 코드에서는 청크 시작이 전체 녹음의 몇 번째 위치인지 유지해 한 묶음 안에서도 각 질의에 별도의 마스크를 만든다.

```{.python .input}
def cached_context(chunks, width):
    old_keys = torch.empty((0, width))
    old_values = torch.empty((0, width))
    outputs = []
    for block in chunks:
        if not len(block):
            continue
        start = len(old_keys)
        # 이 실험에서는 앞 절과 같은 항등 투영을 사용한다.
        keys = torch.cat((old_keys, block))
        values = torch.cat((old_values, block))
        query_position = start + torch.arange(len(block))
        key_position = torch.arange(len(keys))
        can_read = key_position[None, :] <= query_position[:, None]
        local_scores = block @ keys.T / width**.5
        weights = local_scores.masked_fill(~can_read, -torch.inf).softmax(dim=1)
        outputs.append(weights @ values)
        old_keys, old_values = keys, values
    return torch.cat(outputs) if outputs else old_values

sequence = torch.tensor([[1., 0.], [0., 1.], [1., 1.], [-1., 0.], [0., 2.]])
all_scores = sequence @ sequence.T / 2**.5
blocked = torch.ones_like(all_scores, dtype=torch.bool).triu(diagonal=1)
offline = all_scores.masked_fill(blocked, -torch.inf).softmax(dim=1) @ sequence
for cuts in [(1, 2, 3, 4), (2,), (1, 4), ()]:
    pieces = torch.tensor_split(sequence, cuts)
    streamed = cached_context(pieces, 2)
    torch.testing.assert_close(streamed, offline)
print("final context", offline[-1].tolist())
```

셋째 질의는 첫 청크의 길이가 2여도 자기 앞의 두 위치를 볼 수 있다. 만약 `query_position`에서 `start`를 빼 버리면 두 번째 청크의 첫 질의는 자기를 다시 0번으로 간주한다. 이때 캐시에 과거 프레임들을 올바르게 보관하고도 그중 첫 위치 이외를 가린다. 모델이 단어 중간에서 청크를 넘길 때 갑자기 앞 문맥을 잃는 사례를 재현하려면 입력 분할과 위치 번호를 함께 기록하는 편이 좋다.

### 줄어드는 계산과 남는 계산

길이가 5인 녹음을 한 프레임씩 받아 매번 과거 프레임까지 전체 정사각형 점수 행렬을 다시 계산하면 이번 단순 구현이 만드는 점수 칸 수는 $1^2+2^2+3^2+4^2+5^2=55$다. 캐시를 쓰면 매 시각 새 질의에 대해 $1+2+3+4+5=15$칸을 계산한다. 15칸은 마지막 프레임만의 비용이 아니라 다섯 번을 모두 합한 것이다. 캐시를 두어도 새 질의가 모든 과거 키를 보는 한 마지막 시각의 점수는 여전히 5칸이다. 최적화된 커널의 실제 연산 횟수나 GPU 시간은 이 장난감 행렬의 칸 수와 다를 수 있다.

한 층에서 한 헤드가 시간당 차원 2의 키와 값만 보관한다면 프레임이 5개 쌓였을 때 저장한 실수는 $5\times2\times2=20$개다. 길이가 1,000이 되면 똑같은 조건에서 4,000개다. 같은 시각에 사용자가 여럿이면 각 사용자의 캐시가 따로 필요하다. 다른 사람의 캐시와 잘못 연결했을 때 모델은 형식상 올바른 행렬을 받을 수 있으므로 텐서 크기 검사만으로는 고장을 찾지 못한다.

**연결 두 개를 시험하는 방법** A와 B에 서로 다른 첫 프레임을 보낸 뒤 두 연결 모두에 같은 마지막 프레임을 보낸다. 각자의 전체 녹음을 한 번에 계산한 값을 기준으로 저장하고, A와 B의 패킷을 번갈아 보냈을 때 마지막 출력이 각각 자기 기준과 일치하는지 확인한다. 이미 닫은 연결의 캐시를 비운 뒤 새 연결의 첫 출력을 비교하는 시험도 필요하다. 15장의 마리음 FastConformer 호출은 실제로 여러 종류의 인코더 상태와 이전 가설을 넘긴다. 이 셀의 두 배열은 비교 원리를 확인하기 위한 최소 구성이다.
