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
