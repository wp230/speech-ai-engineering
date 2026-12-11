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
