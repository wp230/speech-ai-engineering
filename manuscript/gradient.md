# 9장 틀린 예측 한 번이 가중치를 어떻게 바꿀까?

두 모음의 점수가 모두 0이고 정답은 두 번째 모음이라고 하자. 두 값의 차이가 없으므로 두 클래스의 softmax 확률은 각각 0.5다. 정답을 잘 설명하는 방향으로 가중치를 움직이려면 ‘틀렸다’라는 표시보다 더 많은 정보가 필요하다. 출력이 어느 방향으로 얼마나 변하면 손실이 줄어드는지를 구해 보자.

## 숫자 하나로 시작하는 미분

한 특징값을 2, 조정할 가중치를 $w$라 하자. 첫 클래스의 점수는 $2w$, 두 번째 점수는 0이다. 첫 점수를 높이면 정답인 두 번째 클래스의 확률이 낮아진다. 손실을 정답 확률의 음의 로그로 잡으면 $L(w)=\log(1+\exp(2w))$가 된다. $w=0$에서 손실은 약 0.693이고 기울기는 양수 1이다. 경사하강법으로 손실을 줄이려면 $w$를 **줄여야** 한다. [PyTorch CrossEntropyLoss의 클래스 인덱스 입력 정의](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)

```{.python .input}
import math
import torch
import torch.nn.functional as F

def loss(weight):
    logits = torch.stack((2 * weight, weight.new_zeros(()))).reshape(1, 2)
    return F.cross_entropy(logits, torch.tensor([1]))

w = torch.tensor(0., dtype=torch.float64, requires_grad=True)
before = loss(w)
before.backward()
eps = 1e-5
numeric = (loss(w.detach() + eps) - loss(w.detach() - eps)) / (2 * eps)
assert math.isclose(numeric.item(), w.grad.item(), abs_tol=1e-8)
assert math.isclose(w.grad.item(), 1.)
after = loss(w.detach() - 0.1 * w.grad)
assert after < before
print(f"{before.item():.6f} -> {after.item():.6f}, gradient={numeric.item():.6f}")
```

유한차분은 양쪽 이웃에서 함숫값을 다시 구하고 그 차이를 간격으로 나눈 것이다. 자동미분은 같은 식을 구성하는 연산을 따라 기울기를 전파한다. 이 작은 입력에서는 두 방법의 답을 비교할 수 있다. 수많은 가중치를 가진 모델에서 모든 가중치를 하나씩 흔들어 비교하는 데는 그만큼 많은 실행이 필요하다.

**연습** 정답 인덱스를 0으로 바꾼다. 같은 두 점수로 시작하므로 첫 손실은 같아야 한다. 예상한 기울기의 부호와 새 업데이트 방향을 적고 단언문을 바꿔 확인하자. 한 예제에서 손실이 줄었다는 관찰을 처음 듣는 화자의 정확도로 해석할 수 없는 이유도 적어 보자.

## 한 프레임에서 두 점수로 미분을 이어 가기

8장의 출력 두 개를 $z_0,z_1$이라고 쓰자. 정답이 1일 때 손실은 $L=\log(\exp z_0+\exp z_1)-z_1$이다. 첫 항을 $z_0$으로 미분하면 분모의 합에서 첫 지수가 차지하는 비율 $p_0$가 나온다. $z_1$으로 미분하면 $p_1$에서 정답 항의 미분 1을 빼야 한다. 그러므로 점수가 둘 다 0인 예에서는 두 기울기가 $(0.5,-0.5)$다. 두 점수에서 같은 수를 빼거나 더해도 확률이 같은 까닭에 기울기의 합은 0이다.

입력이 2이고 첫 점수가 $2w$였으므로 그 경로의 기울기는 $0.5\times2=1$이다. 이를 역전파라고 부르는 이유가 보인다. 마지막 손실에서 두 점수로 돌아온 뒤, 각 점수를 만든 곱셈에서 그 입력값을 다시 곱했다. 여러 프레임이 한 가중치를 공유할 때는 각 경로로 돌아온 기울기를 더한다. 손실을 프레임 수로 나눴다면 기울기도 그 수로 나뉜다.

```{.python .input}
features = torch.tensor([[2.], [1.]], dtype=torch.float64)
target = torch.tensor([1, 0])
weights = torch.zeros((1, 2), dtype=features.dtype, requires_grad=True)
scores = features @ weights
mean_loss = F.cross_entropy(scores, target)
mean_loss.backward()

probs = scores.detach().softmax(dim=1)
labels = F.one_hot(target, num_classes=2)
manual = features.T @ (probs - labels) / len(target)
torch.testing.assert_close(manual, weights.grad)
torch.testing.assert_close(manual, torch.tensor([[.25, -.25]], dtype=features.dtype))
```

첫 프레임이 첫 열에 보내는 값은 $2\times0.5=1$이다. 두 번째 프레임의 정답은 0이므로 같은 열에 $1\times(-0.5)=-0.5$를 보낸다. 합은 0.5이고 평균은 0.25다. 따라서 한 예제를 맞히려는 힘과 다른 예제를 맞히려는 힘이 같은 가중치에서 일부 상쇄될 수 있다.

## 큰 점수에서도 손실을 구하려면

점수 $(1000,1001)$의 두 지수를 그대로 계산하면 보통의 부동소수점 수가 담을 수 있는 범위를 넘는다. softmax의 분자와 분모에 같은 양수를 곱해도 그 비는 보존된다. 두 점수의 최댓값 1001을 먼저 빼면 $(-1,0)$이 되어 계산할 수 있다. 정답이 뒤쪽일 때 손실은 약 0.3133이다. PyTorch의 교차 엔트로피 함수에는 이렇게 계산한 확률을 다시 넣을 필요 없이 원래 점수를 전달한다. [D2L의 소프트맥스와 로그 우도](https://d2l.ai/chapter_linear-classification/softmax-regression.html)

```{.python .input}
large = torch.tensor([[1000., 1001.]], dtype=torch.float64)
shifted = large - large.max(dim=1, keepdim=True).values
expected = torch.log(shifted.exp().sum(dim=1)) - shifted[:, 1]
actual = F.cross_entropy(large, torch.tensor([1]))
torch.testing.assert_close(expected[0], actual)
print("stable loss", round(actual.item(), 4))
```

**결과 해석** 모든 클래스에 공통인 상수를 더해도 손실과 판정은 그대로다. 반면 두 점수 모두에 10을 곱하면 순위는 유지되지만 정답에 부여한 확률은 달라진다. 두 변환을 위 코드에 적용해 어느 쪽에서 손실이 변하는지 확인해 보자. 16장에서 읽을 문자 오류율도 최종 전사가 같으면 변하지 않으므로, 학습 손실과 오류율이 매번 함께 움직일 이유는 없다.
