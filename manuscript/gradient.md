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
