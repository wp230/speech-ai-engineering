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

## 같은 기울기에서 학습률만 바꾸면

8장에서는 어느 스피커 표본이 마이크에 얼마만큼 되들어오는지 최소제곱으로 구했다. 이번에는 그 문제를 가중치 하나로 줄여, 왜 단순히 손실이 작아지는 방향을 안다고 학습이 끝나지 않는지 확인하자. 실제 경로가 입력을 0.6배로 만든다고 가정한다. 재생 표본 $r_i$에 대해 관측값은 $m_i=0.6r_i$다. 후보 $w$로 예측한 $wr_i$와 관측값의 차를 제곱한 뒤 평균낸다.

$$L(w)=\frac{1}{2N}\sum_i(wr_i-m_i)^2
=\frac{q}{2}(w-0.6)^2,\qquad q=\frac{1}{N}\sum_i r_i^2.$$

앞에 $1/2$를 둔 것은 미분할 때 지수 2와 상쇄되게 하기 위해서다. $q$는 입력의 평균제곱이고, 이번에는 $[-1,1,-1,1]$을 넣어 $q=1$로 만든다. 미분하면 $q(w-0.6)$이다. 현재 $w=0$이면 기울기가 −0.6이므로 가중치를 양의 방향으로 움직여야 한다. 그러나 0.1을 움직일지 2를 움직일지는 기울기 부호만으로 정해지지 않는다. [D2L의 경사 하강법과 학습률](https://d2l.ai/chapter_optimization/gd.html)

학습률을 $\eta$로 두고 기울기를 한 번 빼면 새 오차는 다음과 같다.

$$w_{t+1}-0.6=(1-\eta q)(w_t-0.6).$$

이 식에는 다음 단계를 예측하는 데 필요한 숫자가 하나 있다. 배율 $1-\eta q$가 0과 1 사이이면 매번 같은 쪽에서 목표에 가까워진다. −1과 0 사이이면 목표를 넘나들면서 오차의 크기가 줄어든다. −1이면 거리는 그대로이고, −1보다 작으면 방향을 바꿀 때마다 더 멀어진다. $q=1$인 다음 실험에서 각 줄의 네 숫자를 실행 전에 종이에 적어 보자.

```{.python .input}
calibration = torch.tensor([-1., 1., -1., 1.], dtype=torch.float64)

def learn_gain(playback, learning_rate, steps):
    observed = 0.6 * playback
    weight = torch.zeros((), dtype=playback.dtype, requires_grad=True)
    history = [weight.item()]
    for _ in range(steps):
        objective = ((weight * playback - observed)**2).mean() / 2
        grad, = torch.autograd.grad(objective, weight)
        weight = (weight - learning_rate * grad).detach().requires_grad_()
        history.append(weight.item())
    return history

for eta in (.5, 1., 1.5, 2., 2.5):
    track = learn_gain(calibration, eta, 3)
    predicted = [0.6 - 0.6 * (1 - eta)**step for step in range(4)]
    torch.testing.assert_close(torch.tensor(track), torch.tensor(predicted))
    print(eta, [round(value, 3) for value in track])
```

학습률 1은 이 특별한 문제에서 한 번에 0.6에 도달한다. 1.5는 첫 시도에 0.9로 넘어가지만 다음에는 0.45, 그다음에는 0.675로 가까워진다. 2에서는 0과 1.2를 오가므로 첫 업데이트 뒤 손실이 전혀 줄지 않는다. 2.5에서는 1.5, −0.75, 2.625로 멀어진다. 코드가 오류를 내지 않고 숫자를 계속 출력하더라도 학습 과정은 실패할 수 있다.

### 입력 단위가 학습률에 끼치는 영향

재생 표본과 마이크 관측값을 둘 다 10배로 기록했다고 하자. 정답 경로의 계수는 여전히 0.6이다. 하지만 $q$는 1에서 100으로 커지고 곡선은 더 가팔라진다. 같은 초기 위치에서 처음 보게 되는 기울기는 −0.6에서 −60으로 바뀐다. 입력 단위가 변했는데 학습률 1을 고집하면 첫 업데이트는 60이 된다. 반대로 학습률을 0.01로 조정하면 첫 결과가 다시 0.6이다.

```{.python .input}
large_units = 10 * calibration
unchanged_step = learn_gain(large_units, 1.0, 1)[-1]
adjusted_step = learn_gain(large_units, .01, 1)[-1]
assert abs(unchanged_step - 60) < 1e-10
assert abs(adjusted_step - .6) < 1e-10
print("same gain, changed units", unchanged_step, adjusted_step)
```

이것은 모든 신경망에 맞는 학습률 공식을 찾은 결과가 아니다. 잡음이 없고, 학습하는 계수가 하나이고, 같은 자료 전체로 제곱 손실을 계산하는 경우의 닫힌 식이다. 대신 파인튜닝 손실이 갑자기 커졌을 때 점검할 구체적인 관찰을 제공한다. 로더가 표본을 정규화하는 위치, 미니배치에서 취한 합과 평균, 첫 배치의 기울기 크기를 기록해야 같은 학습률이 실제로 같은 크기의 업데이트였는지 알 수 있다.

**실험 노트** $q=4$인 입력에서 진동하면서도 수렴하는 학습률 하나와 발산하는 학습률 하나를 먼저 고른다. 손실 이력만 보았을 때에는 최적점을 넘나들고 있는지 알기 어렵다. 같은 표에 $w_t$, 손실, 다음 기울기 부호를 함께 적어 자기가 예상한 방향까지 확인하자.

## 두 후보의 점수 차이가 실제 문장의 갈림길이 될 때

8장의 선형층에서는 손으로 만든 가중치의 반올림이 1등을 바꿨다. 실제 음성 인식기에서도 *어디에서 처음 다른 토큰을 골랐는지* 기록할 수 있다. 4장에서 같은 낭독을 저장한 두 파일을 27장의 선형층 INT8 Whisper에 넣었다. 샘플링을 끄고 탐색 폭을 1로 고정했다. 두 입력 모두 첫 생성 단계에서 ID 12261을 골랐다. 이 토큰을 고정된 토크나이저로 되읽으면 앞에 공백이 하나 있는 ‘하나’다. 다음 표는 **둘째 단계**에서 처리된 생성 점수 상위 두 개다. 이 시점까지 디코더가 출력한 글자는 두 실행에서 같다. [입력별 단계 점수](https://github.com/wp230/speech-ai-engineering/blob/main/experiments/precision-asr.json)

| 입력 | ID 1098 ‘는’ 점수 | ID 11 쉼표 점수 | ‘는’에서 쉼표를 뺀 차이 |
|---|---:|---:|---:|
| 원본 부동소수점 WAV | −17.931 | −18.313 | +0.382 |
| 같은 원음의 PCM16 사본 | −20.581 | −20.191 | −0.390 |

두 점수 모두 음수여도 더 큰 쪽을 고를 수 있다. 원본에서는 −17.931이 더 커서 ‘하나는’이 되고, 사본에서는 −20.191이 더 커서 ‘하나,’가 된다. 여기서 수십 개의 층 가운데 어떤 층이 원인인지를 알아낸 것은 아니다. 이 관찰로 특정할 수 있는 위치는 생성된 ID가 처음 갈라진 디코더의 출력 단계다.

앞에서 사용한 softmax를 사용하면 점수 차이에 확률비라는 뜻도 붙는다. 후보 A와 B의 확률비는 정규화 분모가 상쇄되어 $p_A/p_B=\exp(z_A-z_B)$다. 원본에서 ‘는’과 쉼표의 비는 약 1.47, 사본에서는 약 0.68이다. ‘는’의 절대 확률로 계산하려면 나머지 어휘의 점수도 필요하다. 상위 두 값만 갖고 1.47을 ‘147%의 정확도’로 해석하면 다른 양을 비교하는 셈이다.

```{.python .input}
import math

float_difference = -17.93085 - (-18.31305)
pcm_difference = -20.58095 - (-20.19087)
print(round(math.exp(float_difference), 2), round(math.exp(pcm_difference), 2))
assert float_difference > 0 > pcm_difference
```

셋째 단계부터는 음향 입력도 다르고 디코더가 조건으로 받는 직전 토큰도 다르다. 따라서 둘째 단계의 비교처럼 ‘같은 이전 문자에서 두 점수가 바뀌었다’고 계속 설명할 수 없다. 원본은 10개의 반환 토큰 뒤에 종료 기호를 골랐다. 사본의 128번째 선택은 쉼표였고 생성 한도에 닿았다. 단계 수와 문자 수, 종료 기호가 빠진 반환 배열의 길이를 구분해야 같은 실험을 다시 읽을 수 있다. [Transformers 4.53.3의 Whisper 출력 형식](https://huggingface.co/docs/transformers/v4.53.3/en/model_doc/whisper)

**재현** 27장의 두 파일에서 INT8 측정 명령에 `--trace`를 추가한다. 시간 측정이 끝난 뒤 같은 입력으로 한 번 더 생성해 각 단계의 상위 두 ID와 점수를 저장한다. 0번과 1번 행에서 각각 첫 후보를 읽어 보자. 점수 추적에서 복원한 문자열이 시간 측정 때 얻은 문자열과 같은지도 프로그램이 확인한다. 단계별 출력을 저장한 실행은 지연 중앙값의 다섯 회에 넣지 않는다.

## 열 몇 개만 저장했는데 왜 우열이 뒤집힐까?

CTC 모델은 매 프레임에서 어휘 전체에 점수를 주지만 ‘고’와 ‘골’만 보고 싶은 독자에게 1,205열은 많다. 계산을 끝낸 뒤 저장 공간을 줄이는 방법과 계산 자체의 분모를 줄이는 방법은 결과가 다르다. 이 차이는 한 프레임짜리 예로 손으로 확인할 수 있다.

세 기호 A, B, 빈 기호의 확률을 0.50, 0.30, 0.20으로 둔다. A와 빈 기호만 남겨 원래의 0.50, 0.20을 파일에 쓰면 합이 0.70이다. 나머지 0.30의 행방을 알고 있으므로 계산 오류가 아니다. 여기서 두 값을 0.70으로 나누면 A는 약 0.714가 된다. ‘A 또는 빈 기호를 냈다고 이미 안다’는 조건이 새로 붙은 셈이다. B를 채점할 때는 B와 빈 기호만 남겨 0.50으로 나누면 B의 조건부 몫은 0.60이다. 이제 서로 다른 분모로 구한 두 수가 화면에 놓였다.

한 프레임에 대해 하나의 공통 기호 집합을 고르고 그 확률의 합을 $Z_t$라고 하자. 남은 열을 모두 $Z_t$로 나누면 매 허용 경로의 확률이 $1/Z_t$배가 된다. 모든 경로는 각 프레임에서 정확히 기호 하나를 선택한다. 따라서 여러 프레임의 경로 확률에 생긴 공통 배수는 $\prod_t 1/Z_t$다. 로그를 취하면 모든 전사 점수에 같은 양 $-\sum_t\log Z_t$가 더해진다. **공통 열 집합으로 모든 후보를 계산한 경우**에는 후보의 순위가 유지되지만 각 후보 자체의 확률은 이미 달라졌다.

13장의 공개 녹음에서 이 차이를 검산할 수 있다. 84프레임에 걸쳐 같은 13열을 저장했다. 이 열들만 행별로 재정규화하면 모든 후보의 로그 점수에 약 1.66575가 더해진다. 이번에는 후보마다 그 후보에 필요한 열과 빈 기호만 골라 다시 정규화해 보자. ‘집에 사고국물 끓리는’의 점수는 −0.20798, ‘집에 사골국물 끓리는’은 −0.20760이 된다. 소수 넷째 자리의 차이지만 원래의 −2.43151 대 −2.72577과 **승자가 반대**다. 어느 경우에도 모델을 다시 학습하지 않았다. 바뀐 분모가 실험을 바꿨다.

다음 코드는 저장소 루트에서 실행한다. 로그 확률을 다시 지수화하는 것은 이미 정규화한 열이 전체 행의 확률 중 얼마를 담고 있는지 확인하기 위한 것이다. 실제 채점에는 원래 로그 확률을 그대로 쓴다.

```python
import json
from pathlib import Path
import numpy as np

trace = json.loads(Path("experiments/seoul-ctc.json").read_text(encoding="utf-8"))
logp = np.array(trace["log_probs"])
retained_mass = np.exp(logp).sum(axis=1)
print(round(retained_mass.min(), 5), round(-np.log(retained_mass).sum(), 5))
for candidate in trace["candidates"][:2]:
    ids = set(candidate["ids"]) | {trace["blank_id"]}
    columns = [trace["ids"].index(i) for i in sorted(ids)]
    log_mass = np.log(np.exp(logp[:, columns]).sum(axis=1))
    print(candidate["text"], round(-log_mass.sum(), 5))
```

**검산** 가장 적게 남은 행의 확률 합은 약 0.49404다. 이 행에서 13열 밖에 남은 확률은 약 0.50596이다. 저장되지 않은 기호 하나가 그만큼의 확률을 받았는지, 많은 기호가 나누어 가졌는지는 이 파일만으로는 알 수 없다. 특정 후보의 점수를 다시 낼 때와 새 후보를 자유롭게 탐색할 때에 요구되는 저장 정보가 다른 이유다.

## 손실이 줄어드는 동안 검증 오류가 그대로일 때

16장의 작은 Whisper 실험에서 화자 한 명의 영어 숫자 단어 15개로 마지막 디코더 블록을 학습한다. 첫 번째 학습 회차 뒤 등록 녹음의 평균 손실은 0.000970이고 네 번째 뒤에는 0.000110이다. 두 값은 모두 0에 가까워 보이지만 실제로 학습 대상은 정답 문자열의 **다음 토큰**이다. 단어 ‘two’ 하나가 몇 번의 예측을 만들었는지부터 세어 보자.

실습이 쓰는 토크나이저의 영문 전사 설정에서 공백을 앞에 붙인 ‘ two’는 시작 기호를 포함해 여섯 개의 ID다. 시작 기호는 디코더에 처음 주고, 나머지 다섯 개를 한 칸씩 예측하는 정답으로 쓴다. 영어, 전사 과제, 타임스탬프 생략을 지정하는 세 토큰, 숫자 단어 토큰, 끝 토큰의 순서다. 어휘 다섯 개의 단어가 각각 한 토큰이므로 이 실험에서는 모든 등록 녹음의 정답 길이가 같다. 다른 철자나 언어에서는 같은 단어 수라도 길이가 달라진다. [Whisper 모델과 디코더 입력 규약](https://huggingface.co/docs/transformers/v4.53.3/model_doc/whisper)

| 예측할 것 | 디코더가 이미 받은 토큰의 마지막 | 정답 ID |
|---|---|---:|
| 언어 | 시작 | 50259 |
| 과제 | 영어 | 50359 |
| 시간 표지 설정 | 전사 | 50363 |
| 실제 단어 | 시간 표지 생략 | 732 |
| 끝 | two | 50257 |

훈련에서는 각 위치까지의 **정답 접두사**를 디코더에 준다. 이렇게 다음 토큰에 매긴 확률을 $p_1,\ldots,p_5$라고 하면 녹음 한 개의 평균 손실은 $L=-\sum_i\log(p_i)/5$다. 언어와 과제 토큰까지 합친 평균이므로 이 손실만 읽고 ‘two’ 자체에 몇 퍼센트의 확률을 주었다고 역산할 수 없다. 예를 들어 네 위치의 확률이 1에 가깝다면 다섯째 위치 하나가 손실 대부분을 차지할 수 있다.

로그를 되돌리면 $\exp(-L)$은 다섯 확률의 기하평균이다. 모든 등록 파일의 정답 길이가 같은 이번 경우에는 녹음별 손실을 평균낸 뒤 지수를 취해 75개 정답 위치의 기하평균을 구할 수 있다. 첫 업데이트 직전의 등록 손실 1.15007은 약 0.317, 한 회 학습 후의 0.000970은 약 0.9990에 대응한다. 둘 다 **이미 들려준 등록 자료와 그 정답 접두사**에 대한 수치다. 자유롭게 생성한 전사의 문자 단위 정확도로 바꾸어 쓰면 질문과 분모가 둘 다 달라진다.

```{.python .input}
from math import exp, log

correct = [.99, .99, .99, .4, .99]
mean_loss = -sum(log(p) for p in correct) / len(correct)
print("mean loss", round(mean_loss, 4), "geometric mean", round(exp(-mean_loss), 4))
assert exp(-mean_loss) > .4
```

숫자 토큰 한 곳에서 경쟁 단어 하나가 0.3을 받고 나머지 항들은 각기 0.3 미만이라면 정답의 0.4가 일등이다. 정답에 주는 확률을 0.6까지 올려도 그 위치의 최상위 토큰은 여전히 같다. 그래서 부드럽게 변하는 손실과 정수인 편집 횟수가 서로 다른 속도로 움직인다. 16장의 실측에서도 개발 파일 열 개의 편집 수가 첫 회차 뒤 0이 된 뒤, 등록 손실은 더 내려갔지만 개발 오류는 더 줄 여지가 없었다.

**검산** 긴 문장 한 개의 정답 토큰이 50개이고 짧은 문장의 정답 토큰이 5개라고 하자. 각 문장의 평균 손실이 각각 0.2와 1이면 문장에 같은 가중치를 줄 때의 평균은 0.6이다. 두 문장의 모든 토큰에 같은 가중치를 주면 얼마인가? 실습 코드가 어떤 평균을 기록했는지 보고할 때는 평균의 단위와 패딩을 손실에서 제외하는 방식까지 적어야 한다.
