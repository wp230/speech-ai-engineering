# 8장 한 프레임에서 두 모음의 점수를 어떻게 계산할까?

7장에서 얻은 행렬의 열 하나에는 시각 하나의 Mel 대역 값이 들어 있다. 이제 이 열을 보고 ‘아’와 ‘이’ 중 어느 쪽을 지지하는지 점수를 내고 싶다. 먼저 대역 두 개만 남겨 손으로 확인하자. 아래의 두 값은 설명을 위해 만든 정규화 특징이며, 가중치도 임의로 정했다.

| 입력 특징 | 모음 A에 주는 가중치 | 모음 B에 주는 가중치 |
|---|---:|---:|
| 낮은 대역 | 2 | −1 |
| 높은 대역 | −1 | 2 |

입력이 $(3,1)$이면 A의 점수는 $3\times2+1\times(-1)=5$, B의 점수는 $3\times(-1)+1\times2=-1$이다. 반대로 높은 대역이 강한 $(1,3)$을 넣으면 답도 뒤집힌다. 두 합은 같은 입력에 서로 다른 열을 곱해 더한 값이다. 이 계산을 한 줄로 쓰면 $z=xW+b$다. 편향 $b$는 모든 입력에 공통으로 더하는 클래스별 상수다. [D2L의 미니배치 선형변환과 softmax](https://d2l.ai/chapter_linear-classification/softmax-regression.html)

```{.python .input}
import numpy as np

frames = np.array([[3., 1.], [1., 3.], [2., 2.]])
weights = np.array([[2., -1.], [-1., 2.]])
bias = np.zeros(2)
scores = frames @ weights + bias
np.testing.assert_allclose(scores, [[5, -1], [-1, 5], [2, 2]])
print(scores)
```

## 어느 축이 시간을 뜻하는가?

7장 행렬은 대역이 행이고 프레임이 열이었다. 위 코드에서는 **한 행이 한 프레임**이고 각 열은 입력 특징이다. 7장의 결과가 $(24,T)$이면 전치해서 $(T,24)$로 바꾼 후 $(24,2)$ 가중치를 곱한다. 결과의 첫 번째 축은 여전히 시간이다. 세 프레임에서 점수가 여섯 개 나온 이유를 축의 이름으로 설명해 보자.

## 동점에서 드러나는 한계

마지막 입력에서는 두 대역이 같아 두 점수가 각각 2다. 가장 큰 점수의 위치만 반환하는 프로그램은 동점에서도 한 클래스를 출력할 수 있다. 그 결과만 저장하면 모델이 두 가능성을 어떻게 평가했는지 사라진다. 학습할 때는 두 점수를 함께 유지한다.

**연습** B의 편향을 1만큼 올리고 세 입력의 점수를 예측하자. 이전에 동점이었던 프레임의 판정은 어떻게 달라지는가? 다음 장에서는 사람이 정했던 숫자 하나를 오답에서 얻은 정보로 바꾼다.

## 직선을 그려서 판정 경계 찾기

첫 대역 값을 $u$, 두 번째를 $v$라고 쓰자. 위 표에서 A와 B의 점수 차는 $(2u-v)-(-u+2v)=3(u-v)$다. 종이에 가로축을 $u$, 세로축을 $v$로 놓고 두 점수가 같은 점을 표시하면 $u=v$인 직선이 남는다. 이 선을 따라서는 점수가 함께 변해도 승자가 바뀌지 않는다. 예컨대 $(2,2)$와 $(5,5)$의 점수는 각각 $(2,2)$와 $(5,5)$인데 둘 다 동점이다. 편향을 더하면 선은 어떻게 움직일까? B에만 1을 더하면 점수 차는 $3(u-v)-1$이 된다. 이제 A가 이기려면 첫 대역이 둘째 대역보다 1/3 넘게 커야 한다.

여기서 '대역이 크다'는 말은 7장의 어떤 값을 가져왔는지에 따라 뜻이 달라진다. 에너지, 로그 에너지, 훈련 평균을 뺀 로그 에너지는 수치 범위가 다르다. 입력을 바꾸고 가중치만 그대로 쓰면 판정 경계의 물리적 의미도 달라진다. 아래에서는 입력의 첫 특징에만 10을 곱한다. 기존 모델을 같은 좌표에 다시 표현하려면 가중치의 어느 부분을 10으로 나눠야 할까?

```{.python .input}
units = np.array([10., 1.])
rescaled = frames * units
restored = rescaled @ (weights / units[:, None]) + bias
np.testing.assert_allclose(restored, scores)
print("first frame", rescaled[0], "scores", restored[0])
```

첫 프레임은 $(30,1)$이지만 점수는 여전히 $(5,-1)$이다. 가중치 행렬에서 첫 특징을 받는 행 전체를 조정했기 때문이다. 10장의 학습 예에서는 이 계산을 사람이 고쳐 쓰는 대신, 학습 녹음에 사용한 평균과 표준편차를 기억했다가 시험 녹음에도 그대로 적용한다.

## 길이가 다른 두 발화를 한 번에 읽기

길이가 각각 세 프레임, 한 프레임인 녹음 두 개를 같은 배열에 넣어 보자. 짧은 녹음 뒤의 두 자리를 0으로 채우면 배열 크기는 $(2,3,2)$가 된다. 축 순서는 발화, 시간, 특징이다. 마지막 차원에 같은 가중치를 곱하면 각 발화의 각 시각에서 같은 연산을 수행한다. 문제는 짧은 발화의 여백도 결과에 숫자로 남는다는 것이다.

```{.python .input}
batch = np.stack([frames, np.vstack([frames[0], np.zeros((2, 2))])])
lengths = np.array([3, 1])
valid = np.arange(3)[None, :] < lengths[:, None]
per_frame = batch @ weights + np.array([0., 1.])
valid_mean = (per_frame * valid[:, :, None]).sum(axis=1) / lengths[:, None]
np.testing.assert_allclose(per_frame[1, 1], [0., 1.])
np.testing.assert_allclose(valid_mean[1], [5., 0.])
print("including padding", per_frame[1].mean(axis=0), "valid", valid_mean[1])
```

짧은 발화의 실제 프레임은 $(5,0)$을 출력한다. 여백 두 칸에서는 입력이 0이어도 편향 때문에 $(0,1)$이 나온다. 세 칸을 무심코 평균하면 약 $(1.67,0.67)$이다. 다른 발화와 묶어 저장했다는 이유만으로 같은 녹음의 평균이 변한 셈이다. 기록된 길이로 유효한 칸을 고르는 마스크는 11장에서 참고해도 되는 시간 위치를 고를 때 다시 쓰인다.

## 한 직선으로 풀 수 없는 발화 과제 만들기

두 대역을 쓴다는 것이 언제나 하나의 직선으로 충분하다는 뜻일까? 낮은 대역과 높은 대역을 관측해 각각 약하면 0, 강하면 1로 적는다고 하자. 여기서는 어느 한 대역만 두드러진 프레임을 골라 다시 듣고 싶다. 둘 다 조용한 경우와 둘 다 강한 경우는 고르지 않는다. 이 규칙은 우리가 만든 검색 조건이다. 특정 모음의 음향학적 정의라고 가정하지 않는다.

| 낮은 대역 $u$ | 높은 대역 $v$ | 다시 들을 프레임인가? |
|---:|---:|---|
| 0 | 0 | 아니오 |
| 1 | 0 | 예 |
| 0 | 1 | 예 |
| 1 | 1 | 아니오 |

정사각형 종이의 꼭짓점 네 곳에 표의 점을 표시해 보자. ‘예’인 두 점을 동그라미, ‘아니오’인 두 점을 네모로 그리면 각각 대각선에 놓인다. 한 직선의 양쪽에 두 종류가 나뉘도록 자를 수 있을까? 이것을 식으로도 확인할 수 있다. 점수 $s=w_1u+w_2v+b$가 양수이면 선택, 0 이하이면 제외라고 두자. 원점이 제외되려면 $b\le0$이다. 두 양성점에서 $w_1+b>0$이고 $w_2+b>0$이므로 합은 $w_1+w_2+2b>0$이다. 여기서 0 이하인 $b$를 빼면 $w_1+w_2+b>0$이 된다. 마지막 점 $(1,1)$을 제외하려던 조건과 모순이다. 학습 데이터를 더 오래 반복해도 이 구조의 점수 하나로 네 조건을 동시에 만족시킬 수 없다.

### 중간에 무엇을 계산해야 하는가?

낮은 대역이 높은 대역보다 큰 정도를 $h_1=\max(0,u-v)$로, 반대 방향을 $h_2=\max(0,v-u)$로 계산한다. 두 수의 합은 $|u-v|$다. 이 합이 0.5를 넘으면 다시 듣기로 정한다. 여기서는 은닉층의 두 값이 각각 무엇을 측정하는지 직접 설명할 수 있다. 일반적인 음성 모델에서는 이 자리에 놓이는 가중치들을 여러 발화의 손실을 줄이는 방향으로 학습한다. [D2L의 은닉층과 ReLU 설명](https://d2l.ai/chapter_multilayer-perceptrons/mlp.html)

```{.python .input}
corners = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
contrast_weights = np.array([[1., -1.], [-1., 1.]])
differences = corners @ contrast_weights
positive_parts = np.maximum(differences, 0.)
listen_score = positive_parts.sum(axis=1) - .5
np.testing.assert_array_equal(listen_score > 0, [False, True, True, False])
np.testing.assert_allclose(differences.sum(axis=1), 0.)
for point, hidden, decision in zip(corners, positive_parts, listen_score > 0):
    print(point.astype(int).tolist(), hidden.tolist(), bool(decision))
```

중간에서 음수를 그대로 둔 채 두 열을 더하면 모든 점에서 0이다. ReLU의 음수 절단을 거쳤을 때에만 한쪽 방향의 차이가 다른 쪽의 음수에 의해 상쇄되지 않는다. 두 선형층만 연달아 놓아도 될 것 같지만 $(xW_1+b_1)W_2+b_2=x(W_1W_2)+(b_1W_2+b_2)$이므로 하나의 아핀 변환으로 묶인다. **층 수를 하나 더 적는 것**과 중간에 실제 비선형 연산을 넣는 것의 차이가 이 네 줄에서 드러난다.

**입력을 바꿔 검산하기** $(0.2,0.8)$은 차이 0.6으로 선택되고 $(0.3,0.7)$은 차이 0.4로 제외될 것이다. 두 점을 코드에 추가해 확인한다. 두 대역을 같은 양만큼 높이면 차이는 유지되지만, 한 대역의 단위만 바꾸면 앞의 0.5라는 문턱이 다른 의미를 갖는다. 이 때문에 다음 장에서 가중치가 학습된 값을 설명하려면 학습 시 입력의 단위부터 보존해야 한다.

## 스피커가 한 말을 마이크에서 빼려면

발화 보조 앱이 “국물이 뜨거워요”를 스피커로 읽어 준다. 옆에 놓인 마이크에도 그 소리가 들어온다. 사용자가 바로 말을 이어 가면 입력에는 사용자의 소리와 장치가 조금 전 낸 소리가 섞인다. 7장의 배경 말소리와 달리 **장치에 보낸 재생 신호**는 프로그램이 가지고 있을 수 있다. 이 정보를 이용해 마이크에 되돌아온 성분을 추정하는 것이 음향 반향 제거(AEC)의 출발점이다. [Speex 매뉴얼의 Echo Cancellation과 재생 기준 신호](https://www.speex.org/docs/manual/speex-manual/node7.html)

재생 표본을 $r[n]$, 사용자가 낸 소리를 $s[n]$, 마이크 입력을 $m[n]$이라 하자. 방과 스피커 경로를 짧은 선형 필터로 근사하면 $m[n]=s[n]+\sum_{k=0}^{K-1}h_k r[n-k]$다. 5장에서는 계수 $h$를 알고 결과를 계산했다. 이번에는 재생 신호와 마이크 신호에서 계수를 거꾸로 구하고 싶다. 앞에서 대역 두 개를 모아 선형 점수를 냈던 식이 이번에는 이전 시각의 표본들을 모아 에코 표본 하나를 예측하는 식이 된다.

### 한 행이 어떤 표본을 보는가?

계수가 세 개라면 2번 시각의 행은 $[r[2],r[1],r[0]]$이고, 3번 시각의 행은 $[r[3],r[2],r[1]]$이다. $r=[1,2,0,-1]$이고 시작 전은 0이라면 1번 행은 $[2,1,0]$이다. 가중치가 $[0,0.6,0]$일 때 1번의 예측은 0.6이다. 0번 가중치가 0이라서 같은 시각의 재생 표본 2는 이 출력에 기여하지 않는다. 지연 순서를 뒤집으면 여전히 행렬 곱이 실행되지만 다른 물리적 경로를 얻게 된다.

```{.python .input}
def playback_history(reference, taps):
    padded = np.pad(reference, (taps - 1, 0))
    chronological = np.lib.stride_tricks.sliding_window_view(padded, taps)
    return chronological[:, ::-1]

example_history = playback_history(np.array([1., 2., 0., -1.]), 3)
np.testing.assert_array_equal(example_history[1], [2., 1., 0.])
print(example_history)
```

사용자가 잠시 말하지 않는 교정 구간에서는 $s[n]=0$인 조건을 만들 수 있다. 각 행을 모은 행렬 $R$에 계수 후보 $w$를 곱한다. 관측한 마이크 벡터 $m$과 예측 $Rw$의 차가 작아지도록 $\sum_n(m[n]-(Rw)[n])^2$를 최소화한다. 이것이 최소제곱 문제다. `lstsq`의 첫 출력이 계수이며 세 번째 출력인 계수행렬의 랭크는 **서로 구분할 수 있는 독립적인 방향이 몇 개인지** 알려 준다. [NumPy lstsq의 해와 랭크 반환값](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html)

```{.python .input}
echo_rng = np.random.default_rng(51)
taps = 8
true_path = np.zeros(taps)
true_path[[3, 7]] = [.6, -.2]
calibration_audio = echo_rng.normal(0, .1, 640)
design = playback_history(calibration_audio, taps)
mic_alone = design @ true_path
estimated, _, rank, _ = np.linalg.lstsq(design, mic_alone, rcond=None)
assert rank == taps
np.testing.assert_allclose(estimated, true_path, atol=1e-12)
print("estimated path", estimated.round(3))
```

새 재생 신호를 만들어 방금 맞춘 계수를 시험하자. 새로운 구간에서는 사용자가 동시에 말하는 상황을 흉내 내려고 별도의 240 Hz 신호를 더한다. 평가는 교정에 사용하지 않은 재생 표본으로 한다. 신호를 합친 사람이므로 우리가 보존하려는 근거리 성분의 정답을 안다. 잔차의 RMS가 작기만 하면 좋은 필터라고 판정했다면, 모든 입력을 0으로 보내는 장치도 통과했을 것이다. 그래서 잔차가 **사용자 성분과 일치하는지** 확인한다.

```{.python .input}
next_playback = echo_rng.normal(0, .1, 800)
new_design = playback_history(next_playback, taps)
near_tone = .04 * np.sin(2 * np.pi * 240 * np.arange(800) / 8000)
mic_together = new_design @ true_path + near_tone
cleaned = mic_together - new_design @ estimated
np.testing.assert_allclose(cleaned, near_tone, atol=1e-12)
wrong_timing = playback_history(np.r_[0., next_playback[:-1]], taps)
after_slip = mic_together - wrong_timing @ estimated
print("one sample slip RMS error", np.sqrt(np.mean((after_slip-near_tone)**2)))
```

### 교정 파일을 바꾸면 계수가 달라지는 이유

교정 내내 스피커가 같은 상수 값만 냈다고 가정해 보자. 처음 시작하는 경계가 지난 뒤의 모든 행은 똑같다. 어느 한 지연의 계수를 0.1 늘리고 다른 지연의 계수를 0.1 줄여도 예측은 그대로다. 최적화가 끝나고 숫자 여덟 개를 받았다는 사실만으로 진짜 경로를 유일하게 알아낸 것은 아니다.

```{.python .input}
constant_design = playback_history(np.ones(100), taps)[taps-1:]
constant_mic = constant_design @ true_path
ambiguous, _, low_rank, _ = np.linalg.lstsq(constant_design, constant_mic, rcond=None)
assert low_rank == 1
np.testing.assert_allclose(constant_design @ ambiguous, constant_mic)
assert not np.allclose(new_design @ ambiguous, new_design @ true_path)
```

방향을 하나만 구별할 수 있는 교정 자료에서는 계수 합 0.4를 맞출 수 있지만 지연 세 표본과 일곱 표본에 각각 얼마가 속하는지는 정할 수 없다. 교정 자료의 오차가 거의 0인데도 새 재생 신호에서 틀릴 수 있는 구체적인 사례다. 실제 음향 반향 제거기는 장치 간 지연과 시간축, 스피커의 비선형 왜곡, 사용자가 동시에 말하는 구간, 경로가 변하는 상황을 다뤄야 한다. 여기서 확인한 범위는 같은 시계로 만든 짧은 선형 경로의 계산과 실패 조건까지다.

**검산** 테스트 중에 실제 경로의 지연을 한 표본 바꾸거나 재생 기준의 시작을 한 표본 미뤄 보자. 어느 변경이 예측과 마이크의 시간 정렬을 깨뜨리는지 그림으로 그린다. 25장에서 구현한 서버가 합성 출력의 문자열만 알고 실제 재생 표본과 시각을 받지 못했다면 위 식의 어느 입력을 준비할 수 없는지도 설명해 보자.

## 선형층 하나를 8비트 눈금에 옮기면 승자가 바뀔까?

휴대전화에 넣으려고 가중치를 정수 눈금에 저장한 뒤 되읽기로 했다. 가중치 표 전체에서 가장 큰 절댓값을 127로 나눈 수를 눈금 간격 $s$로 둔다. 각 값을 $s$로 나누어 가장 가까운 정수에 놓고, 계산할 때 다시 $s$를 곱한다. 모델이 출력하는 후보 순서가 이 작은 오차를 견딜 수 있을까?

세 입력 특징과 세 출력 후보를 가진 다음 층을 생각해 보자. 테스트 프레임에서는 첫째와 둘째 대역만 활성화되어 $x=(1,1,0)$이다. 첫 출력은 0.49 두 개를 더해 0.98이다. 둘째는 $0.51+0.10=0.61$, 셋째는 0이어서 첫 후보가 이긴다. 행렬의 오른쪽 아래에 있는 127은 이 입력에서 0과 곱해진다.

$$W=\begin{bmatrix}0.49&0.49&0\\0.51&0.10&0\\0&0&127\end{bmatrix}.$$

행렬 전체에 눈금 하나를 쓰면 간격이 1이다. 첫 행의 0.49는 둘 다 0으로 내려가고 둘째 행의 0.51은 1이 된다. 원래 이 프레임의 점수에 아무 몫도 보태지 않은 셋째 대역의 큰 가중치가 눈금 간격을 결정했다. 양자화 뒤에는 둘째 후보가 이긴다. 다음 셀에서 행마다 눈금을 따로 잡았을 때의 결과와 비교한다. 이 계산은 정수로 저장했다가 실수 가중치로 복원하는 모형이다. 장치에서 빨라지는지를 측정하는 코드는 27장에서 실행한다.

```{.python .input}
weights = np.array([[.49, .49, 0.], [.51, .10, 0.], [0., 0., 127.]])
frame = np.array([1., 1., 0.])
global_step = abs(weights).max() / 127
row_step = abs(weights).max(axis=1, keepdims=True) / 127

def reconstructed(w, step):
    codes = np.clip(np.rint(w / step), -127, 127).astype(np.int8)
    return codes.astype(float) * step

original = weights @ frame
global_result = reconstructed(weights, global_step) @ frame
row_result = reconstructed(weights, row_step) @ frame
np.testing.assert_allclose(original, [.98, .61, 0])
np.testing.assert_allclose(global_result, [0, 1, 0])
assert [v.argmax() for v in (original, global_result, row_result)] == [0, 1, 0]
print(original, global_result, row_result.round(4))
```

어느 정도 간격이면 첫 후보가 안전하게 이길까? 클리핑이 없으면 가중치 하나의 반올림 오차는 최대 $s/2$다. $j$번째 출력 점수의 오차는 각 가중치 오차에 $x_i$를 곱해 더한 것이므로 절댓값이 $(s/2)\sum_i |x_i|$를 넘지 않는다. 두 후보의 점수 차이는 한쪽이 올라가고 다른 쪽이 내려갈 수 있어서 최대 $s\sum_i|x_i|$까지 변한다. 따라서 원래 1등과 2등의 차이가 이 한계보다 크면 같은 입력에서 둘의 순서를 지킬 수 있다. 이 예에서는 간격이 1이고 절댓값의 합은 2인데 원래 차이는 0.37뿐이다. 순서를 보장할 수 없는 경우 중 실제로 뒤집힌 예다. 한계보다 작다는 사실만으로 매번 뒤집힌다고 예측할 수는 없다.

**연습** 테스트 프레임을 $(1,1,1)$로 바꾸기 전에 어느 후보가 이길지 적어 보자. 이어 셋째 행의 가중치를 127에서 1.27로 바꾸고 첫 프레임으로 다시 평가한다. 저장할 수 있는 정수의 개수는 똑같다. 새 간격에서 0.49와 0.51을 구별할 수 있는지 손으로 계산하고, 같은 모델 크기라도 가중치의 분포와 입력에 따라 전사 결과가 달라질 수 있는 이유를 설명하자.

## 같은 모음에서 숫자를 두 개 더 읽으면 무엇을 구별할 수 있을까?

2장에서 미국 영어 모음의 처음과 끝을 따라갔다. 이제 학습 자료에 있는 각 모음의 대표점 하나를 만들고, 처음 듣는 화자의 점에서 가장 가까운 이름을 고른다. 이 작은 분류기의 질문은 명확하다. **가운데의 두 포먼트가 같은 위치에 놓여 있어도, 서로 다른 방향으로 움직여 그곳에 도달했다면 두 발화를 구별할 수 있을까?** [음성과 기준 측정값](https://github.com/santiagobarreda/hillenbrand_et_al_1995/tree/7fee5b548ad3898b1d0be3755253f1cb33ad083d)

모음 하나의 세 시점을 행, F1과 F2를 열로 놓으면 크기 $(3,2)$인 행렬 $C$가 된다. 가운데 행 $C_1$은 두 개의 위치 값, $C_2-C_0$은 두 개의 변화량이다. 가운데 값만 쓰는 첫 번째 입력은 길이 2다. 두 벡터를 옆으로 이어 붙인 입력은 길이 4다. 세 행을 차례로 펼친 입력은 길이 6이다. 아래 셀로 표 한 줄에서 출발해 입력을 만들어 보자.

```{.python .input}
import numpy as np

formants = np.array([[494, 2128], [442, 2248], [352, 2332]])
middle = formants[1]
change = formants[2] - formants[0]
print(middle, change, np.concatenate([middle, change]))
```

어떤 열의 표준편차가 다른 열의 열 배라면, 같은 표준편차 하나만큼 떨어진 두 점도 Hz 단위의 제곱 거리에서는 100배 다른 기여를 한다. 그래서 **학습 화자**에서 열별 평균과 표준편차를 구하고 모든 자료에 같은 변환을 적용했다. 변환한 학습 자료에서 모음별 평균 벡터 $\mu_c$를 만든다. 평가 벡터 $z$의 판정은 거리 제곱 $\|z-\mu_c\|^2$가 가장 작은 범주 $c$다. 이를 전개하면 $\|z\|^2-2z^T\mu_c+\|\mu_c\|^2$다. 모든 후보가 공유하는 첫 항을 지우면 $2z^T\mu_c-\|\mu_c\|^2$가 가장 큰 범주를 골라도 같다. 이 장에서 배운 선형 점수에 가중치와 편향이 실제로 어떻게 들어가는지 볼 수 있다.

파일명의 화자 번호가 5의 배수인 사람은 평가에만 넣었다. 12개 모음 전체에서 세 지점의 측정값이 모두 있는 녹음만 골랐다. 네 입력 조건 모두 학습 1,345건, 평가 309건이다. 앞에서 네 모음만 골랐던 예보다 후보 수도 시험 목록도 늘었다.

| 입력 | 열 수 | 처음 듣는 화자의 정답 수 |
|---|---:|---:|
| 50% 위치의 F1과 F2 | 2 | 167/309 |
| 80% 값에서 20% 값을 뺀 F1과 F2 | 2 | 141/309 |
| 50% 위치와 양 끝의 변화량 | 4 | 249/309 |
| 20%, 50%, 80%의 F1과 F2를 차례로 펼친 값 | 6 | 207/309 |

더 많은 원 측정값을 준 마지막 행에서 왜 오히려 정답 수가 줄었을까? 길이 6의 벡터에는 길이 4의 벡터를 계산하는 데 필요한 정보가 모두 있다. 하지만 이 분류기는 어느 축을 뺄지 학습하지 않는다. 각 열을 표준화한 뒤 모든 좌표의 제곱 차를 더한다. 서로 비슷한 세 시점의 위치 오차가 같은 방향으로 세 번 들어갈 수 있다. 직접 변화량을 한 축으로 만들면 두 점의 거리를 재는 규칙 자체가 달라진다. 표는 이 분할과 이 거리 규칙에서 나온 결과다.

### 총 정답 수가 감추는 파일

가운데 위치만 쓰다가 변화량을 함께 썼을 때 102건이 오답에서 정답으로, 20건이 정답에서 오답으로 바뀌었다. 양쪽 모두 맞은 것은 147건, 양쪽 모두 틀린 것은 40건이었다. 따라서 정답 수 차이 82는 한 방향으로만 움직인 파일 수가 아니다. `m10ae`는 가운데가 (570, 1,941) Hz이고 양 끝 차이가 (+104, −510) Hz다. 첫 분류기의 ih가 두 번째에서 정답 ae로 바뀌었다. `g10ae`는 (887, 2,566) Hz에서 변화량 (−60, −282) Hz를 추가했을 때 정답 ae가 eh로 바뀌었다.

**연습** 순서를 뒤집어 20%에서 80%를 빼면 모든 변화량의 부호가 바뀐다. 학습과 평가 양쪽을 함께 뒤집고 대표점을 다시 구했을 때 제곱 거리는 어떻게 될까? 반대로 학습 대표점은 그대로 두고 평가 파일만 뒤집으면 어떤 항이 달라질까? 입출력 텐서의 모양은 두 경우에 모두 $(N,4)$다. 모양 검사만으로 좌표 규약의 불일치를 잡기 어려운 이유를 한 파일로 설명해 보자.
