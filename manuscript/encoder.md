# 14장 인코더의 출력은 어디에서 토큰이 될까?

13장의 세 프레임 확률은 편리한 출발점이었지만, 실제 녹음에는 그 확률이 들어 있지 않다. 1초짜리 파형에는 표본 16,000개가 있을 뿐이다. 그 배열이 어디에서 짧아지고 어느 층에서 ‘글자별 점수’라는 의미가 생기는지 실제 모델의 설정을 따라가 보자.

## 16,000개의 표본에서 몇 개의 프레임이 생기는가?

여기서는 Meta가 공개한 영어 음성 인식 모델 Wav2Vec2-Conformer의 상대 위치 표현 버전을 읽는다. 모델마다 입력 표현은 다르다. 이 모델의 첫 합성곱 층은 파형에서 시간 특징을 얻는다. 커널 너비는 10표본, 이동 간격은 5표본이다. 양끝 패딩 없이 첫 커널을 인덱스 0에서 시작해 오른쪽 끝이 입력 안에 있을 때만 이동한다면 길이 $L$인 입력에 들어가는 커널 수는 $1+\lfloor(L-k)/s\rfloor$다. 여기서 $k$는 커널 너비, $s$는 이동 간격이다. [체크포인트의 고정된 설정](https://huggingface.co/facebook/wav2vec2-conformer-rel-pos-large-960h-ft/blob/ca7f36f527f234b3cd4f05ecee30361f971e8e33/config.json)

```{.python .input}
import json
from urllib.request import urlopen

model = "facebook/wav2vec2-conformer-rel-pos-large-960h-ft"
revision = "ca7f36f527f234b3cd4f05ecee30361f971e8e33"
with urlopen(f"https://huggingface.co/{model}/resolve/{revision}/config.json", timeout=30) as response:
    cfg = json.load(response)
length, jump, receptive = 16000, 1, 1
for kernel, stride in zip(cfg["conv_kernel"], cfg["conv_stride"]):
    length = (length-kernel)//stride + 1
    receptive += (kernel-1)*jump
    jump *= stride
    print(kernel, stride, length)
assert (length, jump, receptive) == (49, 320, 400)
print("encoder output", (1, length, cfg["hidden_size"]))
print("CTC logits", (1, length, cfg["vocab_size"]))
```

길이는 3199, 1599, 799, 399, 199, 99, 49가 된다. 마지막 특징의 시작점은 원래 표본 320개씩, 즉 20 ms씩 이동한다. 합성곱 경로를 거슬러 가면 하나가 보는 입력은 400표본, 즉 25 ms다. 뒤따르는 어텐션이 다른 시각의 정보까지 섞으므로 최종 인코더 표현의 문맥을 이 25 ms로 제한해서는 안 된다.

## 특징의 차원과 어휘의 크기

체크포인트의 인코더는 각 시각에 1024개 값으로 된 벡터를 반환한다. 출력층이 1024개 특징을 어휘 크기 32의 점수로 바꾸고, 이제서야 13장의 CTC 경로를 계산할 수 있다. 배치 크기 1에서 두 텐서는 각각 $(1,49,1024)$와 $(1,49,32)$다. 49가 출력 문자열의 글자 수라는 뜻은 아니다. 빈 기호와 반복을 합친 결과는 더 짧을 수 있다. 영어 모델을 고른 이유는 공개 설정에서 축의 변화를 끝까지 확인할 수 있기 때문이다. 한국어 전사는 다음 장에서 한국어 체크포인트로 비교한다.

## RNN-T에서 하나 더 필요한 입력

CTC 출력층은 같은 인코더 상태에서 어휘별 점수를 한 번에 제공한다. RNN-T에서는 이미 내보낸 토큰열을 읽는 예측망의 출력과 현재 음향 표현을 결합망에서 합친다. 그래서 같은 음향 시각에서도 이전에 어떤 글자를 냈는지에 따라 다음 글자의 점수가 달라질 수 있다. 마리음 파인튜닝 저장소의 Nemotron은 이 계열의 cache-aware FastConformer-RNNT 모델이다. 마리음 인계 문서는 세션별 상태를 이어받는 스트리밍 경로를 설명한다. [RNN Transducer 원 논문](https://arxiv.org/abs/1211.3711) [마리음의 스트리밍 엔진 인계 문서](https://github.com/team-agent-5/marieum-asr-ft/blob/ff34d3ccb9a5e397fa4cb59749494b2b13337e6d/docs/engine_handoff.md)

## 한 번의 선형변환은 어느 축을 바꿀까?

49개의 시각 각각에 1024개의 값이 있다. 출력층에서 한 시각의 벡터를 $h_t$, 어휘 크기를 $V$라고 하면 점수는 $z_t=Wh_t+b$다. $W$는 $V\times1024$이고 매 시각에 같은 가중치를 쓴다. 중요한 점은 이 연산이 49개 시각 중 하나를 고르는 일이 아니라는 것이다. 시각 49개 모두에 대해 32개 후보 점수가 생긴다. 그다음에야 특정 디코딩 규칙이 문자열 길이를 결정한다.

차원을 3에서 2로 줄인 예로 이 구분을 확인한다. 첫 두 행은 같은 토큰을, 셋째 행은 빈 기호를 선호하게 만들었다. CTC의 규칙을 적용하면 중복된 앞 두 토큰이 하나로 합쳐진다.

```{.python .input}
import numpy as np

hidden = np.array([[1., 0., 1.], [1., .2, 0.], [0., 1., 0.]])
projection = np.array([[1., 0., 0.], [0., 1., 0.]])
scores = hidden @ projection.T
ids = scores.argmax(axis=1).tolist()
alphabet = ["A", "blank"]
output = [alphabet[i] for t,i in enumerate(ids)
          if (t == 0 or i != ids[t-1]) and alphabet[i] != "blank"]
assert scores.shape == (3, 2) and ids == [0, 0, 1] and output == ["A"]
print(scores, output)
```

1024개 특징 각각에 글자 이름이 붙어 있을 필요는 없다. 무엇이 어휘 점수이고 무엇이 은닉 특징인지는 마지막 차원의 숫자만 보고 정하지 말고, 출력층 가중치와 토큰 사전까지 연결해 확인한다. 위 작은 예에서 어휘 사전의 두 항목을 바꾸면 같은 점수 행렬에서 다른 전사가 나온다. 체크포인트와 토크나이저의 버전을 함께 보관해야 하는 이유다.

## 음향 시각과 출력 위치를 따로 걷는 디코더

RNN-T에서 가로 좌표 $t$를 이미 소비한 음향 프레임 수, 세로 좌표 $u$를 이미 출력한 토큰 수라고 하자. 다음 점수 벡터를 만드는 데에는 음향 인코더의 $h_t$와 이전 출력 토큰을 읽은 예측망의 $g_u$가 모두 들어간다. 결합망이 두 벡터를 받아 어휘와 빈 기호에 점수를 준다. 비어 있는 시작 문맥에서도 첫 음향 프레임을 평가할 수 있도록 시작 상태를 정한다. [Graves의 RNN Transducer 논문](https://arxiv.org/abs/1211.3711)

| 현재 위치에서 선택한 값 | 다음 위치 | 유지되는 정보 |
|---|---|---|
| 빈 기호 | $(t+1,u)$ | 이미 내보낸 토큰열 |
| 어휘 토큰 하나 | $(t,u+1)$ | 현재 음향 프레임 |

예를 들어 첫 프레임에서 ‘가’를 내보낸 뒤 빈 기호를 골랐다고 하자. $(0,0)$에서 $(0,1)$로 이동할 때 예측망은 ‘가’를 읽지만 음향 시각은 여전히 0이다. 여기서 빈 기호가 선택되어야 $(1,1)$에 도달한다. 두 번째 프레임에서 ‘나’와 빈 기호를 차례로 골랐다면 종료 위치는 $(2,2)$이고 전사는 ‘가나’다. CTC의 빈 기호가 프레임마다 하나의 표지를 고른 뒤 사라지는 과정과, RNN-T의 빈 기호가 다음 음향 프레임으로 넘어가는 과정이 여기서 다르게 나타난다.

이 표는 가능한 이동을 그린 것이다. 실제 디코더에서 어느 길을 남길지는 탐색 폭과 구현의 종료 조건에 따라 달라진다. 한 프레임에서 토큰을 연달아 낼 수 있으므로 실시간 엔진에서는 프레임당 출력 수를 어디에서 제한하는지도 확인한다. 서버가 음향 상태를 유지하면서 이전 요청의 출력 토큰 상태만 초기화하면 중간 문맥이 끊길 수 있다. 25장에서 음성을 청크로 나눌 때 연결과 발화의 경계를 따로 선언하는 이유다.

**연습** 입력을 8000표본으로 줄이고 출력 길이를 먼저 손계산하자. RNN-T 경로에서 첫 프레임에 ‘가’와 ‘나’를 전부 낸 다음 남은 프레임에서는 빈 기호만 내는 경로를 그려 본다. 어느 경로가 실제 녹음에 더 맞는지를 이 좌표표만으로 결정할 수 있을까?

## RNN-T 격자에서 ‘가’의 확률을 손으로 구하기

두 음향 프레임을 보고 토큰 ‘가’ 하나를 내는 작업으로 돌아가자. 가로 좌표 $t$는 이미 소비한 프레임 수, 세로 좌표 $u$는 이미 출력한 목표 토큰 수다. 출발점은 $(0,0)$이고 도착점은 $(2,1)$이다. 매번 오른쪽으로 가면 빈 기호를 내고 한 프레임을 소비한다. 위로 가면 다음 목표 토큰을 내고 같은 음향 프레임에 머문다. 마지막 프레임을 소비한 뒤에는 추가 토큰을 낼 수 없다는 종료 규약을 쓴다. [Graves, Sequence Transduction with Recurrent Neural Networks, 2절](https://arxiv.org/abs/1211.3711)

| 좌표 | 빈 기호의 확률 | ‘가’의 확률 |
|---|---:|---:|
| (0, 0) | 0.7 | 0.3 |
| (0, 1) | 0.4 | 0.6 |
| (1, 0) | 0.2 | 0.8 |
| (1, 1) | 0.6 | 0.4 |

같은 프레임 0에서도 토큰을 내기 전과 낸 뒤의 분포가 다르다. $u=1$에서 또 ‘가’를 내면 전사가 ‘가가’가 되므로 그 확률은 목표 ‘가’의 경로 합에 포함되지 않는다. 각 행의 두 확률이 1로 더해진다는 것과 목표에 도달하는 경로의 확률 합이 1이라는 것은 다른 주장이다.

가능한 길을 손으로 두 개 그려 보자. 첫 프레임에서 ‘가’를 내는 길은 위, 오른쪽, 오른쪽이다. 확률은 $0.3\times0.4\times0.6=0.072$다. 첫 프레임을 빈 기호로 지나고 다음 프레임에서 ‘가’를 내는 길은 오른쪽, 위, 오른쪽이며 $0.7\times0.8\times0.6=0.336$이다. ‘가’라는 전사의 확률은 두 경로를 더한 0.408이다.

```{.python .input}
import numpy as np
import matplotlib.pyplot as plt

blank_prob = np.array([[.7, .4], [.2, .6]])
token_prob = 1 - blank_prob
def transducer_table(blanks, next_tokens):
    # 열 u는 이미 출력한 목표 토큰 수다. 마지막 열에서는 더 쓰지 않는다.
    frames, columns = blanks.shape
    alpha = np.zeros((frames + 1, columns))
    alpha[0, 0] = 1.
    for t in range(frames):
        for u in range(columns):
            mass = alpha[t, u]
            alpha[t+1, u] += mass * blanks[t, u]
            if u + 1 < columns:
                alpha[t, u+1] += mass * next_tokens[t, u]
    return alpha

alpha = transducer_table(blank_prob, token_prob)
np.testing.assert_allclose(alpha[-1, -1], .072 + .336)
print("target probability", alpha[-1, -1], "loss", -np.log(alpha[-1, -1]))
fig, ax = plt.subplots(figsize=(6.3, 3))
def transition(start, end, label, offset):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle="->", color="#285474", shrinkA=12, shrinkB=12))
    center = (np.array(start) + np.array(end)) / 2 + offset
    ax.text(*center, label, ha="center", va="center")
for t in range(2):
    for u in range(2):
        transition((t, u), (t+1, u), f"{blank_prob[t,u]:.1f}", [0, .09])
    transition((t, 0), (t, 1), f"{token_prob[t,0]:.1f}", [.11, 0])
ax.scatter([0, 0, 1, 1, 2, 2], [0, 1, 0, 1, 0, 1], color="#285474")
ax.set(xlabel="Frames consumed (t)", ylabel="Tokens emitted (u)",
       xticks=[0, 1, 2], yticks=[0, 1], xlim=(-.2, 2.25), ylim=(-.15, 1.23))
fig.tight_layout()
plt.show()
```

그림에서 $(2,0)$에 도착한 질량도 있다. 두 프레임을 모두 빈 기호로 소비했으므로 이 위치에서 ‘가’를 추가할 수 없다. 따라서 종료 질량을 읽을 때 마지막 **행 전체**가 아니라 지정된 목표 길이의 마지막 **칸**을 고른다. 코드에서 한 시각의 $u$를 작은 값부터 순서대로 도는 이유도 여기 있다. 같은 프레임에서 토큰을 먼저 낸 경로 역시 그 뒤의 빈 기호 이동에 참여해야 한다.

### 같은 글자를 두 번 내는 최소 프레임 수

13장의 CTC에서 ‘가가’를 얻으려면 두 ‘가’ 사이에 빈 기호가 들어간 세 프레임이 필요했다. 위 RNN-T 규약에서는 한 프레임에서도 위, 위, 오른쪽으로 움직일 수 있다. 두 번의 위쪽 움직임은 서로 다른 출력 위치의 토큰 두 개다. CTC의 연속 반복 축약을 여기에도 적용하면 ‘가가’를 ‘가’로 잘못 바꾸게 된다.

```{.python .input}
single_frame = np.array([[.5, .25, .8]])
two_token_table = transducer_table(single_frame, 1 - single_frame)
np.testing.assert_allclose(two_token_table[-1, -1], .5 * .75 * .8)
print("two equal target tokens in one frame", two_token_table[-1, -1])
```

이 계산은 손으로 검산하기 위해 작은 확률을 직접 곱했다. 길이가 긴 실제 손실 구현은 로그 영역의 덧셈과 배치별 길이를 다룬다. 라이브러리 문서에서 RNN-T 점수의 축을 읽을 때에는 배치, 음향 프레임, 목표 길이 더하기 1, 어휘를 차례로 확인하자. 목표를 하나도 쓰지 않은 시작 상태까지 점수가 필요하므로 세 번째 축에 1이 더 붙는다. 디코더가 계산량을 제한하려고 한 프레임당 최대 토큰 수를 두었다면 이론상 가능한 경로 가운데 일부는 실제 탐색에서 잘린다. [torchaudio 2.8의 RNN-T 손실 입력 규약](https://docs.pytorch.org/audio/2.8/generated/torchaudio.functional.rnnt_loss.html)

**검산 문제** 첫 프레임에서 ‘가’를 낼 확률만 0.3에서 0.5로 높이고 같은 행의 빈 기호 확률을 0.5로 줄여 보자. ‘가’의 전체 확률도 반드시 높아질까? 첫 경로는 $0.5\times0.4\times0.6=0.12$, 둘째는 $0.5\times0.8\times0.6=0.24$가 되어 합은 0.36으로 내려간다. 한 위치의 토큰 점수가 올랐다는 사실만으로 전사 전체의 확률을 설명할 수 없음을 확인할 수 있다.

## Conformer에서 합성곱은 어떤 문맥을 더하는가?

11장의 자기 어텐션은 한 시각에서 어느 다른 시각에 얼마나 큰 가중치를 줄지 입력을 보고 정했다. 반면 시간 합성곱은 작은 시간 구간을 같은 계수로 훑는다. 매 시각 같은 방식으로 감지할 만한 짧은 변화와 먼 시각에 있는 문맥을 한 모델 안에서 함께 다루려는 것이 Conformer의 설계다. 원 논문의 블록에는 앞뒤의 피드포워드 부분, 다중 헤드 자기 어텐션, 합성곱 모듈, 잔차 경로와 정규화가 들어간다. 다음 계산에서는 그중 깊이별 시간 합성곱이 입력을 읽는 범위만 떼어 낸다. [Gulati 외, Conformer, 그림 1과 2.2절](https://arxiv.org/abs/2005.08100)

### 네 특징 중 어느 축을 따라 이동하는가?

어느 음성 인코더가 7개 프레임에서 프레임마다 4개 특징을 냈다고 하자. 입력을 시간 행, 특징 열로 적으면 $(7,4)$다. 폭이 3인 **깊이별 합성곱**에서는 한 특징 열에 속한 이웃 세 시각의 값만 그 열의 계수 세 개와 곱해 더한다. 다른 특징 열의 값은 이 연산에서 아직 섞이지 않는다. 이어지는 위치별 선형변환은 반대다. 한 시각의 네 특징은 서로 섞지만 새로운 시간 이웃을 추가하지 않는다. 두 연산으로 ‘언제’와 ‘어느 특징’을 조절하는 방법을 나눌 수 있다.

예를 들어 시각 3, 특징 0에만 값 1이 있는 입력을 만든다. 특징 0에 중심형 커널 $[1,2,4]$를 두고 머신러닝 라이브러리의 교차상관 규약으로 읽으면 2번 출력은 입력 시각 1, 2, 3을 보므로 마지막 계수 4가 나타난다. 3번 출력에는 가운데 계수 2, 4번 출력에는 첫 계수 1이 남는다. 커널을 뒤집어 곱하는 5장의 선형 합성곱 수식을 그대로 손으로 대입하면 1과 4의 위치가 바뀌므로 이 작은 입력으로 방향부터 검산한다.

```{.python .input}
import torch
import torch.nn.functional as F

pulse = torch.zeros(1, 4, 7)  # 배치, 채널, 시간
pulse[0, 0, 3] = 1
kernels = torch.zeros(4, 1, 3)
kernels[0, 0] = torch.tensor([1., 2., 4.])
local = F.conv1d(pulse, kernels, groups=4, padding=1)
torch.testing.assert_close(local[0, 0], torch.tensor([0., 0., 4., 2., 1., 0., 0.]))
assert torch.count_nonzero(local[0, 1:]) == 0
mix = torch.tensor([[1., 0., 0., 0.], [-1., 1., 0., 0.]])
combined = F.conv1d(local, mix[:, :, None])
torch.testing.assert_close(combined[0, 1], -local[0, 0])
print("depthwise and pointwise shapes", tuple(local.shape), tuple(combined.shape))
```

폭 3, 입력과 출력 특징이 모두 4인 일반 시간 합성곱에는 편향을 빼고 $3\times4\times4=48$개 계수가 있다. 깊이별 시간 합성곱 뒤에 4입력 4출력 위치별 변환을 하나 붙이면 각각 $3\times4=12$, $4\times4=16$개다. 이 28개는 단순화한 두 연산의 수다. 원래 Conformer 모듈은 들어오는 위치별 변환과 게이트, 정규화, 활성화 등도 포함하므로 모델 카드의 전체 파라미터 수를 이 곱으로 대신할 수 없다. 또한 두 연산으로 표현할 수 있는 가중치의 조합에는 제약이 있다. 계수가 적다는 이유만으로 임의의 일반 합성곱과 정확히 같은 함수를 낼 수 있다고 가정하지 않는다.

### 가운데 정렬과 실시간 출력 계약

위 첫 실험에서 입력은 3번에서만 울렸는데 2번 출력에 4가 나타났다. 오프라인 모형은 시각 2의 출력을 구할 때 이미 시각 3을 알고 있었다. 실시간으로 시각 2에 곧바로 값을 보내야 한다면 이 입력은 그 순간 도착하지 않았다. 과거만 보는 커널을 만들려면 패딩을 양쪽에 한 칸씩 채우는 대신 왼쪽에 두 칸 둔다. 또는 원래의 중심형 출력을 유지하고 미래 한 프레임이 도착할 때까지 전달을 늦춘다. 어느 쪽을 선택했는지는 학습 규약과 서비스의 지연 예산을 함께 보아야 한다.

```{.python .input}
past_only = F.conv1d(F.pad(pulse, (2, 0)), kernels, groups=4)
torch.testing.assert_close(past_only[0, 0], torch.tensor([0., 0., 0., 4., 2., 1., 0.]))
torch.testing.assert_close(past_only[..., 1:], local[..., :-1])
```

이 작은 예에서 중심형 결과를 한 프레임 늦춰 읽으면 양쪽에서 같은 시각 범위를 본 위치들은 일치한다. 문장 끝에서는 아직 한 시각이 모자라므로 종료 시 패딩 규칙을 정해야 한다. 실제 FastConformer의 기다림을 추정하려면 이 한 층뿐 아니라 입력 서브샘플링, 여러 층의 문맥, 어텐션 마스크와 청크 정책을 확인해야 한다. 다음 장에서 청크 길이 320 ms와 첫 글자 지연을 서로 다른 값으로 읽게 되는 이유다.

## 인코더 출력을 한번 저장해 두면 어느 계산까지 같을까?

짧은 녹음 한 건으로 디코더를 여러 번 학습하려고 한다. 매번 WAV부터 같은 경로를 지나야 할까? 음성 특징을 $x$, 인코더를 $E$, 디코더를 $D$라고 쓰면 손실을 계산하는 경로는 $x \rightarrow E(x) \rightarrow D(E(x)) \rightarrow L$이다. 저장할 후보는 가운데의 $h=E(x)$다. 인코더의 가중치와 입력이 고정되고 실행이 결정적이라면 매회 같은 $h$를 얻는다. 디코더 가중치에 대한 손실의 기울기는 현재의 디코더와 입력 $h$, 목표 토큰에 의해 정해진다. 이제 이 예상이 실제 구현에서도 맞는지 확인하자. [Transformers의 Whisper 입력과 인코더 출력](https://huggingface.co/docs/transformers/model_doc/whisper)

10장의 영어 숫자 자료에서 같은 사람이 ‘zero’를 말한 첫 번째 녹음을 골랐다. 16 kHz로 변환하면 10,296표본, 약 0.644초다. 실습의 Whisper tiny 전처리기는 이를 패딩하고 80행 3,000열의 특징을 만든다. 인코더 출력은 배치 차원을 포함해 $(1,1500,384)$다. 1,500은 녹음 속 음절 수일까? 이 설정에서는 패딩된 특징의 시간축을 인코더가 줄인 길이다. 한 토큰 다음에 또 어떤 토큰을 낼지는 이 행렬을 받은 디코더가 계산한다. [영어 숫자 녹음 원자료](https://github.com/Jakobovski/free-spoken-digit-dataset)

```sh
uv run --locked --group asr python tools/verify_encoder_cache.py fsdd.zip
```

프로그램은 두 경로에 같은 목표 토큰을 준다. 첫 경로는 특징에서 새로 시작하고, 두 번째 경로는 첫 실행에서 저장한 인코더 출력에서 시작한다. 각 경로의 역전파 전에 이전 기울기를 지운다. 마지막 디코더 블록의 각 파라미터에서 두 기울기를 뺀 뒤 절댓값이 가장 큰 원소를 보고한다. 두 경로가 같은 양을 최소화하고 있는지 확인하기 위해 손실과 기울기를 각각 대조한다.

| 비교한 조건 | 처음부터 계산한 손실 | 저장한 출력으로 계산한 손실 | 기울기 차이의 최대 절댓값 |
|---|---:|---:|---:|
| 같은 녹음, 업데이트 전 | 0.991914 | 0.991914 | 0 |
| 같은 녹음, 마지막 디코더 블록 한 번 업데이트 | 0.148668 | 0.148668 | 0 |
| 업데이트 후, 새 입력 가운데 3분의 1을 무음 처리 | 1.097218 | 0.148668 | 0.913827 |

둘째 행에서 가중치가 바뀌었는데 저장값은 여전히 쓸 수 있었다. 바뀐 블록이 저장 지점 **뒤**에 있기 때문이다. 셋째 행에서는 3,432번 이상 6,864번 미만 표본을 0으로 바꿨다. 파일의 길이도 정답 단어도 그대로다. 원래 녹음의 저장값을 쓰는 경로는 바뀐 소리를 한 번도 보지 못했고 둘째 행의 손실을 다시 냈다. 하나의 파일 이름으로 원음과 증강본을 모두 가리키면 학습 코드는 끝까지 실행되면서도 다른 실험이 된다.

**어디에 경계를 둘까?** 프런트엔드의 Mel 설정을 바꾸는 경우, 인코더 일부를 미세 조정하는 경우, 목표 단어의 철자를 고치는 경우를 그려 보자. 각 변경이 $h$를 만드는 계산에 포함되는지 표시한다. 인코더의 기울기가 필요한 학습에서는 저장된 상수를 읽는 경로에서 그 기울기를 복원할 수 없다. 디코더만 학습할 때에는 인코더 실행만 기울기 기록 밖에 두고 디코더 손실에는 역전파를 남겨야 한다. [PyTorch의 no_grad](https://docs.pytorch.org/docs/stable/generated/torch.no_grad.html)
