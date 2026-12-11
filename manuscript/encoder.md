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

**연습** 입력을 8000표본으로 줄이고 출력 길이를 먼저 손계산하자. 한 프레임을 건너뛰고 다음 프레임으로 갈 때와 토큰 하나를 새로 내보낼 때, RNN-T가 각각 어떤 상태를 바꿔야 하는지도 그려 보자.
