# 12장 단어 분류기를 문장 받아쓰기에 그대로 쓸 수 있을까?

10장의 모델은 입력 전체에 대해 세 점수를 냈다. 사람이 ‘하나 둘’을 한 호흡에 말했다면 무엇을 반환해야 할까? 이름표 하나를 고르는 방식에는 ‘하나’ 뒤에 ‘둘’이 왔다는 사실을 표현할 자리가 없다. 문장 인식은 입력 길이도 출력 길이도 녹음마다 달라지고, 어느 프레임이 어느 토큰에 속하는지도 대개 기록되어 있지 않다.

## 같은 소리에 붙은 두 후보

받아쓰기 후보를 비교하는 작은 장난감 디코더를 만들자. 후보 A가 음성에 잘 맞고 후보 B가 주어진 문맥에서 더 자주 쓰인다고 가정한다. 음향 로그 점수에 언어 로그 점수와 가중치의 곱을 더한다. 아래 점수는 비교 원리를 설명하려고 정한 값이다. 로그 점수는 클수록 유리하다.

| 후보 | 음향 로그 점수 | 언어 로그 점수 |
|---|---:|---:|
| A | −1 | −4 |
| B | −2 | −1 |

가중치가 0이면 A, 1이면 B다. 두 점수가 같아지는 지점은 $-1-4w=-2-w$를 풀어 얻는 $w=1/3$이다. 가중치를 그 앞뒤로 옮겨 확인해 보자. 실제 CTC 디코더에서도 언어 모델 점수의 가중치를 설정할 수 있다. [torchaudio CTC 디코더의 lm_weight](https://docs.pytorch.org/audio/2.8/generated/torchaudio.models.decoder.ctc_decoder.html)

```{.python .input}
import numpy as np
acoustic = np.array([-1., -2.])
language = np.array([-4., -1.])
for weight in (0., 1/3, 1.):
    scores = acoustic + weight * language
    print(weight, scores.round(3))
assert acoustic.argmax() == 0
assert (acoustic + language).argmax() == 1
np.testing.assert_allclose((acoustic + language/3)[0], (acoustic + language/3)[1])
```

문맥을 반영하고 나서 문장이 맞아졌어도 그 결과만으로 화자가 해당 음소를 정확히 발음했는지는 확인할 수 없다. 이 차이는 19장에서 음소 오류 후보를 다룰 때 다시 중요해진다.

**연습** 출력 토큰이 두 개인 문장을 100프레임 녹음과 나란히 그려 보자. 토큰마다 경계가 주어지지 않았을 때 여러 배치가 가능한 이유는 무엇인가? 13장은 세 프레임에서 가능한 배치를 직접 세는 데서 출발한다.
