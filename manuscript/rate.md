# 20장 · 한 발화에 두 가지 속도가 나오는 이유

첫 음절 시작에서 마지막 음절 끝까지 4초가 걸렸고, 실제로 발음한 음절을 세니 12개였다. 그중 1초는 문장 안의 쉼이었다. 이 사람이 초당 몇 음절을 말했는지 묻는다면, 먼저 어떤 시간을 재고 싶은지 정해야 한다.

쉼까지 포함한 전달 속도는 $12/4=3$음절/초다. 소리를 낸 구간의 조음 속도는 쉼을 빼서 $12/(4-1)=4$음절/초가 된다. 측정 앞뒤의 대기 시간은 두 계산 모두에서 제외했다. 실제 자료에서는 어떤 길이의 무음부터 쉼으로 셌는지도 측정 규약에 기록한다. 연구마다 채택한 경계 규칙이 다를 수 있다. [발화 속도와 조음 속도의 측정 사례, Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC5848867/)

가상의 기록에서 쉼 시작은 1.5초, 끝은 2.5초다. 끝 경계만 0.2초 늦춘다면 두 값 중 어느 쪽이 커질까?

```{.python .input}
from math import isclose

syllables, elapsed = 12, 4.0
pause_start = 1.5
for pause_end, expected in [(2.5, 4.0), (2.7, 30 / 7)]:
    pause = pause_end - pause_start
    speaking = syllables / elapsed
    articulation = syllables / (elapsed - pause)
    assert speaking == 3 and isclose(articulation, expected)
    print(f"pause={pause:.1f} s, rates={speaking:.2f}, {articulation:.2f} syll/s")
```

녹음과 음절 수가 그대로여도 두 번째 값은 약 4.29음절/초로 커졌다. 경계를 옮긴 만큼 분모가 줄었기 때문이다. 두 세션을 비교하려면 음절을 센 방식과 쉼 규칙도 함께 보관해야 한다. 이 계산만으로 청자가 얼마나 이해했는지, 훈련으로 기능이 얼마나 변했는지는 알 수 없다.

**연습** · 같은 속도 두 개를 보고받았지만 한 세션에서만 녹음 앞의 대기 시간을 포함했다. 어떤 경계를 다시 표시해야 두 세션을 비교할 수 있을까?
