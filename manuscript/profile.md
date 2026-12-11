# 22장 한 번의 오류와 반복되는 발화 특성을 어떻게 구별할까?

어떤 목표 음소에서 첫날 오류 후보가 두 번, 다음 날 네 번 나왔다. 다음 날 더 어려웠다고 보고해도 될까? 첫날 그 음소를 세 번밖에 말하지 않았고 다음 날에는 스무 번 말했다면 해석이 바뀐다. 19장의 사건 목록을 화자 기록으로 올리려면 후보 수와 함께 **그 음소를 시도한 횟수**도 가져와야 한다.

## 관찰 기록을 비교 가능한 묶음으로 만들기

아래 표는 집계 방법을 설명하는 가상 세션이다. 사건 단위는 목표 음소 하나에 대해 청취 검토를 마친 치환 또는 삭제 후보다. 같은 목표 위치를 두 번 세지 않는다. 삽입은 대응 목표가 없으므로 이 분모로 나누지 않고 별도로 보관한다. 원음과 경계가 불확실해 아직 판정하지 못한 항목도 분리한다.

```{.python .input}
from collections import defaultdict

# session, task, microphone, opportunities, unresolved, candidates
sessions = [
    ("A", "reading", "desk", 3, 0, 2),
    ("B", "reading", "desk", 20, 0, 4),
    ("C", "conversation", "phone", 12, 3, 4),
    ("D", "reading", "desk", 2, 2, 0),
]
groups = defaultdict(lambda: [0, 0, 0])
for session, task, mic, total, unknown, candidates in sessions:
    reviewed = total - unknown
    assert 0 <= candidates <= reviewed
    proportion = None if not reviewed else candidates / reviewed
    print(session, reviewed, candidates, proportion)
    sums = groups[task, mic]
    sums[0] += reviewed
    sums[1] += candidates
    sums[2] += unknown
assert groups["reading", "desk"] == [23, 6, 2]
```

A에서 2/3, B에서 4/20이다. 후보 수는 늘었지만 검토한 시도 중 비율은 줄었다. D에서는 전부 미판정이라 비율을 계산하지 않았다. D를 0%로 저장하면 뒤에서 평균을 낼 때 잘한 날 하나가 생긴다. C에서는 과제와 마이크가 모두 바뀌었다. 같은 값끼리 선으로 이어도 무엇이 변화의 원인인지 구별하기 어렵다.

## 화자 프로파일을 읽는 사람

독자가 볼 화면에는 대상 음소, 세션, 과제, 녹음 조건, 시도 횟수, 검토한 후보 수, 미판정 수와 원음 위치를 함께 제공한다. A와 B에서 후보가 반복되었다는 관찰은 기록할 수 있다. 소수 세션에서 어떤 훈련이 효과가 있었다는 결론을 끌어내려면 추가 증거가 필요하다. 자동 후보와 전문가가 확인한 항목을 한 숫자로 합쳐서도 안 된다.

**연습** A와 B의 세션별 비율을 그대로 평균한 값과 두 세션의 분자를 더해 전체 분모로 나눈 값을 구한다. 어느 쪽이 전체 시도 하나를 무작위로 골랐을 때의 비율인가? D의 미판정 두 건을 모두 후보라고 보았을 때와 모두 후보가 아니라고 보았을 때의 범위도 계산한다.
