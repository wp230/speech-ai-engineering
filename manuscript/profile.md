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

## 어느 날을 다시 들어볼까?

19장에서 만든 치환 후보의 위치가 0.14–0.22초였다고 하자. 이를 "세 번째 음소를 잘못 발음했다"라는 한 줄로 옮기면 다음 사람이 판단을 검토할 수 없다. 목표 발음이 무엇이었고, 어느 녹음의 몇 번째 위치였으며, 사람이 해당 구간을 실제로 확인했는지가 필요하다. 또 후보가 한 번도 나오지 않은 날도 기록해야 한다. 후보 목록만 모으면 그 음소가 나오지 않은 날과 시도한 모든 위치가 일치한 날을 구분할 수 없다.

아래 실습에서 한 행은 한 화자가 같은 목표 음소를 시도한 위치 하나다. 이름과 시간은 설명용 가상 주석이다. `session`은 한 번의 녹음 방문을 가리킨다. 한 파일을 잘라 두 파일로 저장한 경우에는 둘에 같은 세션 식별자를 쓴다. `position`은 그 파일 안의 목표 위치이며 삭제 후보에도 부여한다. 삭제 위치를 다시 들을 때에는 19장에서 구한 앞뒤 문맥을 재생한다.

| 필드 | 독자가 적을 내용 |
|---|---|
| session, clip, position | 방문 식별자, 원음 파일, 해당 파일의 목표 위치 |
| task, mic, phone | 과제, 마이크 조건, 비교할 목표 음소 |
| result | 청취 후 일치(match), 청취 후 차이 후보(candidate), 아직 미판정(pending) |
| cue | 다시 들을 시작 시각(초). 삭제 후보에서는 주변 문맥의 시작 시각 |

### 세션 수를 세는 작은 프로파일

한 세션에 후보가 네 번 나온 것과 네 세션에 한 번씩 나온 것은 서로 다른 관찰이다. 이 예제는 같은 과제와 마이크에서 후보가 있는 세션을 두 번 이상 관찰하면 재청취 목록에 올린다. 두 번은 분기를 시험하기 위해 정한 예제 값이다. 이 값에서 의학적인 기준을 도출할 수 없다.

```{.python .input}
from collections import defaultdict

# session, clip, position, task, mic, phone, result, cue
observations = [
    ("A", "a.wav", 2, "read", "desk", "ŋ", "candidate", 0.14),
    ("A", "a.wav", 8, "read", "desk", "ŋ", "match", 1.20),
    ("B", "b.wav", 2, "read", "desk", "ŋ", "candidate", 0.18),
    ("B", "b.wav", 8, "read", "desk", "ŋ", "pending", 1.35),
    ("C", "c.wav", 2, "read", "phone", "ŋ", "candidate", 0.12),
    ("D", "d.wav", 2, "read", "desk", "m", "pending", 0.24),
]

def make_profile(rows):
    seen = set()
    groups = defaultdict(list)
    for session, clip, position, task, mic, phone, result, cue in rows:
        location = (session, clip, position)
        if location in seen:
            raise ValueError(f"duplicate target: {location}")
        if result not in {"match", "candidate", "pending"}:
            raise ValueError(f"unknown result: {result}")
        seen.add(location)
        groups[task, mic, phone].append((session, result, clip, cue))

    profile = {}
    for key, events in groups.items():
        pending = sum(result == "pending" for _, result, _, _ in events)
        reviewed = len(events) - pending
        candidates = [e for e in events if e[1] == "candidate"]
        visits = {session for session, _, _, _ in candidates}
        profile[key] = dict(
            reviewed=reviewed, pending=pending, candidates=len(candidates),
            fraction=len(candidates) / reviewed if reviewed else None,
            action="relisten" if len(visits) >= 2 else "hold",
            cues=[(clip, cue) for _, _, clip, cue in candidates],
        )
    return profile

report = make_profile(observations)
desk = report["read", "desk", "ŋ"]
assert (desk["reviewed"], desk["pending"], desk["fraction"]) == (3, 1, 2/3)
assert desk["action"] == "relisten"
assert desk["cues"] == [("a.wav", .14), ("b.wav", .18)]
assert report["read", "phone", "ŋ"]["action"] == "hold"
assert report["read", "desk", "m"]["fraction"] is None
```

책상 마이크에서는 네 위치 중 셋을 검토했고 그중 둘이 후보였다. 미판정 하나를 일치로 가정하면 전체 네 위치 중 후보 비율은 2/4, 후보로 가정하면 3/4다. 이 범위는 아직 듣지 않은 한 위치 때문에 생긴다. 더 많은 발화를 녹음할 때의 통계적 불확실성까지 나타내는 구간은 아니다. 휴대전화에서 나온 후보는 책상 마이크의 재청취 횟수를 늘리지 않는다. 휴대전화 조건에서 방문을 한 번 더 관찰하면 그 묶음 안에서 다시 계산한다.

**직접 바꿔 보기** B를 A와 같은 방문으로 수정하되 파일 이름은 유지하고 다시 실행하자. 책상 마이크 후보의 비율은 그대로지만 방문 수 조건이 달라져 보류된다. 다음에는 A의 첫 행을 한 번 더 넣어 보자. 같은 위치의 두 관찰자를 별도 시도 두 번으로 세는 일을 막기 위해 예외가 발생한다. 두 관찰자의 의견이 엇갈리면 둘의 원주석을 보관하고, 이 표에는 해당 위치를 미판정 한 건으로 남겨 둔다. 31장에서 훈련 기록을 다시 볼 때도 이 구분이 쓰인다.
