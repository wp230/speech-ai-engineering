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

## 점수 2,160개에는 몇 사람이 들어 있는가?

21장의 CSV를 받았다고 하자. 한 줄을 무작위로 고르면 점수 하나가 나온다. 이미 다른 줄에서 본 사람이 낸 점수일 가능성이 있다. 하나의 녹음은 여러 등록 이름에 대조하고 원음에서 만든 필터음도 다시 시험한다. 또 등록 한 개 조건과 세 개 조건은 첫 번째 등록 파일을 공유한다. 개인별 기록을 만들 때는 먼저 줄 수를 사람, 녹음, 판정의 수로 풀어 써야 한다.

등록은 18개 녹음이다. 개발과 시험에 들어간 고유 녹음은 108개다. 시험 녹음 72개에는 필터 처리본이 하나씩 더 있으므로 개발과 시험을 합쳐 모델에 넣을 파형은 180개다. 각 파형을 여섯 등록 이름과 두 등록 방식으로 대조하면 $180 \times 6 \times 2 = 2160$개의 판정 점수가 나온다. 참여한 사람은 여섯 명이다. 파일 수, 파형 수, 점수 수, 사람 수는 모두 같은 실험의 서로 다른 관측 단위다. 같은 사람이 여러 시험에 참여할 때 불확실성 계산에서 생기는 문제는 NIST의 화자 인식 연구에서도 다룬다. [NIST의 반복 측정 의존성 연구](https://www.nist.gov/publications/impact-data-dependency-speaker-recognition-evaluation)

등록 세 개, 임계값 0.60을 고정하고 ‘five’를 자기 이름과 대조한 36개 원본 파일만 살펴보자. 같은 파일 식별자로 원음과 필터음의 판정을 짝지었다. 각 사람의 분모는 여섯 녹음이다.

| 화자 | 원음 오거절 | 필터음 오거절 | 수락에서 거절로 | 거절에서 수락으로 |
|---|---:|---:|---:|---:|
| george | 0 | 3 | 3 | 0 |
| jackson | 1 | 4 | 3 | 0 |
| lucas | 0 | 0 | 0 | 0 |
| nicolas | 3 | 3 | 1 | 1 |
| theo | 1 | 2 | 2 | 1 |
| yweweler | 0 | 0 | 0 | 0 |
| 합계 | 5 | 12 | 9 | 2 |

nicolas의 두 조건에서 오거절은 모두 세 번이다. 집계만 보면 같은 판정을 유지한 것으로 읽기 쉽다. 파일 식별자로 짝을 맞추면 한 녹음이 거절에서 수락으로, 다른 한 녹음이 수락에서 거절로 바뀌었다. 전체에서도 12 빼기 5는 일곱이지만 판정이 바뀐 녹음은 열한 개다. ‘얼마나 더 많이 거절했는가’에는 일곱, ‘몇 개의 파일을 다시 살펴봐야 바뀐 판정을 모두 설명할 수 있는가’에는 열하나가 답이다.

**개인별 기록으로 옮기기** `5_george_8`의 두 행에는 같은 원본 파일 식별자를 쓰고 처리 조건을 별도 열로 둔다. 같은 날 같은 녹음을 다시 처리한 결과이므로 방문 번호는 한 개다. 실제 사용자가 다음 주에 다시 녹음하면 새 파일과 새 방문 번호를 부여한다. 방문 사이에 마이크가 바뀌었다면 사람에게 일어난 변화와 장비의 영향을 둘 다 고려해야 한다. 공개 숫자 녹음으로 확인한 것은 이 기록 방법과 판정 변화다. 재활 후의 발화 변화에는 반복 방문에서 직접 수집한 근거가 필요하다.

**연습** 원음 오거절이 5건이고 필터음 오거절이 12건이라는 두 수만 남겼다고 하자. 원음에서 거절당한 다섯 파일이 모두 필터음에서도 거절당했을 때와, 다섯 파일 모두 수락으로 바뀌었을 때를 그려 보자. 판정이 달라진 파일은 최소 7개에서 최대 17개까지 가능하다. 두 범위 중 어디에 있는지 복원하려면 어떤 열을 보존해야 할까?

## 같은 사람의 두 녹음에서 중앙값 순서가 바뀌었다

개인 기록 화면에 ‘지난 녹음 210.53 Hz, 이번 녹음 207.79 Hz’가 표시됐다. 두 수 아래에 아래쪽 화살표를 붙이는 일은 쉽다. 어려운 부분은 **어떤 표본을 모아서 만든 중앙값인지** 설명하는 일이다. 18장의 F08 화자가 서로 다른 두 문장 sa1과 sa2를 읽은 기록으로 이 화면을 검토해 보자. 두 파일은 비교 실습용이다. 녹음 순서나 장기적인 발화 변화에 대한 가정은 필요하지 않다.

| F08의 프레임 또는 중앙값 | sa1 | sa2 |
|---|---:|---:|
| 후두 신호 기준 유성 프레임 | 175개 | 127개 |
| 그중 마이크도 후보를 채택한 프레임 | 160개 | 122개 |
| 기준은 무성이고 마이크만 채택한 프레임 | 27개 | 16개 |
| 기준 유성 전체의 기준 중앙값 | 206.314 Hz | 206.532 Hz |
| 양쪽 유성인 시각만 남긴 기준 중앙값 | 206.299 Hz | 206.292 Hz |
| 바로 그 시각의 마이크 중앙값 | 210.526 Hz | 207.792 Hz |
| 마이크가 채택한 전체의 마이크 중앙값 | 210.526 Hz | 207.792 Hz |

기준 전체에서는 둘째 문장이 약 0.22 Hz 높다. 먼저 마이크에서 누락한 15행과 5행을 각 기준표에서 빼 보자. 남아 있는 기준 숫자 하나도 바꾸지 않았는데 두 중앙값의 순서가 바뀐다. 같은 시각만 남겨도 마이크에서 측정한 값에는 5장에서 본 정수 지연의 눈금이 있다. $16000/76=210.526\ldots$이고 $16000/77=207.792\ldots$다. 상관 봉우리 한 칸의 거리가 이번 표에서 두 마이크 중앙값의 차이와 같다. 두 중앙값을 소수 셋째 자리까지 출력한 화면은 그 눈금을 알려 주지 않는다.

마지막으로 마이크만 유성이라고 본 27행과 16행을 각각 복구한다. 이 사례에서는 마이크 중앙값 두 개가 그대로다. 따라서 중앙값만 보고는 추가되거나 사라진 측정 기회를 되짚을 수 없다. 18장에서 보았던 누락과 잘못된 채택의 수를 나란히 보관해야 한다. 후두 기준이 없는 독자의 녹음에서도 전체 분석창 수, 숫자를 표시한 창 수, 측정 규칙과 원음 위치는 기록할 수 있다. [PTDB-TUG 원자료](https://www.spsc.tugraz.at/databases-and-tools/ptdb-tug-pitch-tracking-database-from-graz-university-of-technology.html) / [화자별 조건과 중앙값](https://github.com/wp230/speech-ai-engineering/blob/main/experiments/ptdb-pitch.csv)

### 독자가 만든 기록에 적용하기

같은 마이크를 두고 같은 문장을 두 번 읽어 서로 다른 파일로 저장한다. 6장의 명령으로 두 파일을 각각 처리한다. 아래 함수의 입력은 CSV에서 읽은 행들의 목록이다. 값이 비면 먼저 개수를 세고, 남은 값에서 중앙값을 구한다. 모두 비면 빈 상태를 보존한다. 여기서 셀 수 있는 ‘채택’은 알고리즘의 결정이다. 독자의 녹음에 후두 근거가 생겼다는 뜻으로 기록하지 않는다.

```{.python .input}
from statistics import median

def pitch_summary(rows):
    values = [float(r["accepted_hz"]) for r in rows if r["accepted_hz"]]
    return len(rows), len(values), median(values) if values else None

sample = [{"accepted_hz": hz} for hz in ["", "200", "204", "", "232"]]
assert pitch_summary(sample) == (5, 3, 204.)
assert pitch_summary([{"accepted_hz": ""}]) == (1, 0, None)
```

두 문장 전체를 비교한 다음, 같은 모음이 반복된 구간 하나를 사람이 듣고 골라 다시 계산한다. 이때 먼저 문장 전체에서 구한 중앙값을 ‘그 모음의 기준’으로 쓰면 표본 집합이 달라진다. 두 파일 각각에 대해 모음의 시작과 끝을 기록하고, `start <= center_s < end`로 같은 규칙을 적용한다. 선택한 모음에 채택 프레임이 하나뿐이라면 그 한 값이 중앙값이다. 표에 200 Hz라고 적혀 있더라도 세밀한 차이를 비교할 근거는 빈약하다.

**연습 문제** 기록 A에서는 10창 중 8창이 채택됐고 중앙값은 200 Hz였다. B에서는 10창 중 2창만 채택됐으며 역시 200 Hz였다. 누락 이유가 같았는지는 모른다. 어떤 줄에서든 ‘유지’라고 표시하려면 추가로 무엇을 들어야 할까? 자기 파일의 구간 표지와 주기성 점수를 확인할 수 있도록 화면에 두 파일의 원음 위치를 남겨 보자. 동일 인물에게서 얻은 두 수라는 사실만으로 과제와 녹음 조건의 차이가 해소되지는 않는다.
