# 19장 목표 발음과 다르게 들린 곳을 어떻게 찾을까?

3장의 기록을 열어 표기 ‘국물’과 목표 발음 [궁물]을 확인하자. 글자 그대로 발음한 열을 기준으로 삼으면 표준적인 비음화까지 오류로 셀 수 있다. 이 장에서는 목표 발음열과 듣고 기록한 열이 어디서 어긋나는지 찾는다. 17장의 음절 CTC 모델로 음소의 관찰값을 얻었다고 가정하지 않는다. 아래는 알고리즘을 검산하려고 만든 가상 음소 주석이다.

## 삽입과 치환을 구별하기

목표 음소가 여섯 개인데 관찰열의 앞에 소리 하나가 더 붙었다면, 같은 인덱스끼리 대조할 때 뒤가 모두 틀려 보인다. 편집거리는 대응 위치도 함께 선택한다. 16장의 최소 비용 표를 채우되 어떤 쪽에서 왔는지를 보존하면 대응 관계를 거슬러 갈 수 있다. 음소 문자열을 처리 단위로 쓰므로 기호 내부의 글자 수는 비용에 영향을 주지 않는다.

```{.python .input}
import numpy as np

def differences(target, observed):
    cost = np.zeros((len(target)+1, len(observed)+1), dtype=int)
    cost[:, 0] = np.arange(len(target)+1)
    cost[0, :] = np.arange(len(observed)+1)
    step = {}
    for i, left in enumerate(target, 1):
        for j, right in enumerate(observed, 1):
            options = [cost[i-1,j-1] + (left != right),
                       cost[i-1,j]+1, cost[i,j-1]+1]
            k = int(np.argmin(options))
            cost[i,j], step[i,j] = options[k], k
    i, j = len(target), len(observed)
    events = []
    while i or j:
        k = 2 if not i else 1 if not j else step[i,j]
        if k == 0:
            if target[i-1] != observed[j-1]:
                events.append(("sub", i-1, j-1))
            i, j = i-1, j-1
        elif k == 1:
            events.append(("del", i-1, None))
            i -= 1
        else:
            events.append(("ins", None, j-1))
            j -= 1
    return list(reversed(events))

target = ["k", "u", "ŋ", "m", "u", "l"]
heard = ["k", "u", "n", "m", "u", "l"]
bounds = [0., .06, .14, .22, .28, .39, .46]
events = differences(target, heard)
assert events == [("sub", 2, 2)]
assert differences(target, ["ə"]+target) == [("ins", None, 0)]
assert differences(target, target[:-1]) == [("del", 5, None)]
for kind, ref_i, obs_j in events:
    print(kind, target[ref_i], heard[obs_j], bounds[obs_j:obs_j+2])
```

세 번째 음소가 치환 후보이고 관찰 주석에서 대응하는 구간은 0.14–0.22초다. 삭제는 상황이 다르다. 관찰된 음소 자체가 없으므로 삭제에 대응하는 **실측 지속시간**도 없다. 앞뒤 음소의 경계를 원음 재청취를 위한 단서로 제공할 수 있다. 동일 최소 비용 경로가 여러 개면 위 코드는 대각선 대응을 먼저 선택한다. 반복 음소에서는 이 규칙이 달라질 때 후보 위치가 바뀔 수 있다.

## 후보를 어떻게 검토할까?

이 차이는 목표열, 관찰열, 구간 경계 세 입력에 의존한다. 목표 발음 규칙이 잘못됐거나 전사자 둘이 한 음소를 다르게 듣거나 정렬기가 경계를 잘못 놓으면 똑같이 후보가 생긴다. 원음 링크와 관찰 출처를 보존한 뒤 맥락을 포함해 다시 듣는다. 발화자의 어려움을 단일 편집 사건으로 확정하는 데에는 이 실험의 근거가 부족하다.

**연습** 마지막 두 음소의 경계를 바꾸되 음소열은 그대로 둔다. 편집 사건과 보고되는 시간 중 어느 것이 바뀌는가? 이번에는 한 관찰 음소를 삭제해 보고 빈 시간 구간을 만들어내지 않는지 확인하자.

## 실제 ‘국물’에서 후보 한 건을 추적하기

3장의 서울 코퍼스 `s13m26m5`를 다시 연다. 이번에는 두 입력의 출처가 다르다. 목표는 사전에서 읽은 단독형 [궁물]이고, 관찰열은 그 화자의 원음을 들은 연구진이 적은 것이다. 코퍼스가 쓰는 기호에서 `k0`은 ㄱ, `kk`는 ㄲ, `ng`는 받침 ㅇ이다. 대소문자나 로마자 철자를 눈대중으로 IPA와 대응시키기 전에 기호표를 확인하자. [서울 코퍼스 원 논문 표 3과 수동 주석 절](https://doi.org/10.13064/KSSS.2015.7.2.103)

```{.python .input}
citation = ["k0", "uu", "ng", "mm", "uu", "ll"]
annotated = ["kk", "uu", "ng", "mm", "uu", "ll"]
# 원음 시각(초). TextGrid 값을 소수 다섯째 자리까지 표시했다.
times = [385.09448, 385.17704, 385.21053, 385.27622,
         385.33161, 385.38319, 385.52610]
events = differences(citation, annotated)
assert events == [("sub", 0, 0)]
for kind, i, j in events:
    print(kind, citation[i], annotated[j],
          "local milliseconds", round(1000 * (times[j] - times[0])),
          round(1000 * (times[j+1] - times[0])))
```

검토할 후보는 단어 처음의 약 83 ms다. 책에서 만든 `gukmul-word.wav`에서는 0초부터 들을 수 있다. 원음에서는 385.094초 부근이다. 받침에 해당하는 세 번째 음소는 양쪽 모두 `ng`이므로 차이가 없다. 비교에 사용한 사전 목표는 단독형이다. 녹음에는 바로 앞에 ‘사골’이 있다. 이 결과를 기록할 때에는 **단독형과 대화 발음 사이에 차이 한 건**이라고 적고, 화자의 장애나 발음 실패로 분류할 근거가 있는지는 별도 질문으로 남긴다.

### 표지와 시각을 각각 틀려 보기

목표열의 세 번째 기호를 글자에 이끌려 `k0`으로 잘못 입력하면 후보가 둘로 늘어난다. 이번에는 열은 그대로 두고 음소 경계 하나만 오른쪽으로 30 ms 잘못 옮겨 보자. 무엇이 바뀌는가?

```{.python .input}
spelling_based = citation.copy()
spelling_based[2] = "k0"
assert differences(spelling_based, annotated) == [("sub", 0, 0), ("sub", 2, 2)]
shifted = times.copy()
shifted[1] += .030
assert shifted[1] < shifted[2]
assert differences(citation, annotated) == events
print("candidate duration (ms):",
      round(1000*(times[1]-times[0])), round(1000*(shifted[1]-shifted[0])))
```

첫 조작에서는 원음이 그대로인데 비교 기준이 바뀌어 받침에 가짜 후보가 생겼다. 두 번째 조작에서는 후보 수가 같지만 재생 범위가 약 83 ms에서 113 ms로 늘어나 다음 모음 일부를 담았다. 원음, 관찰열, 재생 범위 중 하나만 저장해서는 두 실패를 가려낼 수 없다. 22장의 세션 기록에는 어느 기준으로 비교했는지와 원본 시각을 함께 넘긴다.
