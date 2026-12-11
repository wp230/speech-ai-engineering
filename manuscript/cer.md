# 16장 적응 학습 뒤 오류가 얼마나 줄었을까?

운영 중인 인식기를 바꾸려 한다. 새 모델의 문자 오류율이 28.42%라는 숫자만 받았다면 승인할 수 있을까? 비교할 모델, 평가 대상, 결과를 모은 단위가 빠져 있다. 이번 장에서는 직접 채점기를 만들어 분모를 확인한 뒤 마리음 파인튜닝 실험의 실제 결과표에서 비교할 두 행을 고른다.

## 누구에게 적응하는가?

등록한 한 사람의 발음을 더 잘 인식하려는 경우에는 같은 화자의 등록용 녹음과 평가용 녹음을 나눈다. 등록하지 않은 사람에게도 동작하도록 특정 발화 도메인에 적응시키는 경우에는 **화자 자체를** 학습과 평가에서 분리한다. 마리음의 Nemotron 실험은 두 번째 문제에 해당한다. 새 화자를 골랐더라도 같은 낭독 대본이 두 집합에 있으면 처음 보는 문장에 대한 성능은 따로 확인해야 한다. [공개 학습 기록과 평가 집합 설명](https://github.com/team-agent-5/marieum-asr-ft/blob/ff34d3ccb9a5e397fa4cb59749494b2b13337e6d/README.md)

## 편집거리로 채점하기

정답이 ‘국물이 뜨거워요’이고 출력이 ‘국물이 차가워요’라면 공백을 제외한 정답은 일곱 글자다. ‘뜨 → 차’, ‘거 → 가’ 두 번의 치환으로 두 문자열이 같아지므로 이 문장의 CER은 $2/7$이다. 글자를 끼워 넣거나 빠뜨린 출력도 같은 원리로 비교한다. 가능한 편집 순서를 전부 열거하는 대신 두 접두사 사이의 최소 거리를 표에 저장한다. 마지막 글자를 맞추거나 바꾸기, 삭제하기, 삽입하기의 세 선택 중 비용이 가장 낮은 길을 택한다.

```{.python .input}
import unicodedata

def normalize(text):
    return "".join(c for c in unicodedata.normalize("NFC", text).lower() if c.isalnum())

def edits(reference, hypothesis):
    reference, hypothesis = normalize(reference), normalize(hypothesis)
    prev = list(range(len(hypothesis) + 1))
    for i, ref_char in enumerate(reference, start=1):
        row = [i]
        for j, hyp_char in enumerate(hypothesis, start=1):
            row.append(min(prev[j] + 1, row[-1] + 1,
                           prev[j-1] + (ref_char != hyp_char)))
        prev = row
    return prev[-1]

ref = "국물이 뜨거워요"
assert edits(ref, "국물이 차가워요") == 2
assert edits(ref, "국물이 뜨거워요!") == 0
assert edits("국물", "국물이") == edits("국물이", "국물") == 1
print(edits(ref, "국물이 차가워요") / len(normalize(ref)))
```

위 함수는 설명을 위해 한글 음절과 영숫자를 남긴다. 실제 채점기에는 자료에 붙은 잡음 태그와 이중 전사를 처리하는 규약도 있다. 출력에 삽입이 많으면 오류율은 100%를 넘을 수 있다. 정답 길이가 0이면 나눗셈을 정의할 수 없으므로 무음 입력에서 나온 글자 수를 따로 기록한다. [프로젝트의 정규화 구현](https://github.com/team-agent-5/marieum-asr-ft/blob/ff34d3ccb9a5e397fa4cb59749494b2b13337e6d/eval/textnorm.py)

## 화자 평균을 읽는 법

두 화자에서 각각 10글자 중 5개, 90글자 중 9개가 틀렸다고 하자. 전체 글자를 모으면 14%이고 화자별 오류율의 평균은 30%다. 말을 많이 한 화자가 더 큰 가중치를 갖는지에 따라 답이 달라진다. 마리음 결과의 전체 CER는 화자별 CER의 평균이다. 평가 스크립트는 일부만 사용한 긴 녹음에서 참조 전사의 남은 꼬리도 별도로 처리한다. [평가 코드의 집계 및 정렬 규칙](https://github.com/team-agent-5/marieum-asr-ft/blob/ff34d3ccb9a5e397fa4cb59749494b2b13337e6d/eval/score.py)

아래 셀은 공개 저장소의 고정된 버전에서 실험표를 읽는다. **재현하는 범위는 공개 수치의 비교**다. 원래 음성에 모델을 재학습하거나 독립적으로 전사해 산출한 숫자는 아니다.

```{.python .input}
import csv
from io import StringIO
from urllib.request import urlopen

rev = "ff34d3ccb9a5e397fa4cb59749494b2b13337e6d"
url = f"https://raw.githubusercontent.com/team-agent-5/marieum-asr-ft/{rev}/experiments/results.csv"
with urlopen(url, timeout=30) as response:
    runs = {r["exp_id"]: r for r in csv.DictReader(StringIO(response.read().decode("utf-8-sig")))}
for key in ["EXP-001", "EXP-004", "EXP-008", "EXP-010", "EXP-005"]:
    print(key, runs[key]["model"], runs[key]["cer_all"])
base, adapted = (float(runs[k]["cer_all"]) for k in ("EXP-001", "EXP-010"))
assert round(base - adapted, 2) == 26.25
print(f"absolute change {base-adapted:.2f} percentage points")
```

같은 test_v2의 30명에 대한 Nemotron의 화자 평균 CER는 학습 전 54.67%에서 ft_v3의 28.42%로 줄었다. 이는 **26.25퍼센트포인트** 차이다. 반면 같은 파일의 운영 방식 Whisper가 기록한 값은 24.96%였다. 학습 전보다 좋아졌다는 결론과 운영 모델보다 정확하다는 결론은 서로 다른 비교가 필요하다. 학습 스텝, 발화 분할과 앞뒤 여백도 바뀌었으므로 개선분 전부를 특정 설정 하나의 효과라고 배정할 수 없다. [실험별 조건과 원래 수치](https://github.com/team-agent-5/marieum-asr-ft/blob/ff34d3ccb9a5e397fa4cb59749494b2b13337e6d/experiments/results.csv)

**연습** 두 화자의 전체 글자 오류율이 줄어들면서 짧게 말한 사람의 오류율은 오르는 예를 직접 구성하자. 모델 교체를 결정하는 보고서라면 전체 수치 옆에 어떤 집계와 어떤 실패 사례를 붙일지 적는다. 개별 전사가 제공되지 않은 실험표에서는 문장 단위의 개선 사례를 새로 만들어 보고하지 않는다.
