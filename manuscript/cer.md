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

## CPU에서 한 화자에게 실제로 적응시키기

앞의 프로젝트 표에는 원본 녹음이 포함되어 있지 않다. 이번에는 10장에서 내려받은 FSDD 공개 음성으로 학습부터 평가까지 실행한다. 입력은 영어 숫자 0부터 9까지, 화자는 jackson 한 명이다. 각 숫자의 녹음 번호 0, 1, 2는 학습, 48, 49는 평가에만 쓴다. 같은 내용의 다른 녹음을 알아듣는 과제이므로 새로운 어휘에 대한 시험과는 구분해야 한다. [FSDD 파일 규약과 고정 버전](https://github.com/Jakobovski/free-spoken-digit-dataset/tree/26eb9aaf76e81b692f806f9140c2d2777410d7a1)

첫 명령은 10장의 원본 ZIP을 파일로 저장한다. Windows PowerShell에서는 `curl.exe`를 사용한다. 두 번째 명령은 Whisper tiny를 불러와 인코더를 고정하고 마지막 디코더 블록만 업데이트한다. 학습률은 0.0001, 자료를 보는 횟수는 두 번, 무작위 시드는 19다. 정답 단어를 다음 토큰으로 예측하도록 손실을 줄인다. 인코더를 고정했으므로 같은 녹음의 인코더 출력을 저장해 두고 두 번째 학습에 재사용할 수 있다.

```sh
curl -L https://codeload.github.com/Jakobovski/free-spoken-digit-dataset/zip/26eb9aaf76e81b692f806f9140c2d2777410d7a1 -o fsdd.zip
uv run --locked --group asr python tools/adapt_speaker.py fsdd.zip --korean-wav example-ko.wav
```

| 녹음 | 정답 | 적응 전 출력 | 적응 후 출력 | 편집 수 변화 |
|---|---|---|---|---:|
| 2_jackson_48 | two | Thank you. | two | 6 → 0 |
| 4_jackson_48 | four | for. | four | 1 → 0 |
| 9_jackson_49 | nine | 9 | nine | 0 → 0 |

채점 전에 숫자 기호를 해당 영어 단어로 바꾸고 대소문자, 공백, 문장 부호를 정규화했다. 그래서 마지막 행은 눈에 보이는 출력이 달라도 오류 수가 같다. 전체 20개 평가 녹음, 정답 80글자에서 편집 수는 51에서 0으로 줄었다. 이 평가에는 같은 사람이 읽은 같은 열 단어만 있었다. **화자에 익숙해진 효과와 숫자 어휘에 익숙해진 효과를 분리하려면** 같은 숫자를 읽은 새 화자와 같은 사람이 읽은 새 어휘가 각각 필요하다. 두 효과를 모두 ‘개인화 성능’으로 묶으면 작은 평가표가 답할 수 있는 범위를 넘는다.

선택 인수 `--korean-wav`는 15장에서 받은 원본 파일로 영역 밖 변화도 측정한다. 이 문장의 편집 수는 22글자 중 11에서 9로 줄었다. ‘습피’가 ‘숲이’로 바뀌었지만 마지막 부분은 여전히 틀렸다. 이 한 문장에서는 전체 CER 악화를 관찰하지 않았다. 여러 화자와 서로 다른 문장으로 목록을 넓혀야 일반적인 악화율을 추정할 수 있다. [재현 코드와 분할](https://github.com/wp230/speech-ai-engineering/blob/main/tools/adapt_speaker.py)

## 좋아진 문장 옆에 나빠진 문장을 놓기

영어 숫자만 듣게 한 뒤에도 이전에 처리하던 한국어 문장을 받아쓸 수 있는가? 예제 하나에서 개선이 보였으므로 비교 범위를 넓혀 보자. 이번에는 FLEURS 한국어 검증 미리보기의 첫 다섯 행을 순서대로 선택한다. 기존에 본 1648번도 포함된다. 이 파일들의 전사 결과를 학습에 넣거나, 결과에 따라 학습률과 에포크 수를 다시 고르지 않는다. 아래 명령은 같은 영어 등록 자료로 학습하고 한국어 파일 다섯 개를 학습 전후 각각 한 번씩 디코딩한다. [FLEURS 자료 설명과 라이선스](https://huggingface.co/datasets/google/fleurs)

```sh
uv run --locked --group asr python tools/adapt_speaker.py fsdd.zip --korean-set
```

| 한국어 검증 발화 ID | 정답 문자 수 | 적응 전 편집 수 | 적응 후 편집 수 | 편집 수 변화 |
|---:|---:|---:|---:|---:|
| 1616 | 60 | 9 | 10 | +1 |
| 1648 | 22 | 11 | 9 | −2 |
| 1631 | 57 | 19 | 18 | −1 |
| 1525 | 100 | 13 | 12 | −1 |
| 1527 | 114 | 52 | 59 | +7 |
| 합계 | 353 | 104 | 108 | +4 |

1648번에서는 ‘습피’로 나오던 부분이 목표의 ‘숲이’와 일치했다. 반면 1616번 목표의 ‘상태에서’ 부근은 ‘상태해서’에서 ‘상대해서’로 변해 새로운 치환이 생겼다. 글자 수를 합쳐 계산하면 전체 CER는 약 29.46%에서 30.59%로 올랐다. 다섯 문장 중 세 문장은 좋아졌지만 긴 1527번에서 편집 수가 일곱 번 늘어 전체 결론이 뒤집혔다. 특히 1527번의 정답에는 한글, 로마자 이름, 숫자가 함께 들어 있어 표기 선택의 영향도 받는다. 영어 단일 숫자의 점수와 한국어 일반 문장의 점수를 하나로 합치면 어떤 사용자의 과제가 좋아졌는지 설명하기 어렵다.

**연습** 화자별 배포라면 등록 화자의 열 단어, 같은 화자의 새로운 단어, 다른 화자의 문장을 각각 어떤 평가 표에 넣을지 정한다. 위 다섯 행에서 문장별 CER의 단순 평균을 계산해 전체 353글자로 나눈 결과와 대조한다. 운영 모델을 교체할지 판단하려면 어느 조건의 표본을 더 모아야 할지도 적는다.

## 한 문장을 뺐을 때도 판단이 같은가?

위 표를 보는 두 엔지니어가 서로 다른 결론을 냈다. 한 사람은 “다섯 문장 중 세 문장이 개선됐다”고 읽는다. 다른 한 사람은 “오류가 네 글자 늘었다”고 읽는다. 둘 다 표에 있는 정수를 정확히 셌다. 전자는 **변화의 방향을 문장별로 한 표씩** 세고 후자는 정답 문자 전체에서 편집 수의 차이를 센다. 모델 교체를 검토할 때는 어떤 집계가 어떤 사용 상황을 대표하는지 먼저 정해야 한다.

가장 긴 1527번 문장을 따로 꺼내 보자. 이 문장에서 편집이 일곱 번 늘었고 나머지 네 문장의 변화는 $1-2-1-1=-3$이다. 다섯 문장의 합은 $+4$다. 이 한 문장을 제외한 결과만 보고하면 전체 변화의 부호가 뒤집힌다. 반대로 전체 CER 하나만 보고하면 네 문장에서 어떤 일이 벌어졌는지 가려진다. 특정 문장을 빼서 더 유리한 값을 선택하는 대신 **각 문장을 차례로 한 번씩 제외한 값 전부**를 공개해 보자.

```{.python .input}
held_out = [
    ("1616", 60, 9, 10), ("1648", 22, 11, 9),
    ("1631", 57, 19, 18), ("1525", 100, 13, 12),
    ("1527", 114, 52, 59),
]
letters = sum(n for _, n, _, _ in held_out)
delta = sum(after - before for _, _, before, after in held_out)
assert (letters, delta) == (353, 4)
for item, n, before, after in held_out:
    remaining_delta = delta - (after - before)
    print(item, remaining_delta, "/", letters - n,
          f"{100 * remaining_delta / (letters - n):+.2f} pp")
```

1527번을 제외하면 정답 239글자에서 오류 세 개가 줄어 약 −1.26%p다. 1648번을 제외하면 정답 331글자에서 오류 여섯 개가 늘어 약 +1.81%p다. 전체 다섯 문장에서는 $100\times4/353$으로 약 +1.13%p다. 여기서 %p는 두 오류율을 뺀 **퍼센트포인트**다. 이전 오류 수 104개에 대한 상대적 증가율 $100\times4/104$와 값이 다르다.

표본 하나를 제외해 본 범위는 이 다섯 문장에 대한 민감도다. 새 화자 집단의 신뢰구간이라고 부를 근거는 없다. 같은 화자에게서 여러 문장을 받았다면 사람 단위로 묶어 뺐을 때의 질문도 달라진다. ‘이 특정 화자를 빼면 결과가 바뀌는가?’에 답하려면 문장 번호 외에 화자 식별자를 보관해야 한다. 실제 서비스에서는 같은 사람의 반복 사용이 흔하므로 데이터 수집 때부터 발화, 화자, 세션을 구분해 두어야 이 질문을 되짚을 수 있다.

**검토 회의에 가져갈 한 줄** ‘영어 숫자 등록 후 한국어 검증 발화 5건, 353글자의 편집 수가 104에서 108로 변했다. 3건은 개선됐고 2건은 악화됐다.’ 이 문장에는 평가 단위와 분모가 있다. 다음 실험의 목표가 특정 사용자 적응이라면 이미 등록된 화자의 새 문장을, 새 사용자 일반화라면 등록되지 않은 화자의 음성을 별도로 모아 같은 방식으로 결과를 남긴다.

## 증강한 파일을 어느 집합에 넣을까?

7장에서 원본 하나를 네 WAV로 늘렸다. 이번에는 훈련 자료를 늘리기 위해 같은 일을 한다고 하자. 디렉터리에 파일 400개가 보인다고 해서 서로 다른 문장을 400번 녹음했다는 뜻은 아니다. 서로 다른 100개 녹음에서 파생된 것이라면 어떤 4개가 같은 뿌리에서 왔는지 알아야 평가를 설계할 수 있다.

원본 단위로 나누기 전에 각 파일을 독립적으로 훈련 80%, 시험 20%에 배정했다고 하자. 한 시험 파일을 골랐을 때 같은 녹음에서 만든 나머지 세 파일이 모두 시험일 확률은 $0.2^3=0.008$이다. 따라서 그 시험 파일과 같은 원본의 다른 버전이 하나라도 훈련에 있을 확률은 99.2%다. 독립적인 동전 던지기로 배정한다는 가정에서 얻은 수치다. 정해진 개수만 뽑는 분할에서는 정확한 확률이 조금 달라지지만, 이름만 다른 파생 파일이 양쪽에 들어갈 수 있다는 문제는 같다.

같은 문장을 새로운 배경에서도 읽는지를 묻는 실험과 처음 녹음된 발화를 읽는지를 묻는 실험이 이 지점에서 갈린다. 후자라면 다운로드하거나 녹음한 시점에 `source_id`를 붙여 둔다. 방이나 잡음 조건을 생성할 때마다 부모의 ID를 복사하고, 분할은 이 ID마다 한 번만 결정한다. 처음 만나는 화자를 위한 실험이라면 한 사람이 여러 원본을 말할 수 있으므로 그보다 넓은 `speaker_id` 단위로 나눈다. 10장에서 시험 화자를 통째로 빼 둔 방법을 같은 이유로 쓸 수 있다.

```{.python .input}
from itertools import product

conditions = ("dry", "room", "noise", "both")
sources = ("1616", "1648", "1631", "1525", "1527")
files = list(product(sources, conditions))
# 이 예에서는 1648번 원본과 그 모든 파생본을 시험에 둔다.
held_sources = {"1648"}
training = [(source, condition) for source, condition in files
            if source not in held_sources]
testing = [(source, condition) for source, condition in files
           if source in held_sources]
assert len(training) == 16 and len(testing) == 4
assert {s for s, _ in training}.isdisjoint(s for s, _ in testing)
print("test files", len(testing), "independent source recordings", len(held_sources))
```

위 셀의 20개 항목은 배정 방식을 검산하기 위한 파일 목록이다. 15장에서 실제로 인식기에 넣은 FLEURS 원본은 1648번 하나였다. 실험표에서 ‘검증된 원본 수’는 실행한 녹음 목록에서 세고, 단순히 만들 수 있는 조합 수에서 가져오지 않는다. 같은 대본을 읽은 새 사람과 같은 사람이 처음 읽는 대본도 서로 다른 시험이므로 경우에 따라 대본 ID까지 집합 사이에서 대조한다.

### 변화량 측정에서 원본을 짝짓기

15장 CTC 표에서 방 응답만 추가한 결과를 다시 보자. FLEURS의 오류는 9에서 17로, 서울 코퍼스는 1에서 7로 바뀌었다. 각각 여덟 번, 여섯 번 더 틀렸다. 두 변화에는 이미 기준 녹음의 어려움이 차감되어 있다. 반대로 서로 다른 녹음에서 방 조건과 기준 조건을 하나씩 골라 뺀다면 그 차이에 원래 문장의 어려움까지 함께 들어온다.

```{.python .input}
pairs = [("fleurs-1648", 22, 9, 17), ("seoul-context", 9, 1, 7)]
added_edits = sum(room - dry for _, _, dry, room in pairs)
reference_length = sum(length for _, length, _, _ in pairs)
mean_by_recording = sum((room - dry) / length
                        for _, length, dry, room in pairs) / len(pairs)
print("pooled change", added_edits, "/", reference_length)
print("average change per recording (pp)", round(100 * mean_by_recording, 2))
assert (added_edits, reference_length) == (14, 31)
```

두 원본의 글자를 모으면 31글자에 편집이 14개 늘어 약 45.16%p다. 원본마다 변화율을 먼저 구해 평균하면 약 51.52%p다. 9글자 문장의 여섯 오류가 후자의 평균에서 더 큰 몫을 갖기 때문이다. 어느 집계가 적합한지는 한 글자, 한 문장, 한 사람 가운데 무엇을 같은 비중으로 보려는지에 달려 있다. 여기에는 낭독 하나와 대화 한 구간만 있으므로 이를 한국어 화자 집단에서 방 응답의 평균 효과로 해석할 근거는 부족하다.

**재현 노트** 한 줄에 원본 ID, 화자 ID가 알려졌다면 화자 ID, 기준 전사, 조건 이름, 모델 리비전, 탐색 폭, 편집 수, 글자 수를 남긴다. 새 증강 파일을 만들더라도 원본 ID가 유지되는지 먼저 검사한다. 반복 녹음이나 여러 변형 파일을 추가했을 때 평가 분모가 왜 변했는지 스스로 설명할 수 있어야 한다.
