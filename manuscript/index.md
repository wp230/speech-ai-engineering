# 이 책을 읽는 방법

[현재 웹 교재와 같은 버전의 한국어 PDF](https://wp230.github.io/speech-ai-engineering/speech-ai-engineering.pdf)

“국물이 뜨거워요”를 한 번 녹음한다. 이 책을 읽는 동안 같은 파일을 여러 번 연다. 처음에는 파형에서 시간을 읽고, 나중에는 모델이 잘못 알아들은 위치를 찾는다. 마지막에는 사용자가 전사를 고쳐 상대에게 들려주고, 원음으로 돌아가 실제로 어떻게 말했는지 살펴본다. 직접 녹음하기 어려운 환경에서는 15장의 공개 한국어 발화를 사용할 수 있다.

| 부 | 장 | 독자가 가져갈 결과 |
|---|---|---|
| I. 인간의 음성과 언어 | 1–3 | 자신의 녹음에 표기, 목표 발음, 청취 전사를 붙인다. |
| II. 디지털 신호처리 | 4–7 | WAV를 로그 Mel 행렬로 바꾸고 한 열이 본 원음의 구간을 찾는다. |
| III. 딥러닝의 수학적 기초 | 8–11 | 음성 분류기를 학습해 처음 듣는 화자의 오류를 설명한다. |
| IV. 음성 인식의 원리 | 12–16 | 두 인식기의 전사를 대조하고 적응 학습 전후의 문자 오류율을 읽는다. |
| V. 음성 분석과 발화 평가 | 17–20 | 음소 오류 후보와 발화 속도를 원음과 대조한다. |
| VI. 개인화 음성 AI와 음성 합성 | 21–24 | 화자 벡터를 비교하고 같은 보코더로 두 종류의 특징을 소리로 만든다. |
| VII. 음성 AI 시스템 엔지니어링 | 25–28 | 실시간 중간 전사와 최종 전사를 받고 동시 요청의 지연을 잰다. |
| VIII. 발화 보조 및 재활공학 | 29–33 | 수정한 문장을 전달하고 원음과 관찰 기록을 보존하는 마리음 사례를 구현한다. |

먼저 각 장의 질문에 대한 예측을 적은 뒤 코드를 실행해 보자. 예측이 빗나갔을 때에는 입력과 측정 단위부터 확인한다. 논문과 모델 카드는 기술의 원래 조건을, 마리음의 공개 저장소와 실측표는 그 기술을 특정 환경에서 사용했을 때의 결과를 담고 있다. 이 판본은 전권 집필 검토본이다.

```toc
:maxdepth: 1
:caption: I부 인간의 음성과 언어

1장 파형과 주기 <sound-wave>
2장 음원과 성도 <voice>
3장 발음 전사 <transcription>
```

```toc
:maxdepth: 1
:caption: II부 디지털 신호처리

4장 PCM 표본 <pcm>
5장 주파수와 FFT <fft>
6장 STFT <frames>
7장 로그 Mel <mel>
```

```toc
:maxdepth: 1
:caption: III부 딥러닝의 수학적 기초

8장 선형 점수 <linear-scores>
9장 손실과 기울기 <gradient>
10장 음성 분류기 <spoken-classifier>
11장 어텐션 <attention>
```

```toc
:maxdepth: 1
:caption: IV부 음성 인식의 원리

12장 문장 받아쓰기 <asr-task>
13장 CTC 정렬 <ctc>
14장 인코더와 토큰 <encoder>
15장 실제 인식기 비교 <recognizers>
16장 적응 학습과 CER <cer>
```

```toc
:maxdepth: 1
:caption: V부 음성 분석과 발화 평가

17장 음성 구간과 정렬 <align>
18장 F0와 공명 <acoustics>
19장 음소 오류 후보 <phone-errors>
20장 발화 속도 <rate>
```

```toc
:maxdepth: 1
:caption: VI부 개인화 음성 AI와 음성 합성

21장 화자 유사도 <speakers>
22장 세션별 발화 기록 <profile>
23장 특징에서 파형으로 <synthesis>
24장 읽기 음성과 원음 <voice-choice>
```

```toc
:maxdepth: 1
:caption: VII부 음성 AI 시스템 엔지니어링

25장 실시간 전사 <stream>
26장 추론 대기 <queue>
27장 모델 양자화 <precision>
28장 서비스 지연 <latency>
```

```toc
:maxdepth: 1
:caption: VIII부 발화 보조 및 재활공학

29장 운동성 말장애 <motor-speech>
30장 발화 보조 <aac>
31장 연습 기록 <practice>
32장 연구 결과 읽기 <research>
33장 마리음 통합 실습 <marieum>
```
