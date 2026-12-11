# 이 책을 읽는 방법

1장부터 7장까지 소리의 물리적 성질을 관찰하고 한 단어의 녹음을 로그 Mel 행렬로 바꾼다. 3장에서 만든 WAV는 4장과 7장에서 다시 사용한다. 녹음이 없어도 합성 신호로 수치 검산을 재현할 수 있다. 8장부터는 한 프레임의 선형 점수와 기울기를 직접 계산하고, 10장에서 실제 발화로 분류기를 학습해 처음 듣는 화자의 녹음으로 평가한다. 이후 어텐션, 문장 디코딩, CTC 정렬을 살펴보고 20장의 시범 절에서 발화 속도를 측정한다.

```toc
:maxdepth: 1

1장 파형과 주기 <sound-wave>
2장 음원과 성도 <voice>
3장 발음 전사 <transcription>
4장 PCM 표본 <pcm>
5장 주파수와 FFT <fft>
6장 STFT <frames>
7장 로그 Mel <mel>
8장 선형 점수 <linear-scores>
9장 손실과 기울기 <gradient>
10장 음성 분류기 <spoken-classifier>
11장 어텐션 <attention>
12장 문장 받아쓰기 <asr-task>
13장 CTC 정렬 <ctc>
14장 인코더와 토큰 <encoder>
15장 실제 인식기 비교 <recognizers>
16장 적응 학습과 CER <cer>
17장 음성 구간과 정렬 <align>
18장 F0와 공명 <acoustics>
19장 음소 오류 후보 <phone-errors>
20장 발화 속도 <rate>
22장 세션별 발화 기록 <profile>
28장 서비스 지연 <latency>
30장 발화 보조 <aac>
33장 마리음 통합 실습 <marieum>
```







