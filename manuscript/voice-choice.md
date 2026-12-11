# 24장 내 목소리로 남길 문장과 새로 읽을 문장

“물 한 잔 주세요”는 하루에도 여러 번 쓰는 문장이다. 어떤 사용자는 직접 녹음한 억양 그대로 전달하고 싶고, 어떤 사용자는 ‘물’을 ‘차’로 바꿔 즉석에서 읽고 싶다. 첫 요청에는 문장 하나의 녹음이 충분하다. 두 번째 요청에는 수정한 글자를 읽어 줄 목소리가 필요하다.

## 이름표가 달린 녹음과 생성 조건

문장 보관(message banking)은 나중에 재생할 발화를 원음으로 남긴다. 음성 보존을 위한 voice banking에서는 여러 녹음을 바탕으로 새로운 문장을 합성할 수 있는 개인화 목소리를 준비할 수 있다. 21장의 화자 검증 점수가 높다는 사실만으로 합성기 입력과 호환된다고 판단할 수는 없다. 어떤 인코더로 어떤 차원의 화자 조건을 만들었는지 모델의 계약을 읽는다. 23장은 이 조건을 고정한 채 특징 생성 경로를 바꿨다. [ASHA의 AAC 자료](https://www.asha.org/practice-portal/professional-issues/augmentative-and-alternative-communication/) [SpeechT5 화자 조건 예제](https://huggingface.co/microsoft/speecht5_tts)

## 같은 창에서 두 출력을 시험한다

```sh
uv run --locked --group asr python tools/assist_demo.py
```

1. 터미널이 표시한 로컬 주소를 연다. 자신의 목소리로 한 문장을 녹음한다. 원음 재생으로 내용을 확인하고 문장 이름을 붙인다.
2. 보관에 동의하기 전과 후에 각각 ‘현재 원음 보관’을 누른다. 동의한 뒤에는 문장 목록에서 녹음을 다시 들을 수 있다. 창을 닫으면 목록이 사라진다. 보존할 파일은 ‘원음 WAV 저장’으로 직접 내려받는다.
3. 전달할 문장에 같은 글을 입력한다. 기기가 제공하는 읽기 음성을 골라 읽고, 다른 음성이 있으면 **텍스트를 유지한 채** 바꿔 읽는다. 장치에서 제공하는 목소리와 녹음자인 자신의 음색은 서로 다른 출처다. 목록은 브라우저의 음성 서비스에 따라 달라진다. [MDN의 getVoices 설명](https://developer.mozilla.org/en-US/docs/Web/API/SpeechSynthesis/getVoices)
4. 원음 목록에서 삭제한 뒤 해당 재생 항목이 사라지는지 확인한다. 별도로 내려받은 WAV는 파일 소유자가 관리한다. 다음에는 원문을 수정해 새 문장을 읽고 기존 WAV와 대조한다.

| 시험할 선택 | 필요한 입력 | 결과가 바뀌는 곳 |
|---|---|---|
| 기존 문장의 억양 그대로 재생 | 보관에 동의한 원음 | 해당 녹음 항목 |
| 단어를 바꿔 기기 음성으로 읽기 | 수정문과 선택한 음성 | 합성 출력 |
| 개인화 합성기 등록 | 사용 범위에 동의한 녹음과 호환 화자 인코더 | 새 문장 생성 때 사용하는 조건 |

**연습** “음성 파일은 지워 주세요. 이미 만든 합성 목소리도 지워지나요?”라는 질문을 받았다. 이 실습에서 삭제 버튼을 눌러 직접 확인할 수 있는 범위와, 향후 개인화 모델을 운영할 때 등록 자료, 파생 벡터, 모델 사본 각각에서 확인해야 할 범위를 그려 보자.

## 실제 등록 음성으로 조건 바꾸기

23장에서는 512개의 값이 같은 벡터를 단위 길이로 정규화해 음향 모델에 넣었다. 이제 같은 모델에 실제 등록 녹음으로 얻은 벡터를 준다. 이 예제의 화자는 자신의 목소리를 직접 녹음해 합성 연구용으로 공개한 Thorsten Müller다. 배포자가 ‘Ground truth’로 구분한 두 독일어 원음을 등록에 쓴다. 생성할 단어는 23장과 같은 영어 *two*다. 여기서 시험하는 질문은 등록 입력을 바꿨을 때 출력이 달라지는가이다. [화자 본인의 공개 자료 설명](https://thorsten-voice.de/en/about/recordings/) [두 샘플의 원문과 출처](https://github.com/thorstenMueller/Thorsten-Voice/blob/29d0c153c55d8ffaa0ebf8ed1ecc879bff9fdf27/docs/audio_compare.md)

21장의 화자 검증기에서 뽑은 벡터도 길이가 512일 수 있다. 그러나 벡터를 학습한 모델이 다르면 같은 번호의 좌표가 같은 정보를 담는다고 볼 근거가 없다. 이 실습에서는 SpeechT5의 공개 학습 예제가 사용하는 SpeechBrain x-vector 인코더를 선택했다. 16 kHz 모노 파형에서 뽑은 벡터를 한 번 정규화해 보관한다. 디코더는 이 벡터를 시간축 방향으로 반복하고 각 시점의 입력 표현 옆에 붙여 선형층에 넣는다. 문장을 구성하는 토큰을 그대로 두고도 합성 시점마다 조건이 영향을 줄 수 있는 구조다. [SpeechT5의 화자 벡터 생성 예제](https://huggingface.co/learn/audio-course/chapter6/fine-tuning) [사용 버전의 디코더 구현](https://github.com/huggingface/transformers/blob/v4.53.3/src/transformers/models/speecht5/modeling_speecht5.py)

### 등록과 합성

아래 명령은 새 파일 이름을 사용한다. Windows PowerShell에서는 `curl`을 `curl.exe`로 실행한다. `2_jackson_0.wav`는 23장에서 이미 사용한 비교용 원음이다. 등록 스크립트는 서로 호환되는 PyTorch와 torchaudio 버전을 자체 잠금 파일에서 읽어 별도 환경에서 실행한다. 첫 실행에는 모델과 라이브러리를 다운로드한다.

```sh
curl -fL https://raw.githubusercontent.com/thorstenMueller/Thorsten-Voice/29d0c153c55d8ffaa0ebf8ed1ecc879bff9fdf27/docs/samples/sample01-gt.wav -o enrollment-1.wav
curl -fL https://raw.githubusercontent.com/thorstenMueller/Thorsten-Voice/29d0c153c55d8ffaa0ebf8ed1ecc879bff9fdf27/docs/samples/sample02-gt.wav -o enrollment-2.wav
uv run --locked --script tools/enroll_voice.py enrollment-1.wav voice-1.npy
uv run --locked --script tools/enroll_voice.py enrollment-2.wav voice-2.npy
uv run --locked --group asr python tools/vocoder_pair.py 2_jackson_0.wav two two-fixed
uv run --locked --group asr python tools/vocoder_pair.py 2_jackson_0.wav two two-first --speaker-vector voice-1.npy
uv run --locked --group asr python tools/vocoder_pair.py 2_jackson_0.wav two two-second --speaker-vector voice-2.npy
```

| 조건 | 등록 녹음 길이 | 예측 Mel 프레임 | 생성 길이 |
|---|---:|---:|---:|
| 23장의 상수 벡터 | 사용하지 않음 | 18 | 0.288초 |
| 같은 화자의 첫 녹음 | 2.570초 | 22 | 0.352초 |
| 같은 화자의 둘째 녹음 | 1.400초 | 20 | 0.320초 |

같은 시드와 영어 입력을 유지했다. 실제 등록 벡터 둘의 코사인 유사도는 0.9479였고, 두 파형은 길이부터 달랐다. 같은 사람도 다른 문장을 읽어 얻은 유한한 녹음 두 개에서 완전히 같은 조건을 얻지는 못했다. 세 실행에서 `measured.wav`의 바이트는 모두 같았다. 실제 녹음에서 추출한 Mel을 보코더에 넣는 경로에는 등록 벡터가 관여하지 않기 때문이다. 조건을 바꿨는데 이 파일까지 달라졌다면 입력 원음, 특징 추출, 보코더 또는 실행 환경도 바뀌었는지 먼저 확인한다.

### 같은 요청을 두 등록 음성으로 만들면

사용자가 “컵 두 개를 원한다”는 새 문장을 만든다고 하자. 보관해 둔 녹음에는 그 문장이 없다. 입력 문장을 정확히 읽는가, 등록한 음성과 얼마나 비슷한가, 사용자가 이 음성을 택하는가는 각각 다른 질문이다. 첫 둘에는 기계로 관측할 수 있는 양이 있고 셋째에는 사용자의 응답이 필요하다. 이번에는 앞 실습보다 긴 *i want two cups*로 앞의 두 질문을 실제로 나란히 시험한다.

23장에서 만든 상수 조건 `two-cups/predicted.wav`를 기준으로 둔다. 동일한 텍스트와 모델 버전, 시드, 보코더를 사용하고 이 장에서 만든 화자 벡터만 바꾼다. 두 등록은 같은 사람의 서로 다른 독일어 녹음이다. 참조 화자가 영어 목표 문장을 말한 원음은 이 실험에 없다.

```sh
uv run --locked --group asr python tools/vocoder_pair.py 2_jackson_0.wav "i want two cups" cups-first --speaker-vector voice-1.npy
uv run --locked --group asr python tools/vocoder_pair.py 2_jackson_0.wav "i want two cups" cups-second --speaker-vector voice-2.npy
```

세 WAV를 23장의 받아쓰기 도구로 비교한다. 첫 번째 등록과 두 번째 등록을 사용한 파형은 길이가 16,384표본으로 같지만 정수 PCM을 대조하면 16,359표본이 서로 다르다. 그럼에도 두 인식기는 등록 조건 두 개에서 모두 네 단어를 맞혔다. 즉, 이 경우에는 파형이 달라졌는데도 인식 문장은 보존됐다.

| 합성 조건 | 16 kHz 길이 | Zipformer의 단어 편집 수 / 4 | Whisper의 단어 편집 수 / 4 |
|---|---:|---:|---:|
| 23장의 상수 벡터 | 0.896초 | 2 | 0 |
| 첫 등록 녹음에서 얻은 벡터 | 1.024초 | 0 | 0 |
| 둘째 등록 녹음에서 얻은 벡터 | 1.024초 | 0 | 0 |

표에서 0은 요청한 영어 네 단어에 대해 해당 인식기의 전사가 일치했다는 뜻이다. 모두 맞힌 두 음성 중 어느 쪽이 더 본인 목소리처럼 들릴까? 이번에는 21장의 WavLM 화자 검증기를 연다. 각 등록 **원음**과 각 합성 WAV를 이 검증기에 따로 넣고 단위 벡터로 정규화한 다음 내적을 구한다. 합성기에 넘긴 512차원 SpeechBrain 조건 벡터와 검증기가 새로 추출한 WavLM 벡터 사이의 내적은 계산하지 않는다. 서로 다른 학습에서 정한 좌표이기 때문이다.

```python
from pathlib import Path
import sys
import torch

sys.path.insert(0, "tools")
from speaker_pairs import load_encoder, normalized_embedding, signal

files = ["enrollment-1.wav", "enrollment-2.wav", "two-cups/predicted.wav",
         "cups-first/predicted.wav", "cups-second/predicted.wav"]
torch.set_num_threads(2)
with torch.inference_mode():
    front, verifier = load_encoder()
    vectors = torch.cat([normalized_embedding(signal(Path(p)), front, verifier)
                         for p in files])
    print(vectors[:2] @ vectors[2:].T)
```

| 검증 기준 원음 | 상수 조건 출력 | 첫 등록 조건 출력 | 둘째 등록 조건 출력 |
|---|---:|---:|---:|
| 첫 등록 원음 | 0.6640 | 0.7419 | 0.7387 |
| 둘째 등록 원음 | 0.7670 | 0.8819 | 0.8686 |

둘째 원음을 기준으로 읽어 보자. 그 원음에서 직접 얻은 조건으로 만든 합성음의 값은 0.8686인데, **첫째** 원음에서 얻은 조건으로 만든 합성음은 0.8819다. 등록 파일을 그대로 조건 추출에 사용해도 별도의 검증기에서 자기 조건이 반드시 1등이 되는 것은 아니다. 두 원음은 같은 사람에게서 왔고, 참조는 독일어, 생성한 문장은 영어이며, 측정에 사용한 발화 수도 적다. 이 작은 차이를 근거로 등록 파일 하나를 자동 폐기하거나 사용자의 선택을 대신할 수 없다. [등록 원음 해시와 측정 결과](https://github.com/wp230/speech-ai-engineering/blob/main/experiments/voice-condition.json)

**시연 기록** 받아쓰기의 단어 편집 수, 비교에 사용한 원음 이름, 화자 검증 점수를 각각 적는다. 그다음 편집기에서 두 출력을 순서를 가린 채 들어 보고 사용할 쪽을 선택한다. 참여자가 아직 없다면 마지막 항목은 관측 대기로 둔다. 기계 점수는 어떤 두 출력을 사람에게 들려줬는지 추적하는 자료로도 쓸 수 있다.

### 무엇을 들려줄지 고르고 등록을 지우기

30장의 로컬 화면에서 **합성 결과 두 개 비교하기**를 연다. 조건 1에는 `two-first/predicted.wav`, 조건 2에는 `two-second/predicted.wav`를 고른다. ‘순서 섞어 듣기’를 누르면 어떤 등록 조건인지 표시하지 않고 A와 B를 재생할 수 있다. 들린 차이를 적고 다시 사용할 출력 하나 또는 ‘판단 보류’를 고른 뒤 ‘조건 확인’을 누른다. 파일 이름이 둘 다 같아도 조건 번호로 어느 등록에서 왔는지 대조할 수 있다. ‘비교 지우기’는 이번 청취 메모와 브라우저에서 연 오디오 참조를 비운다.

등록을 철회하는 실습에서는 **자신이 이 실습에서 만든** `enrollment-1.wav`와 `voice-1.npy`를 작업 폴더에서 지운 뒤 첫 등록 조건으로 합성을 다시 시도한다. 벡터를 찾지 못해 생성할 수 없어야 한다. 이미 만든 `two-first/predicted.wav`는 여전히 독립된 파일이어서 따로 보관하거나 지울 수 있다. 이 예제는 화자마다 모델을 재학습하지 않기 때문에 등록 벡터를 없애는 동작과 공용 모델 가중치를 지우는 동작을 혼동할 필요가 없다. 원본, 파생 벡터, 이미 전달된 출력 중 어느 것에 접근권이 남는지 설명하는 일도 음성 보존 시스템 설계의 일부다.

**결과 해석** 표의 길이와 벡터 유사도는 직접 측정한 값이다. 어느 버전이 본인 목소리처럼 들리는지, 어느 음성이 의사소통에 더 편한지는 이 수치에서 정해지지 않는다. 듣는 사람이 비교 화면에서 적은 관찰을 그 사람의 선택으로 남긴다.
