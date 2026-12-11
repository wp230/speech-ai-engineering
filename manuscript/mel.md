# 7장 모델 입력의 한 열에서 원음을 다시 찾을 수 있을까?

6장의 한 프레임에 201개 주파수 눈금이 있다. 이웃한 눈금의 전력을 삼각형 가중치로 더하면 몇 개의 대역으로 요약할 수 있다. 아래에서는 HTK Mel 눈금에서 등간격인 점을 Hz로 되돌려 삼각형의 경계를 잡는다. 대역 면적 정규화는 끄고 자연로그를 취한다. 필터의 종류, 패딩, 로그 밑이 다르면 같은 녹음으로도 값이 달라진다. [librosa Mel 필터의 htk 및 norm 옵션](https://librosa.org/doc/latest/generated/librosa.filters.mel.html)

```{.python .input}
import os
import wave
import librosa
import numpy as np

fs = 16000
x = np.sin(2*np.pi*200*np.arange(fs)/fs)
if os.environ.get('SPEECH_WAV'):
    with wave.open(os.environ['SPEECH_WAV'], 'rb') as src:
        if (src.getnchannels(), src.getsampwidth()) != (1, 2):
            raise ValueError('Expected mono 16-bit PCM WAV')
        fs = src.getframerate()
        x = np.frombuffer(src.readframes(src.getnframes()), dtype='<i2') / 32768
width, hop, bands = 400, 160, 24
if len(x) < width:
    raise ValueError('Record at least 400 samples')
frames = np.lib.stride_tricks.sliding_window_view(x, width)[::hop]
window = np.hanning(width)
power = abs(np.fft.rfft(frames*window, axis=1))**2
edges_mel = np.linspace(0, 2595*np.log10(1+fs/1400), bands+2)
edges = 700*(10**(edges_mel/2595)-1)
freq = np.fft.rfftfreq(width, 1/fs)
filters = []
for left, center, right in zip(edges, edges[1:], edges[2:]):
    filters.append(np.maximum(0, np.minimum((freq-left)/(center-left),
                                            (right-freq)/(right-center))))
features = np.log(np.maximum(np.asarray(filters) @ power.T, 1e-10))
reference = librosa.feature.melspectrogram(y=x, sr=fs, n_fft=width, hop_length=hop,
    window=window, center=False, n_mels=bands, htk=True, norm=None, dtype=np.float64)
np.testing.assert_allclose(features, np.log(np.maximum(reference, 1e-10)), atol=1e-7)
k = len(frames)//2
print(features.shape, (k*hop/fs, (k*hop+width)/fs))
```

출력 행은 Mel 대역이고 열은 시간이다. 마지막 두 수는 가운데 열이 참조하는 원음 구간의 시작과 끝(끝은 미포함)이다. 이 계산에서는 양끝을 패딩하지 않고 완전한 프레임만 사용한다. 실제 표본율을 읽었으므로 400표본이 차지하는 시간은 파일마다 달라질 수 있다.

**연습** 3장에서 만든 WAV 경로를 `SPEECH_WAV`로 지정해 셀을 실행한다. 출력한 구간을 음성 편집기에서 선택해 듣고 청취 전사에 표시한다. 로그 Mel의 한 열이 단어 하나를 의미한다고 가정했을 때 어디서 문제가 생기는지 설명하자.

## 내 문장의 한 프레임 듣기

“국물이 뜨거워요”를 한 번 녹음하고 모노 16비트 PCM WAV로 저장한다. 먼저 ‘국물’이 들리는 시간을 초 단위로 어림잡는다. 저장소 루트에서 아래 명령을 실행하고 0.2를 자신의 시각으로 바꾼다. 결과 폴더는 새 이름을 쓴다.

```sh
uv run --locked python tools/inspect_recording.py my-sentence.wav my-analysis --time 0.2
```

이 명령은 4장과 7장에 인쇄한 Python 셀을 그대로 실행한다. 출력 폴더의 `log-mel.npy`에는 문장 전체의 특징이, `frame.json`에는 선택한 열의 번호와 시작 및 끝 표본이 들어 있다. `frame.wav`는 그 열에 해당하는 원음 표본을 잘라 낸 파일이다. 25 ms만으로 단어를 판별하기 어렵다면 문장 전체로 돌아가 앞뒤를 들어 보자. 시간 구간을 찾는 데 성공하는 것과 그 안의 음소를 알아듣는 일은 서로 다른 과제다.
