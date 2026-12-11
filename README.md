# 음성 AI 엔지니어링

권현석 저, 디지털 신호처리에서 발화 보조와 재활공학까지

[최신 집필 검토본 PDF](https://wp230.github.io/speech-ai-engineering/speech-ai-engineering.pdf) / [첫 전권 검토본 보관본](https://github.com/wp230/speech-ai-engineering/releases/tag/full-draft-preview) / [M1 시범 절 보관본](https://github.com/wp230/speech-ai-engineering/releases/tag/m1-preview)

[웹 교재 읽기](https://wp230.github.io/speech-ai-engineering/) / [발화 보조 실습](manuscript/aac.md)

[전체 목차](목차.md) / [집필 마일스톤](마일스톤.md)

[집필 가이드](집필과-검증.md)

## d2lbook과 Sphinx로 집필하기

새 원고는 `manuscript/` 아래의 Markdown 파일을 편집한다. `index.md`의 toc 블록이 독서 순서를 정한다. 실행할 셀에는 `{.python .input}`을 붙인다. 새 장은 같은 폴더에 추가하고 toc에 파일 이름을 올린다.

Ubuntu 또는 WSL의 Linux 파일시스템에 저장소를 복제하고 uv와 Pandoc 2.x를 설치한 뒤 다음 명령을 실행한다.

```sh
uv run --locked --group d2l d2lbook build html
```

`_build/html/index.html`에서 읽는다. GitHub Actions의 D2L HTML 작업에서도 빌드한 사이트 전체를 내려받을 수 있다. PDF도 같은 Markdown 원고와 목차 순서를 사용한다.

## 대표 절

- [5장 FFT](manuscript/fft.md) — 25밀리초 관찰에서 210 Hz가 어떤 눈금에 나타나는가?
- [13장 CTC](manuscript/ctc.md) — 세 프레임에서 같은 글자 두 개가 나올 확률은 얼마인가?
- [20장 발화 속도](manuscript/rate.md) — 쉼 경계만 바꾸면 어느 측정값이 달라지는가?

## 직접 읽고 실행하기

Quarto 1.11.9, uv, Noto Sans CJK KR 글꼴을 설치한 뒤 저장소 루트에서 실행한다. GitHub Actions는 Ubuntu CPU 환경에서 동일한 원고의 단언문과 두 출력 형식을 검사한다.

```sh
uv sync --locked --python 3.11
uv run --locked python tools/review_pdf.py
```

인쇄 검토본은 `_book/speech-ai-engineering.pdf`다. 실습에서는 손으로 검산할 합성 신호, FSDD의 숫자 발화, FLEURS의 한국어 낭독과 독자가 직접 녹음한 WAV를 사용한다. 15장의 실제 인식기 비교와 30장의 로컬 앱은 `uv run --locked --group asr`로 실행한다. 외부 독자의 독립 검토와 재활 전문가 감수는 대기 중이다.


웹 교재의 기본 CSS는 [smolix/d2l-neu의 원본](https://github.com/smolix/d2l-neu/blob/e1227f2b2fae26199e33f27219bfd80589c918c5/_d2l-style.css)을 사용한다. speech-book.css는 같은 프로젝트의 Quarto 테마를 Sphinx 구조에 맞게 옮긴 파일이다. 두 스타일의 출처는 smolix/d2l-neu 기여자이며 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)을 따른다.



