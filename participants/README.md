# 참가 시스템 만들기

## 빠른 시작

설정 파일 하나로 실행부터 채점까지 됩니다. 순위가 계산되는 방식과 같은 안내는 [챌린지 페이지](https://ekgp525.github.io/asr-challenge/#howto)에도 있습니다.

```bash
# 1. 저장소와 평가셋 (평가 음성은 Hugging Face에 공개, 약 1 GB)
git clone https://github.com/ekgP525/asr-challenge && cd asr-challenge
pip install -r requirements.txt            # Qwen3-ASR, faster-whisper 포함. Transformers 5.x가 필요한 인식기는 별도 환경(아래 'Qwen3-ASR이 아닌 인식기')
hf download ekgP115/campusvoice-rt-eval --repo-type dataset --include manifest.jsonl audio.tar.gz --local-dir data/eval
tar -xzf data/eval/audio.tar.gz -C data/eval

# 2. 설정 파일: 기존 것을 복사해 system_id와 바꿀 부분(model, endpointer, asr)만 고친다
cp participants/S1.json participants/MY1.json

# 3. 실행과 채점 (GPU 없이 흐름만 보려면 첫 명령에 --mock --limit 20)
python baseline/run_qwen3_asr.py --config participants/MY1.json --manifest data/eval/manifest.jsonl --audio-root data/eval --out-dir runs/MY1
python evaluation/evaluate.py --config participants/MY1.json --manifest data/eval/manifest.jsonl \
    --predictions runs/MY1/predictions.jsonl --latency runs/MY1/latency.jsonl --env runs/MY1/environment.json --hardware "측정한 GPU 이름"
```

4. Pull Request로 설정 파일, 추가한 코드, 결과 JSON(`results/MY1.json`)을 올립니다. 새로 학습한 가중치는 내려받을 수 있는 주소와 sha256을 함께 적습니다. 주최 측이 같은 설정과 가중치로 NVIDIA L4에서 다시 측정해 리더보드에 반영합니다.

지켜야 할 것은 두 가지입니다. 평가셋을 학습이나 체크포인트 선택에 쓰지 않습니다. 엔드포인터는 오디오와 인식 결과만 보고, manifest의 정답 시각이나 잡음 조건을 읽지 않습니다. 주최 측이 공개한 모델(`ekgP115/campusvoice-rt-*`)과 종료 판별기(`participants/eot_v1.pt`), 학습셋 생성 스크립트는 그대로 써도 됩니다.

아래는 인터페이스와 각 단계의 자세한 설명입니다.

참가 시스템은 **ASR + 엔드포인터** 한 쌍입니다. 둘 다 바꿔도 되고 한쪽만 바꿔도 됩니다. 측정은 베이스라인과 같은
시뮬레이터(`evaluation/stream_sim.py`)로 하며, 엔드포인터의 연산 시간도 같은 가상 시계에 더해집니다.

## 1. ASR

`evaluation/stream_sim.py`의 인터페이스를 구현합니다.

- 오프라인: `transcribe(audio, sample_rate) -> str`. 엔드포인터가 종료를 검출한 시점까지의 오디오를 한 번에 받습니다.
- 스트리밍: `reset()`, `push(chunk, sample_rate) -> 부분결과 | None`, `finalize() -> str`. 0.5초 청크가 이어 들어오고,
  종료 검출 뒤 `finalize()`가 호출됩니다.

`baseline/run_qwen3_asr.py`의 `QwenOffline` / `QwenStreaming`이 예시입니다. 다른 모델을 쓰려면 같은 모양의 클래스를
만들고 러너에서 생성하도록 바꾸거나, 러너를 복사해 쓰면 됩니다.

## 2. 엔드포인터

기본값은 모든 베이스라인이 쓴 Silero VAD(threshold 0.5, min silence 500 ms)입니다. 설정 파일의 `endpointer` 키로 바꿉니다.

```jsonc
// 기본값 (생략 가능)
"endpointer": "default"

// Silero 파라미터만 조정
"endpointer": {"type": "silero", "vad": {"min_silence_duration_ms": 350, "threshold": 0.6}}

// 직접 구현
"endpointer": {"type": "custom", "module": "participants.energy_endpointer", "class": "EnergyEndpointer",
               "params": {"min_silence_ms": 400, "snr_db": 6.0}}
```

직접 구현하는 클래스는 `__init__(self, cfg, params, system)`, `reset()`, `feed(chunk) -> {"start", "end_detect"}`를
가집니다(`participants/energy_endpointer.py` 참고). `system`은 같이 돌아가는 ASR 객체라, 부분결과를 보고 종료를
판단하는 식의 결합도 가능합니다(같은 청크에서는 `feed()`가 `push()`보다 먼저 호출됩니다).

지켜야 할 것:

- `end_detect`는 **그 판단에 쓴 마지막 오디오의 위치**여야 합니다. 시뮬레이터가 시계를 그 위치로 옮기므로, 아직 도착하지 않은
  오디오를 보고 판단한 것처럼 꾸밀 수 없습니다.
- 정답 `speech_end`는 manifest에 있지만 엔드포인터가 읽어서는 안 됩니다. 시뮬레이터는 오디오만 넘깁니다.
- 종료 검출 오차·조기 절단율이 시스템별로 리더보드에 실리므로, 공격적인 종료 판정은 지연을 줄이는 대신 조기 절단과 CER로 드러납니다.

## 3. 엔드포인터만 먼저 실험하기 (GPU 불필요)

종료 검출 성능은 ASR과 무관하므로 로컬 CPU에서 전체 평가셋(2,120개, 약 1분)을 돌려 볼 수 있다.

```bash
# 조건별 종료 검출 지연 p50/p90, 조기 절단, 미검출, 남는 지연 예산
python evaluation/endpointer_eval.py --spec default
python evaluation/endpointer_eval.py --spec '{"type":"silero","vad":{"threshold":0.8}}'
python evaluation/endpointer_eval.py --spec participants/S1.json --replay runs/B4/latency.jsonl --out runs/ep/S1.jsonl
# 기록된 시스템 실행(B1~B4)에 새 엔드포인터를 투영: 최종 지연 p90과 CER 추정
python evaluation/endpointer_whatif.py --ep runs/ep/S1.jsonl --run runs/B4
```

`--replay`는 기록된 부분결과를 재생해 텍스트를 읽는 엔드포인터(`system.text`)를 시험한다. 시작 검출이 베이스라인과 같을 때
정확하다. 설계 과정과 후보 비교는 [S1_design.md](S1_design.md)에 있다.

## 4. 실행·채점

```bash
python baseline/run_qwen3_asr.py --config participants/S1.json \
    --manifest data/eval/manifest.jsonl --audio-root data/eval --out-dir runs/S1
python evaluation/evaluate.py --config participants/S1.json --manifest data/eval/manifest.jsonl \
    --predictions runs/S1/predictions.jsonl --latency runs/S1/latency.jsonl \
    --env runs/S1/environment.json --hardware "NVIDIA L4"
python evaluation/make_leaderboard.py
```

`system_id`는 B1~B4와 겹치지 않게 짓습니다. 결과 JSON과 리더보드에 어떤 엔드포인터를 썼는지 기록됩니다.
GPU 없이 파이프라인만 확인하려면 `--mock --limit 20`을 붙입니다. Colab에서는 `SYSTEMS="S1 S2" bash scripts/colab_run_all.sh`로
`participants/<ID>.json`을 그대로 돌릴 수 있습니다(`notebooks/reproduce_colab.ipynb`).

## 이 레포의 참가 시스템

| ID | 구성 | 상태 |
|---|---|---|
| S1 | Qwen3-ASR-0.6B 스트리밍(디코드 청크 0.5 s) + `adaptive_silero.AdaptiveSileroEndpointer` | 측정 완료: 잡음 CER 17.20, 제약 통과 (당시 메인 순위 1위) |
| S2 | 위와 같은 엔드포인터 + Qwen3-ASR-1.7B | 측정 완료: 18.46, 0 dB 반복 루프 1건 |
| S1b | S1 + 미완결 대기 900 ms + 반복 가드(`postprocess.collapse_repeats`) | L4: noisy CER 16.01, p90 최대 0.886 s — 통과 |
| S3 | S1b + Zeroth/FLEURS train + 학습용 잡음으로 전체 파인튜닝한 0.6B (`data/scripts/build_train_set.py`, `scripts/colab_finetune.sh`, `notebooks/finetune_colab.ipynb`) | L4: noisy CER **13.75**(S1b 16.01)이지만 0 dB p90 1.0003 s로 제한을 0.3 ms 초과 → 순위 밖 (5절) |
| S3b | S3 + 미완결 대기 800 ms (`participants/S3b.json`) | L4: noisy CER **14.41**, p90 최대 0.941 s — 통과 (당시 1위; 재생 추정 14.19 / 0.938) |
| S5 | S3b 엔드포인터 + v4 학습셋(v3 + 학사 용어 TTS 음성 복제 2,000문장 + 그 잘린 쌍)으로 파인튜닝한 0.6B (`TRAIN_SET=v4 bash scripts/colab_pipeline.sh`, 모델 `ekgP115/campusvoice-rt-s3-0.6b-v4`) | L4: noisy CER **14.26**, p90 최대 0.939 s — 통과(당시 1위); 학사 세트 **8.38**(S1b 8.80, S3b 9.78)로 비순위 세트도 1위 (2026-12-06, 5절) |
| S5b | S5 + 종결어미 목록에 구어 어미 5개(야·어·해·줘·돼) 추가 (`extra_endings`, `participants/S5b.json`) | L4: noisy CER 14.32(S5 14.26), p90 최대 0.941 s — 통과; 뒤 여백 2.5 s 학사 세트(campus2) CER 8.40(S5와 같음), p90 최대 1.068 → 1.008 s로 0 dB만 8 ms 초과 (2026-12-07, 5절; 재생 추정 14.30 / 1.003) |
| S6 | S5 인식기 + W7b와 같은 학습한 종료 판별기(`eot_endpointer.EotEndpointer`; 0.98 이상이면 무음 400 ms에서 종료, 나머지는 W7b와 동일) | L4: noisy CER **11.68**(S5 14.26), p90 최대 0.840 s — 통과. 0 dB 조기 종료 14.4 → 8.0%, 종료 검출 지연 중앙값 0.52~0.53 → 0.40~0.42 s. 재생 추정 12.00 / 0.810 s (2026-12-10) |
| W1 | Whisper large-v3-turbo (faster-whisper, 오프라인) + S1 종료 임계값(텍스트 미사용, 무음 500 ms) | 잡음 평균 CER 18.22, 제약 통과 (p90 최대 0.91 s) |
| W2 | Whisper large-v3-turbo 청크 방식(버퍼 전체를 1 s마다 다시 인식) + S1 엔드포인터 | 잡음 평균 CER 14.97로 가장 낮지만 지연 초과 (p90 5 dB 1.002 s, 0 dB 1.034 s) |
| W3 | W2에서 미완결 문장 대기 700 → 600 ms | 잡음 평균 CER 16.37, 제약 통과. 0 dB p90이 0.997 s라 여유는 3 ms뿐이고, 일찍 자르는 발화가 늘어 W2보다 CER이 1.4 높다 |
| W4 | W3 + S3와 같은 학습셋(`train_v3.jsonl`)으로 전체 파인튜닝한 Whisper large-v3-turbo (`scripts/whisper_sft.py`, `scripts/colab_whisper_ft.sh`, `notebooks/finetune_whisper_colab.ipynb`). 학습 뒤 CTranslate2로 변환해 HF 레포에 올린다(가중치 공개: `ekgP115/campusvoice-rt-w4-turbo`) | 잡음 평균 CER 14.71로 모든 조건에서 W3보다 낮다(0 dB 27.72 → 24.38). 0 dB p90이 1.0019 s라 제약을 1.9 ms 넘는다. dev(엔드포인터 없는 비교)에서는 차이가 없었다(4.05 → 4.12) |
| W4b | W4에서 완결 문장 대기 500 → 480 ms, 미완결 문장 대기 600 → 620 ms. W4의 부분결과를 재생한 추정(`endpointer_eval.py --replay runs/W4/latency.jsonl`, `endpointer_whatif.py`; 600 ms 재생은 실측 p90 1.002 s, CER 14.69를 재현): 미완결 대기만 줄이면 560 ms에서 CER 15.38 / p90 0.996 s, 500 ms에서 16.76 / 0.985 s로 지연은 거의 안 줄고 CER만 오른다. 종료 후 최종 디코드(버퍼 전체 재인식)가 p90 0.40 s라서다. 완결 대기를 480 ms로 줄이면 600 ms에서 15.07 / 0.979 s, 620 ms에서 14.35 / 0.979 s, 650 ms에서 14.22 / 0.984 s, 680 ms 이상은 제약 초과(1.006 s) | 실측: 잡음 평균 CER 14.08(W4 14.71), 0 dB p90 1.0044 s로 제약을 4.4 ms 넘는다. 재생 추정(0.979 s)보다 25 ms 길었다. 10 dB·5 dB p90도 W4보다 0.02~0.03 s 늘어, 이 여유 폭에서는 재생 추정으로 대기값을 고를 수 없다 |
| W6 | W4 가중치로 최종 디코드를 생략하는 청크 방식(`asr_models.FasterWhisper`의 `reuse_partial_ms`). 부분 인식을 0.5 s마다 하고, 엔드포인터가 종료 직전 무음 길이(`trailing_silence`)를 알려 주면 마지막 부분 인식이 그 무음을 64 ms 이상 들은 경우 그 텍스트를 최종 결과로 쓴다. W4의 종료 후 꼬리(최종 디코드 중앙값 0.24 s, p90 0.40 s)를 없애고 그만큼 미완결 문장 대기를 800 ms로 늘린다 | 잡음 평균 CER 12.27, 제약 통과(p90 최대 0.842 s). W4 대비 p90은 조건마다 0.16~0.19 s 줄었고(p50 0.74~0.77 → 0.53~0.56 s), CER은 모든 조건에서 낮다(clean 8.50 → 6.18, 0 dB 24.38 → 21.29). 0 dB 조기 종료는 19.3 → 15.3%. 디코드가 두 배라 RTFx는 7.0 → 4.0 |
| W7b | W4 인식기 + 학습한 종료 판별기(`eot_endpointer.EotEndpointer`, 분류기 `eot_v1.pt`). 무음 250 ms에서 분류기가 최근 3 s의 소리로 종료 확률을 내고 192 ms마다 다시 낸다. 0.98 이상이면 무음 300 ms에서 종료, 0.3 이하이면 최대 2.5 s 대기, 그 사이는 종결어미 규칙(500/800 ms). 분류기는 Whisper-tiny 인코더 + 주의 풀링(7.7 M)이고 Zeroth·FLEURS train + 학습용 잡음으로 만든 판단 지점 18.9만 개로 학습(`scripts/colab_eot.sh`) | 잡음 평균 CER **9.03**, 제약 통과(p90 최대 0.971 s, 여유 29 ms). W4 대비 0 dB 조기 종료 19.3 → 8.7%, 종료 검출 지연 중앙값 0.49~0.52 → 0.30~0.35 s. 재생 추정 9.09 / 0.931 s |
| W8 | W6 인식기(부분 인식 0.5 s마다, 최종 디코드 생략) + W7b와 같은 엔드포인터 | 잡음 평균 CER **9.17**, 제약 통과(p90 최대 0.832 s). W6(12.27 / 0.842 s)와 인식기가 같고 엔드포인터만 다르다 |
| W8b | W8에서 종료 기준 확률 0.98 → 0.995, 대기 기준 0.3 → 0.5, 미완결 문장 대기 800 → 1000 ms (`participants/W8b.json`). W8의 지연 여유를 대기에 쓴다 | 잡음 평균 CER **8.69**, 제약 통과(p90 최대 0.901 s). W8 대비 0 dB 조기 종료 8.7 → 6.6%, 0 dB CER 15.66 → 14.89. W8 기록 재생 추정 8.40 / 0.943 s |
| W5 | W4와 같은 가중치를 오프라인(W1 설정)으로 실행. 지연 여유가 있는 쪽(W1 p90 최대 0.91 s) | 잡음 평균 CER 16.72, 제약 통과(p90 최대 0.896 s). 모든 조건에서 W1보다 낮다(0 dB 28.91 → 26.07). 엔드포인터가 같아 조기 종료 비율과 지연은 W1과 같다 |
| V1 | Voxtral Mini 4B Realtime (Transformers, 스트리밍, 전사 지연 480 ms) + S1 엔드포인터 | 잡음 평균 CER 22.97, 지연 초과 (p90 최대 2.65 s). L4에서 실시간을 따라가지 못함(RTFx 1.5) |
| N1 | Nemotron 3.5 ASR Streaming 0.6B (Transformers, 스트리밍, ko-KR 프롬프트, 560 ms 청크) + S1 엔드포인터 | 잡음 평균 CER 20.25, 제약 통과 (p90 최대 0.93 s). 0 dB CER 35.1로 잡음에 약함 |
| S0 | 예시 설정(에너지 엔드포인터 템플릿) | 결과 아님 |

### Qwen3-ASR이 아닌 인식기 (W1, W2, V1, N1)

설정에 `"asr": {"module": "participants.asr_models", "class": "FasterWhisper", "params": {...}}`를 넣으면 실행 스크립트가
Qwen 대신 그 클래스를 `cls(cfg)`로 만든다(`participants/asr_models.py`). 클래스는 설정의 `mode`에 맞는 1절의 인터페이스를 구현한다.

| ID | 모델 | 구조 | 방식 |
|---|---|---|---|
| W1 | Whisper large-v3-turbo (`deepdml/faster-whisper-large-v3-turbo-ct2`, MIT) | 인코더-디코더, 입력을 30 s로 패딩 | 오프라인 |
| W2 | 같은 모델 | 같음 | 청크(오프라인 모델을 반복 호출) |
| V1 | Voxtral Mini 4B Realtime (`mistralai/Voxtral-Mini-4B-Realtime-2602`, Apache-2.0) | 인과적 오디오 인코더 + 3.4B LLM, 80 ms마다 토큰 하나 | 스트리밍 |
| N1 | Nemotron 3.5 ASR Streaming (`nvidia/nemotron-3.5-asr-streaming-0.6b`, OpenMDW-1.1) | 캐시 인지 FastConformer + RNN-T | 스트리밍 |

- **W1**은 오프라인이라 종료 검출 뒤 발화 전체를 한 번에 인식하고, 그 추론 시간이 최종 지연에 그대로 더해진다. 부분결과가
  없으므로 엔드포인터는 S1의 종료 임계값만 쓰고 무음 500 ms로 고정했다.
- **W2**는 W1과 같은 모델을 청크 방식으로 돌린다: 들어온 오디오 전체를 `decode_every_sec`(1 s)마다 다시 인식해 부분결과를 내고,
  종료 검출 뒤 한 번 더 인식한 것이 최종 결과다. 부분결과가 생기므로 S1의 엔드포인터를 그대로 쓴다.
- **V1, N1**은 스트리밍이고 부분결과(`system.text`)가 있으므로 S1의 엔드포인터를 그대로 쓴다. S1과 인식기만 다르다.
  Transformers의 스트리밍 API(`generate(input_features=<멜 청크 제너레이터>)`)를 `push()/finalize()`로 감쌌다: `push()`는 지금까지
  들어온 오디오로 채워지는 모델 청크를 넘기고, 모델이 다음 청크를 요청할 때 돌아온다. 그래서 push에 청구되는 시간이 모델이 그
  오디오에 쓴 시간이다.
- V1의 전사 지연은 모델 기본값 480 ms다(`tekken.json`의 `transcription_delay_ms`). 모델 카드는 끝에 무음 패딩을 붙여 지연 뒤에
  남은 텍스트를 내보내는데, 여기서는 엔드포인터가 finalize 전에 이미 500 ms 이상의 비음성을 흘려보냈으므로 `right_pad_ms`를
  240으로 줄였다. 패딩 80 ms마다 LLM 한 스텝이 최종 지연에 더해진다. 문장 끝이 잘리면 이 값을 키운다.
- N1의 `num_lookahead_tokens`는 0/1/6/13 (청크 80/160/560/1120 ms) 중 6이다. 청크가 클수록 정확하지만 부분결과가 그만큼 늦다.
  finalize는 마지막 청크를 0으로 채워 한 번 더 돌린다.

#### 비교 축: 오프라인 모델 + 청크 vs 네이티브 스트리밍

| 그룹 | 시스템 | 스트리밍을 만드는 방법 |
|---|---|---|
| 오프라인 모델 + 청크 | B3, B4, S1, S2 (Qwen3-ASR), W2 (Whisper) | 전체 문맥으로 학습된 모델에 지금까지의 오디오를 반복해서 넣는다 |
| 네이티브 스트리밍 | V1 (Voxtral Realtime), N1 (Nemotron) | 미래를 제한적으로만 보도록 학습된 모델이 오디오를 한 번만 지나간다 |

잡음이 심해질수록 두 그룹의 차이가 어떻게 변하는지를 본다. 지표는 CER, 첫 부분결과 시간(`first_partial`), 최종 지연(p50/p90),
RTFx이고 모두 `evaluation/evaluate.py`가 낸다. 여기에 **배치 대비 스트리밍 손실 비율**을 더한다: 같은 가중치의 스트리밍 CER을
오프라인 CER로 나눈 값으로, 1.0이면 스트리밍으로 잃는 정확도가 없다.

```bash
python evaluation/stream_factor.py        # B3:B1, B4:B2, W2:W1, V1:V0, N1:N0 중 결과가 있는 쌍
```

V0, N0은 이 비율의 분모로 쓰는 참조 설정이다(V1, N1과 같은 가중치를 종료 검출 뒤 한 번에 인식, 엔드포인터는 W1과 동일).
측정된 Qwen 쌍은 clean 1.11~1.12, 0 dB 1.17~1.18로, 잡음이 심할수록 스트리밍 손실이 커진다.

W2:W1(잡음 평균 0.82)과 N1:N0(0.85)은 1보다 작게 나왔는데, 스트리밍이 더 정확하다는 뜻이 아니다. Qwen 쌍은 양쪽이 같은
기본 엔드포인터를 쓰지만, 이 두 쌍은 엔드포인터가 다르다: 오프라인 쪽(W1, N0)은 부분결과가 없어 무음 500 ms 고정이라 0 dB에서
22.9%를 일찍 자르고, 스트리밍 쪽은 부분결과를 보고 더 기다려 16.3~18.9%만 자른다. 이 두 쌍의 비율은 인식기와 엔드포인터를
합친 시스템 단위의 차이로만 읽는다.

V1, N1은 Transformers 5.13 이상(Python 3.10 이상)이 필요하고 qwen-asr은 4.x에 묶여 있으므로, **Qwen 측정과 다른 런타임**에서 돌린다.

```bash
pip install faster-whisper                                   # W1: qwen-asr 환경에 추가해도 된다
SYSTEMS="W1 W2" bash scripts/colab_run_all.sh

pip install -U "transformers>=5.13" "mistral-common[audio]" silero-vad==6.2.3 soundfile librosa   # V1, N1: 새 런타임
SYSTEMS="V1 N1 V0 N0" bash scripts/colab_run_all.sh
```

## 5. 모델 적응 (S3)

학습 데이터는 평가셋과 겹치지 않아야 한다. 음성은 Zeroth·FLEURS의 **train** split(평가셋은 test), 잡음은 평가셋 160클립을 제외한
FSD50K 클립(`data/noise_train_list.csv`), dev는 FLEURS **dev**다. 합성 방식(P.56 −26 dBov, 패딩, 클리핑 방지)은 평가셋과 같고
SNR은 −3~20 dB 연속, 15%는 clean이다.

```bash
python data/scripts/build_train_set.py noise --per-category 150
python data/scripts/build_train_set.py speech --workers 10           # data/train/train.jsonl (Qwen SFT 형식), dev/
python data/scripts/build_prefix_set.py align                          # 강제 정렬 단어 시각 (GPU)
python data/scripts/build_prefix_set.py cut --per-utt 1                # 잘린 오디오 쌍 + train_v3.jsonl
TRAIN=data/train/train_v3.jsonl RUN=v3 MODEL=Qwen/Qwen3-ASR-0.6B HF_REPO=<user>/campusvoice-rt-s3-0.6b bash scripts/colab_finetune.sh
```

학습은 Qwen3-ASR 공식 `finetuning/qwen3_asr_sft.py`(전체 파라미터 SFT)를 `scripts/sft_patched.py`로 감싸서 돌리고, 마지막
체크포인트를 HF 레포에 올려 `participants/S3.json`의 `model`로 지정한다.

### 1차 학습(2026-11-13)에서 배운 것

- **공식 collator의 라벨 마스크 버그.** Qwen3-ASR processor는 텍스트를 기본으로 *왼쪽* 패딩하는데 공식 collator는 오른쪽 패딩을
  가정하고 `labels[:, :prefix_len]`만 가린다. 길이가 섞인 배치에서는 짧은 행의 프롬프트 꼬리(오디오 placeholder 토큰 포함)가
  정답으로 남는다. 기본 모델 loss가 단일 행 0.37, Zeroth 8행 배치 12.8, 학습 시작 50이었던 이유. 그 결과 2 epoch 뒤 모델은 더
  나빠졌다(dev 오프라인 noisy CER 6.58 vs 기본 5.87). `scripts/sft_patched.py`가 오른쪽 패딩 + attention mask 기반 마스크로 고친다.
- **완결 문장만 학습하면 스트리밍이 무너진다.** qwen-asr 스트리밍은 0.5 s마다 "지금까지의 부분 오디오"를 전사하고 앞부분을 확정한다.
  완결 문장만 본 모델은 2 s 조각에도 문장을 지어서 끝맺고(기본: "이제 과학적 데이터가." / 학습 후: "이제 과학적 데이터가 거리"),
  그 환각이 확정되어 dev 스트리밍 CER 57.8%(기본 9.7%)가 됐다. 대책: 강제 정렬(Qwen3-ForcedAligner)로 단어 시각을 얻어
  **잘린 오디오 + 그 시점까지의 텍스트** 쌍을 학습셋에 섞는다(아래 3차 학습).

### 2차 학습(2026-12-04, L4, collator 수정)에서 확인한 것

- collator 수정은 맞았다. 첫 배치 라벨이 정답 텍스트 + `<|im_end|>`만 남고(`[sft_patched]` 로그), 시작 loss 3.8(1차 50),
  eval_loss 0.177 → 0.175. **오프라인 dev noisy CER 5.35%로 기본 0.6B(5.87%)보다 좋아졌다**(clean 2.00, snr0 10.60).
- 그런데 **스트리밍 dev CER은 92.3%**(1차 57.8%, 기본 S1b 9.9%)로 더 나빠졌다. 예측을 보면 첫 0.5~1 s 조각에 오디오와 무관한
  완결 문장("이런 식으로 계속해서 데이터를 수집하고 분석해 나가고 있습니다.")을 지어내고, 그것이 확정 접두로 굳어 뒤까지 끌고 간다.
  같은 GPU에서 S3 측정이 S1b의 5배(2 h 37 m vs 30 m) 걸린 것도 생성이 길어졌다는 증거다. 학습이 제대로 될수록 "문장을 끝까지
  쓰는" 사전이 강해지므로 완결 문장만으로는 스트리밍 모델을 만들 수 없다는 결론.
- 운영 교훈: `--resume 1`을 기본으로 두면 같은 출력 폴더의 끝난 체크포인트를 이어받아 0 step으로 끝나고 옛 가중치를 다시 올릴 수
  있다. 이제 실행마다 `RUN` 태그 폴더를 쓰고 `RESUME=1`을 줄 때만 이어받는다.

### 3차 학습(v3): 잘린 오디오 쌍

`data/scripts/build_prefix_set.py`. `align`은 Qwen3-ForcedAligner-0.6B로 학습 발화의 단어 시각을 **깨끗한 원본 음성**에서 구해
lead 패딩(`speech_start`)만큼 밀고, 범위를 벗어나거나 역행하는 정렬은 버린다. `cut`은 발화마다 시뮬레이터와 같은 조건의 조각을
만든다: 시작은 발화 시작 직전(VAD 시작 흔들림 0~0.4 s), 길이는 0.5 s 청크의 정수배, 끝은 발화가 끝나기 전. 정답은 **끝이 cut −
0.1 s 이전인 단어까지의 원문**(없으면 빈 문자열, 모두 들렸으면 전체 문장). 원본 23.7k행 + 잘린 쌍 23.7k행을 섞어 `train_v3.jsonl`.
빈 정답 행은 "아직 알아들을 말이 없으면 쓰지 않는다"를 가르친다.

**결과(2026-12-05, A100, 47,436행, bs 16 × ga 4, lr 1e-5, 2 epoch, 1h 34m; silero-vad 6.2.3).** 스트리밍 붕괴가 사라졌다.
dev CER(%)과 S1b(기본 0.6B, 같은 엔드포인터)·2차 학습 비교:

| dev FLEURS | clean | snr20 | snr10 | snr5 | snr0 | noisy 평균 |
|---|---|---|---|---|---|---|
| S1b (기본 0.6B) 스트리밍 | 5.62 | 7.22 | 7.28 | 10.29 | 14.62 | 9.85 |
| S3 2차(v2) 스트리밍 | 81.24 | 115.6 | 77.44 | 79.91 | 96.4 | 92.34 |
| **S3 3차(v3) 스트리밍** | **2.26** | **2.92** | **5.05** | **5.68** | **13.99** | **6.91** |
| 기본 0.6B 오프라인 | | | | | | 5.87 |
| S3 2차(v2) 오프라인 | 2.00 | 2.38 | 3.17 | 5.24 | 10.60 | 5.35 |
| S3 3차(v3) 오프라인 | 1.87 | 2.20 | 3.10 | 4.75 | 11.03 | 5.27 |

- 스트리밍이 오프라인에 가까워졌다(6.91 vs 5.27). 발화 790개 중 S1b보다 10pt 이상 좋아진 것 69개, 나빠진 것 15개. CER 0인 발화가
  조건마다 1.5배(clean 61 → 91개).
- 환각(발화 CER > 50%)은 S1b 22개 → v3 10개. 남은 10개 중 7개는 오디오와 무관한 완결 문장 하나를 쓰고 끝낸 경우(snr0 4,
  snr10 2, snr20 1; "보고서는 미국의 중동 정책에…" → "아무튼 학생이 되는 데는 빈번한 교육이 필요하다고 생각한다."), 3개는 잡음
  속 오인식이다. 2차 때처럼 뒤까지 끌려가지는 않지만 잡음 첫 조각에서 문장을 지어내는 습관은 "빈 정답" 행만으로는 다 못 잡았다.
- 결과·예측·학습 로그는 HF `ekgP115/campusvoice-rt-s3-0.6b`의 `eval/v3/`에 있다(dev 측정은 A100이라 지연은 재지 않았다).
  리더보드 수치는 L4에서 `reproduce_colab.ipynb`로 다시 재야 한다.

**L4 공식 측정(2026-12-05, silero-vad 6.2.3).** 본 평가셋 2,120파일. S3 noisy CER **13.75%**(S1b 16.01, clean 5.48 vs 7.42),
조기 절단 0 dB 12.7%(S1b 13.9%), 수정률 0 dB 20.9%(35.1%), RTFx 9.6(같음). 그러나 최종 지연 p90이 0.94~0.95 s로 S1b(0.66~0.84)보다
길고 **0 dB에서 1.0003 s**라 제한(≤ 1.0 s)을 0.3 ms 넘겨 순위 밖이다.

- 원인은 모델 속도가 아니라 엔드포인터의 텍스트 규칙이다. 종료 후 계산 꼬리는 둘 다 p90 0.14 s. 차이는 종료 검출 대기: S3는
  미완결 대기(900 ms)가 발화의 12~17%에서 걸렸고 S1b는 3~9%였다. 잘린 쌍으로 학습한 S3는 들린 만큼만 쓰는 보수적인 부분결과를
  내므로(첫 부분결과 1.0 s vs 0.5 s, 조기 부분결과 0~1.9% vs 4.7~8.5%), 말이 끝난 직후의 부분결과가 종결어미로 끝나지 않은 채로
  남는 경우가 많다. 그 조심성이 CER을 낮춘 바로 그 성질이다.
- S3 자신의 부분결과를 재생(`endpointer_eval.py --replay runs/S3/latency.jsonl`)해 대기를 바꿔 본 추정(`endpointer_whatif.py`;
  재생은 실측을 p90 0~40 ms, CER 0.1 pt 안에서 재현):

  | 미완결 대기 | noisy CER 추정 | p90 최대 (0 dB) | 0 dB 조기 절단 |
  |---|---|---|---|
  | 900 ms (S3 실측) | 13.75 | 1.000 | 52 |
  | **800 ms (S3b)** | 14.19 | 0.938 | 61 |
  | 750 ms | 14.86 | 0.910 | 65 |
  | 700 ms | 15.40 | 0.859 | 69 |
  | 텍스트 규칙 끔(500 ms) | 19.28 | 0.769 | 97 |

  추정은 새로 잘리는 발화에 그 조건의 "잘린 발화 평균 CER"을 주므로 비관적이다. 800 ms를 S3b로 두고 L4에서 다시 잰다.

**S3b L4 실측(2026-12-06):** noisy CER 14.41(clean 6.39, 7.4/9.7/14.7/25.9), p90 0.87~0.94 s, 최대 0.941 s(0 dB) → 통과, 당시 1위(이후 S5가 1위).
재생 추정과의 차이는 CER 0.2 pt, p90 3 ms. 조기 절단 0 dB 14.6%(S3 12.7%)가 CER 0.7 pt의 값이다.

**학사 시나리오 세트(비순위, `results/campus/`, L4):** S1b noisy CER 8.80 / clean 3.40, S3b 9.78 / 5.66. 여기서는 파인튜닝한 쪽이
오히려 나쁘다. 학습셋이 낭독 문장(Zeroth·FLEURS)뿐이라 구어 질문·학사 용어에는 S1b의 범용 가중치가 더 맞는 것으로 보인다. v4
(학사 용어 TTS 학습 음성)가 노리는 지점이 정확히 여기다. 지연은 둘 다 p90 1.03~1.12 s로 제약을 넘는데, 원인은 텍스트 규칙이다:
시나리오 문장의 끝은 "~해?", "~야?", "~어?", "~줘" 같은 구어 어미가 많아 `looks_complete`의 종결어미 목록(다·요·까·죠…)에
없고, 그래서 미완결 대기가 발화의 27~35%에서 걸린다(종료 검출 p50 0.58~0.68 s). 구어 의문 어미를 목록에 넣는 것이 다음 후보지만
본 평가셋의 조기 절단이 늘 수 있으므로 재생으로 먼저 확인해야 한다.

### 4차 학습(v4) 재료: 학사 용어 TTS 학습 음성 (교수님 허용)

평가 시나리오 세트(학사 질문 100문장, Qwen3-TTS 프리셋 음색)와 **문장도 음색도 겹치지 않게** 만든다.

- 문장: `data/scripts/campus_train_sentences.py` → `data/campus_train_sentences.tsv`. 같은 10범주의 용어구 230여 개에 유형별
  질문 틀(시기·장소·절차·자격·가능 여부·서류·학점·금액 등)을 조합해 2,000문장(범주당 200). 평가 100문장과 정규화 문자열이
  같거나 문자 bigram Jaccard ≥ 0.5인 문장은 버린다. 숫자는 평가셋처럼 한글로 쓴다.
- 음성: `data/scripts/synth_tts_train.py`. `refs`가 Zeroth **train** 화자별로 3~8 s 발화 하나를 골라 참조로 쓰고, `synth`가
  Qwen3-TTS 1.7B **Base**(Apache-2.0)의 음성 복제로 문장을 읽힌다(화자는 문장마다 시드 기반 배정). 평가 세트의 프리셋 음색과는
  다른 수십 명의 음색이 나오고, Zeroth(CC BY 4.0)·Qwen3-TTS 라이선스로 공개에 문제가 없다. 합성본은 Whisper large-v3-turbo로
  역전사해 CER > 10%면 최대 3회 다시 합성하고 최선을 남긴다. Mac(mlx-audio, `--backend mlx`)과 CUDA(qwen-tts) 둘 다 지원.
- 혼합·잘린 쌍: `synth_tts_train.py mix`가 학습셋과 같은 패딩·SNR·clean 비율로 잡음을 섞어 `train_tts.jsonl`을 만들고,
  `build_prefix_set.py align/cut --manifest train_tts_manifest.jsonl`이 같은 방식으로 잘린 쌍을 만든다. `merge --merge train_v4`로
  원본 + 잘린 쌍 + TTS + TTS 잘린 쌍을 합친다. 평가는 본 평가셋과 학사 시나리오 세트(`results/campus/`) 양쪽에서 본다.

**v4 결과(2026-12-06, L4, 51,360행 = v3 47,436 + TTS 2,000 + TTS 잘린 쌍 1,924, bs 8 × ga 8, lr 1e-5, 2 epoch 1,606 step, 2h 37m;
eval_loss 0.174, v3 0.175).** 가중치는 `ekgP115/campusvoice-rt-s3-0.6b-v4`, 결과·예측·학습 로그는 v3 레포의 `eval/v4/`.
dev 측정은 파이프라인의 `--no-latency` 모드다: 엔드포인터와 0.5 s 청크 없이 전체 오디오를 한 번에 넣고 `finalize()`하므로
모델 자체의 비교이며, 지연이 걸린 L4 공식 수치(`results/`, `results/campus/`)와는 직접 비교할 수 없다(아래 S3b 5.45 vs 공식 9.78).

| dev CER(%) | clean | snr20 | snr10 | snr5 | snr0 | noisy 평균 |
|---|---|---|---|---|---|---|
| S3 3차(v3) 스트리밍 | 2.26 | 2.92 | 5.05 | 5.68 | 13.99 | 6.91 |
| **S5 (v4) 스트리밍** | 2.43 | 3.18 | 4.48 | 6.66 | 13.02 | **6.83** |
| S3 3차(v3) 오프라인 | 1.87 | 2.20 | 3.10 | 4.75 | 11.03 | 5.27 |
| S5 (v4) 오프라인 | 1.94 | 2.08 | 3.41 | 4.82 | 11.05 | 5.34 |
| 학사 세트 S3b(v3), 같은 조건 | 2.31 | 2.09 | 2.91 | 5.77 | 11.04 | 5.45 |
| **학사 세트 S5 (v4)** | **1.48** | **1.59** | **2.03** | **4.06** | **9.67** | **4.34** |

- 본 데이터(FLEURS dev)는 v3와 같다(스트리밍 6.83 vs 6.91, 오프라인 5.34 vs 5.27 — 모두 조건별 ±1 pt 안의 잡음). 학사 용어
  음성 3,900행을 더해도 낭독 문장 성능은 깎이지 않았다. 환각(발화 CER > 50%)은 v3 10개 → 7개.
- 학사 세트 500발화에서는 noisy 5.45 → 4.34(−20%), clean 2.31 → 1.48. CER 0인 발화 321 → 354개, 10 pt 이상 좋아진 발화 20개,
  나빠진 발화 5개. 고친 것은 노린 그 용어들이다: "학사 격고" → 학사경고, "유학 신청" → 휴학 신청, "수류" → 수료, 깨진 글자 → 학점.
  남은 오류는 "수강철회" → "수강 철도"처럼 학습 문장에 적게 나온 단어다. 평가 100문장은 학습 2,000문장과 겹치지 않고
  TTS 음색도 다르므로(평가: 별도 화자, 학습: Zeroth train 60화자) 문장·음색 암기가 아니라 용어 일반화다.

**S5 L4 공식 측정(2026-12-06, `reproduce_colab.ipynb`, silero-vad 6.2.3; `results/S5.json`, `results/campus/S5.json`, 원본은 HF `eval/l4/`).**

| L4 | noisy CER | clean | 20/10/5/0 dB | p90 (noisy 평균 / 최대) | 0 dB 조기 절단 | 0 dB 수정률 | RTFx |
|---|---|---|---|---|---|---|---|
| S3b (v3) | 14.41 | 6.39 | 7.4 / 9.7 / 14.7 / 25.9 | 0.927 / 0.941 | 14.6% | 20.8% | 9.6 |
| **S5 (v4)** | **14.26** | **6.19** | 7.2 / 9.7 / 14.6 / 25.6 | 0.921 / **0.939** | 14.4% | 20.3% | 9.8 |
| 학사 세트 S1b | 8.80 | 3.40 | 3.3 / 4.5 / 10.3 / 17.2 | 1.101 / 1.119 | | | |
| 학사 세트 S3b | 9.78 | 5.66 | 5.3 / 7.0 / 11.7 / 15.1 | 1.029 / 1.066 | | | |
| **학사 세트 S5** | **8.38** | 4.78 | 4.1 / 5.9 / 10.3 / 13.2 | 1.029 / 1.066 | | | |

- 본 평가셋: S5 14.26으로 S3b보다 0.15 pt 좋고 제약을 통과해 **순위 1위**(당시; 이후 W6이 1위). 발화 2,120개 중 CER 0은 783개로 S3b와 같고, 10 pt 이상
  좋아진 발화 30개, 나빠진 27개 — dev에서 본 대로 낭독 문장 성능은 v3와 같은 수준이고 차이는 잡음 안이다. 지연도 S3b와 같다
  (엔드포인터 동일, 종결어미 없이 끝나는 발화 비율 clean 3% → 0 dB 14%로 S3b와 1 pt 안).
- 학사 세트(비순위): 9.78 → **8.38**로 S1b(8.80)도 넘어 세 시스템 중 가장 좋다. 0 dB 15.1 → 13.2. CER 0인 발화 298 → 339개(S1b 278),
  환각(CER > 50%) 20 → 14개. S3b 대비 10 pt 이상 좋아진 발화 33개, 나빠진 6개. 고친 것은 노린 용어다: "개절하기" → 계절학기,
  "유학" → 휴학, "학사 격고" → 학사경고. v4 학습셋이 노린 지점에서 정확히 효과가 났다.
- S1b보다 나빠진 31개 발화는 거의 전부 쉼표 뒤의 조기 절단이다("수강정정 기간에 과목을 바꾸고 싶은데, …" → "…싶은데"에서 끊김).
  "~는데", "~인데"는 종결어미 목록에 없어 미완결 대기(S5 800 ms)가 걸리지만 TTS 낭독의 쉼표 쉼이 그보다 길다. S1b는 대기가
  900 ms라 살아남는다. 또 S5는 5·0 dB에서 4개 발화를 빈 문자열로 냈다("빈 정답" 학습의 부작용, CER 100%). 지연은 세 시스템
  모두 p90 1.03~1.12 s로 제약 밖인데, 원인은 앞서 적은 구어 어미(발화의 약 1/3이 종결어미 없이 끝남)라 이 세트에서는
  엔드포인터 규칙이 다음 과제다.

**구어 어미 재생(2026-12-06).** `AdaptiveSileroEndpointer`에 `extra_endings` 파라미터를 추가했다(기본값 없음, 기존 설정은 동작 동일).
학사 세트 100문장 중 33개가 기본 종결어미 목록에 없는 어미로 끝나는데(야 10, 어 9, 해 7, 줘 2, 와 2, 돼·려·래 1), 본 평가셋은 424문장 중
13개뿐이다(괄호·가·고·나). S5의 본 평가셋·학사 세트 기록을 재생해(`endpointer_eval.py --replay`, `endpointer_whatif.py`; 재생은
실측을 본 평가셋 CER 0.02 pt / p90 11 ms, 학사 세트 CER 0.08 pt / p90 0 ms 안에서 재현) 세 조합을 비교했다:

| S5 기록 재생 | 본 평가셋 noisy CER 추정 | 본 p90 최대 | 새로 잘림 | 학사 세트 CER | 학사 p90 clean / 0 dB |
|---|---|---|---|---|---|
| 현행 (S5) | 14.24 | 0.928 | — | 8.3 | 0.964 / 1.066 |
| + 야·어·줘 | 14.24 | 0.928 | 0 | 8.3 | 0.897 / 1.009 |
| **+ 야·어·해·줘·돼 (S5b)** | 14.30 | 0.928 | 2 | 8.3 | 0.802 / **1.003** |
| + 야·어·해·줘·돼·래·와 | 14.30 | 0.928 | 2 | 8.3 | 0.779 / 1.003 |

- 본 평가셋에는 거의 영향이 없다(낭독 문장은 어미가 다·요·까로 끝나므로 규칙이 걸리는 발화가 없고, "해"·"돼"를 넣으면 10·5 dB에서
  각 1개가 새로 잘려 추정 +0.06 pt). 학사 세트 지연은 clean p90 0.96 → 0.80 s로 크게 줄지만 **0 dB는 1.003 s로 여전히 제약 밖**이다.
- 남는 원인은 어미가 아니라 **학사 세트 오디오의 뒤 여백**이다. 학사 세트는 말 끝 뒤 여백이 1.00~1.04 s(본 평가셋은 중앙값 2.41 s,
  최소 1.05 s)인데, 미완결 대기 800 ms에 VAD 히스테리시스까지 더하면 종료 검출에 0.9~1.0 s가 필요해 여백 안에서 끝을 못 찾는 발화가
  10 dB 이하 조건마다 6~7개 나온다(S3b 7개, 대기 900 ms인 S1b는 0 dB 25개). 이들은 오디오 끝에서 강제 종료되어 최종 지연이
  1.06~1.17 s로 고정되고, 그것만으로 0 dB p90이 1.0 s를 넘는다. 즉 학사 세트의 지연 초과는 세트의 패딩 설계 탓이 절반이라,
  지연을 본 평가셋과 같은 조건에서 보려면 학사 세트 오디오를 같은 패딩(2 s 이상)으로 다시 합성해야 한다(CER 비교에는 영향 없음).
- 그래서 뒤 여백만 2.5 s로 늘린 **`manifest_campus2.jsonl`**(`audio/<조건>/campus2_XXXX.wav`)을 만들었다:
  `python data/scripts/mix_noise.py --sources campus --out manifest_campus2.jsonl --pad-after 2.5 --id-prefix campus2`.
  잡음 클립·오프셋·잡음 게인은 기존 세트와 같고(잡음 레벨을 기존 1 s 패딩 구간에서 계산), 500개 중 498개는 기존 파일 길이까지 샘플이
  동일하다(2개는 클리핑 방지 게인만 다름). 측정은 `SET=campus2`(`results/campus2/`). 기존 `results/campus/`는 1 s 여백 기록으로 남긴다.
- S5b는 설정만 바꾼 것이라 가중치는 S5와 같다. 본 평가셋 순위에는 영향이 없을 것으로 추정되므로 L4 측정은 학사 세트 지연을
  보기 위한 것이다.

**S5b·campus2 L4 실측(2026-12-07, `results/S5b.json`, `results/campus2/`).**

| L4 | noisy CER | clean | 20 / 10 / 5 / 0 dB | p90 clean / 20 / 10 / 5 / 0 dB (s) | 1.0 s 초과 발화 (0 dB) |
|---|---|---|---|---|---|
| 본 평가셋 S5 | 14.26 | 6.19 | 7.19 / 9.71 / 14.55 / 25.58 | 0.872 / 0.898 / 0.927 / 0.919 / 0.939 | |
| **본 평가셋 S5b** | 14.32 | 6.19 | 7.19 / 9.85 / 14.65 / 25.58 | 0.871 / 0.890 / 0.919 / 0.921 / 0.941 | |
| campus2 S1b | 8.99 | 3.46 | 3.4 / 4.8 / 10.5 / 17.3 | 1.083 / 1.099 / 1.163 / 1.168 / 1.196 | 35 |
| campus2 S3b | 9.60 | 5.55 | 5.1 / 6.8 / 11.7 / 14.8 | 0.970 / 0.980 / 1.032 / 1.034 / 1.066 | 26 |
| campus2 S5 | 8.40 | 4.78 | 4.3 / 5.9 / 10.3 / 13.1 | 0.967 / 0.984 / 1.036 / 1.039 / 1.068 | 25 |
| **campus2 S5b** | 8.40 | 4.78 | 4.3 / 5.9 / 10.2 / 13.2 | **0.846 / 0.873 / 0.893 / 0.938** / 1.008 | 13 |

- 본 평가셋: S5b 14.32로 S5보다 0.06 pt 나쁘고(재생 추정 +0.06과 일치) p90은 같다. 제약을 통과해 S5 다음 2위. 2,120개 중 최종 텍스트가
  달라진 발화는 6개이고, 손실은 문장 중간의 부분결과가 추가 어미로 끝나 500 ms 대기로 일찍 끊긴 2개에서 나온다: "…최소화하기
  위해"(5 dB, "해")와 발화 첫머리의 오인식 "아주 반해"(10 dB, 말 시작 0.4 s 만에 종료). 낭독 문장 세트에서는 추가 어미가 이득 없이
  위험만 더한다.
- campus2: 어미 추가의 효과는 재생대로다. S5 → S5b로 CER은 그대로(8.40)이고 p90이 clean 0.967 → 0.846, 5 dB 1.039 → 0.938 s로
  줄어 **clean~5 dB 네 조건이 제약 안**으로 들어왔다. 0 dB는 1.008 s(재생 1.003)로 8 ms 넘는다. 1.0 s를 넘는 발화는 0 dB 25 → 13개.
- **위의 "뒤 여백이 원인" 분석은 틀렸다.** 여백을 2.5 s로 늘려도 S5의 p90은 그대로다(0 dB 1.066 → 1.068). 기존 세트에서 오디오
  끝에 강제 종료되던 발화(10 dB 이하 조건마다 6~7개)는 여백이 늘자 더 일찍 끝난 것이 아니라 **더 늦게** 끝났다: 1.07~1.16 s였던
  최종 지연이 1.13~2.63 s가 됐고, 0 dB의 2개("…해야 돼요?", "…반영돼요?")는 2.5 s 안에도 종료를 못 찾는다. 이 발화들은 "요"로 끝나
  500 ms 대기 대상인데도 늦으므로 원인은 텍스트 규칙이 아니라 VAD다. 말 끝 뒤 잡음에서 Silero 확률이 종료 임계값 아래로 내려가지
  않는다. 즉 1 s 여백은 지연을 만든 것이 아니라 오히려 1.1 s 근처에서 **잘라 숨기고** 있었다. p90은 순위 통계라 이 꼬리(조건당 4~6개)가
  길어져도 값이 같았을 뿐이다. S1b는 이런 발화가 더 많아(기존 세트 0 dB 강제 종료 25개) p90이 1.119 → 1.196 s로 올랐다.
- CER은 여백과 무관하다(S5 8.38 → 8.40, S3b 9.78 → 9.60, S1b 8.80 → 8.99; 조건당 100문장이라 1~2 발화 차이). 순서도 같다.
- 남은 과제는 0 dB에서 말 끝 뒤 잡음을 음성으로 보는 VAD 꼬리(S5b 기준 1.2 s 초과 4개 + 800 ms 대기에 걸리는 "열려"·"뭐야" 등
  9개)다. 어미 목록을 더 늘려도("래"·"와") 재생상 0 dB p90은 줄지 않는다.

**다른 인식기의 campus2 L4 실측(2026-12-07, `results/campus2/{W3,W4,W5,N1}.json`).** Whisper·Nemotron 계열은 학사 세트를 돌린 적이
없어 같은 세트(뒤 여백 2.5 s)로 측정했다. 비순위 세트이고 조건당 100문장이다.

| campus2, L4 | noisy CER | clean | 20 / 10 / 5 / 0 dB | p90 clean / 20 / 10 / 5 / 0 dB (s) | 조기 종료 0 dB |
|---|---|---|---|---|---|
| S5b (Qwen 0.6B v4) | 8.40 | 4.78 | 4.3 / 5.9 / 10.2 / 13.2 | 0.846 / 0.873 / 0.893 / 0.938 / 1.008 | 9% |
| S1b (Qwen 0.6B 원본) | 8.99 | 3.46 | 3.4 / 4.8 / 10.5 / 17.3 | 1.083 / 1.099 / 1.163 / 1.168 / 1.196 | 8% |
| S3b (Qwen 0.6B v3) | 9.60 | 5.55 | 5.1 / 6.8 / 11.7 / 14.8 | 0.970 / 0.980 / 1.032 / 1.034 / 1.066 | 10% |
| W3 (Whisper turbo 원본, 청크) | 11.48 | 8.13 | 7.2 / 8.2 / 12.1 / 18.4 | 0.910 / 0.975 / 1.011 / 1.045 / 1.072 | 17% |
| W4 (Whisper turbo v3 학습, 청크) | 11.72 | 8.68 | 8.0 / 8.8 / 11.8 / 18.3 | 0.907 / 0.941 / 1.028 / 1.063 / 1.073 | 17% |
| **W6 (W4 가중치, 최종 디코드 생략, 미완결 대기 800 ms)** | **7.48** | 4.67 | 3.9 / 4.2 / 8.6 / 13.2 | 0.931 / 0.984 / 1.094 / 1.071 / 1.023 | 8% |
| **W5 (W4 가중치, 오프라인)** | 14.03 | 11.42 | 10.3 / 11.2 / 13.8 / 20.9 | **0.806 / 0.827 / 0.866 / 0.895 / 0.950** | 22% |
| N1 (Nemotron 스트리밍) | 16.49 | 10.10 | 9.5 / 11.2 / 15.4 / 29.9 | 0.923 / 0.935 / 0.956 / 0.967 / 1.009 | 13% |

- **CER 순서는 본 평가셋과 같다**: Qwen 계열(8.4~9.6) < Whisper 청크(11.5~11.7) < Whisper 오프라인(14.0) < Nemotron(16.5).
- **이 세트에서 지연 제약(모든 조건 p90 ≤ 1.0 s)을 통과하는 것은 W5뿐이다**(최대 0.950 s). 부분결과가 없어 무음 500 ms 고정으로
  끝내기 때문이다. 대가는 조기 종료 22%와 CER 14.03이다. 텍스트를 보는 엔드포인터를 쓰는 나머지는 0 dB p90이 1.01~1.20 s다.
- **v3 학습셋 파인튜닝은 Whisper에서도 학사 세트를 개선하지 못했다**: W3 11.48 → W4 11.72(clean 8.13 → 8.68). Qwen에서 S1b 8.99 →
  S3b 9.60이었던 것과 같은 방향이다. 본 평가셋에서는 둘 다 크게 좋아졌으므로(W3 16.37 → W4 14.71, S1b 16.01 → S3b 14.41),
  Zeroth·FLEURS 낭독 문장으로의 파인튜닝은 낭독 문장에만 듣고 구어체 학사 질문에는 듣지 않는다. 학사 용어 TTS를 더한 v4(S5 8.40)만
  이 세트를 개선했다. 다만 0 dB는 W4 쪽이 조금 낫거나 같고(18.4 → 18.3, 5 dB 12.1 → 11.8) 손실은 clean~10 dB에서 난다.
- 학사 용어 자체는 Whisper 원본도 잘 쓴다(잡음 조건에서 "계절학기" 8번 중 W3 7, S1b 4, N1 4; "휴학" 32번 중 W3 22, S1b 23, S5 25).
  Whisper 청크가 Qwen보다 나쁜 이유는 용어가 아니라 조기 종료(17% vs 8~10%)와 환각(CER > 50% 발화가 잡음 400개 중 W3 30, W4 33,
  S5b 12)이다.
- **W6(본 평가셋 1위)는 이 세트에서도 CER이 가장 낮다**: 7.48(S5b 8.40, 같은 가중치의 W4 11.72). 조기 종료가 W4의 12~17%에서 5~8%로
  줄었다(미완결 대기 600 → 800 ms). 대신 10 dB 이하 세 조건에서 p90이 1.02~1.09 s로 제약을 넘는다(본 평가셋은 최대 0.842 s).
  구어체 문장은 종결어미 목록 밖의 어미로 끝나는 일이 많아 800 ms 대기가 더 자주 걸리기 때문이다. W6 표의 행은 CLI로 만든
  L4 세션에서 2026-12-07에 측정했다(위 CER 순서 항목은 W6 측정 전에 쓴 것).
- 0 dB에서 말 끝 뒤 잡음 때문에 1.2 s를 넘는 발화는 인식기와 무관하게 4~8개다(S5b 4, W3 6, W4 5, W5 5, N1 7, S1b 8). 같은 Silero
  임계값을 쓰므로 VAD 꼬리는 엔드포인터 공통 문제다.
