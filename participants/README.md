# 참가 시스템 만들기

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
| S1 | Qwen3-ASR-0.6B 스트리밍(디코드 청크 0.5 s) + `adaptive_silero.AdaptiveSileroEndpointer` | 측정 완료: 잡음 CER 17.20, 제약 통과 (메인 순위 1위) |
| S2 | 위와 같은 엔드포인터 + Qwen3-ASR-1.7B | 측정 완료: 18.46, 0 dB 반복 루프 1건 |
| S2b | S2 + 반복 가드 (인식기·엔드포인터 동일) | L4 측정 대기 (S2 기록에 가드만 적용한 추정 15.30, 0 dB 38.2 → 25.5) |
| S1b | S1 + 미완결 대기 900 ms + 반복 가드(`postprocess.collapse_repeats`) | L4 측정 대기 (추정 15.95) |
| S3 | S1b + Zeroth/FLEURS train + 학습용 잡음으로 전체 파인튜닝한 0.6B (`data/scripts/build_train_set.py`, `scripts/colab_finetune.sh`, `notebooks/finetune_colab.ipynb`) | 1차 학습 실패 분석 후 재학습 중 (5절) |
| S0 | 예시 설정(에너지 엔드포인터 템플릿) | 결과 아님 |

## 5. 모델 적응 (S3)

학습 데이터는 평가셋과 겹치지 않아야 한다. 음성은 Zeroth·FLEURS의 **train** split(평가셋은 test), 잡음은 평가셋 160클립을 제외한
FSD50K 클립(`data/noise_train_list.csv`), dev는 FLEURS **dev**다. 합성 방식(P.56 −26 dBov, 패딩, 클리핑 방지)은 평가셋과 같고
SNR은 −3~20 dB 연속, 15%는 clean이다.

```bash
python data/scripts/build_train_set.py noise --per-category 150
python data/scripts/build_train_set.py speech --workers 10           # data/train/train.jsonl (Qwen SFT 형식), dev/
MODEL=Qwen/Qwen3-ASR-0.6B HF_REPO=<user>/campusvoice-rt-s3-0.6b bash scripts/colab_finetune.sh
```

학습은 Qwen3-ASR 공식 `finetuning/qwen3_asr_sft.py`(전체 파라미터 SFT)를 `scripts/sft_patched.py`로 감싸서 돌리고, 마지막
체크포인트를 비공개 HF 레포에 올려 `participants/S3.json`의 `model`로 지정한다.

### 1차 학습(2026-11-13)에서 배운 것

- **공식 collator의 라벨 마스크 버그.** Qwen3-ASR processor는 텍스트를 기본으로 *왼쪽* 패딩하는데 공식 collator는 오른쪽 패딩을
  가정하고 `labels[:, :prefix_len]`만 가린다. 길이가 섞인 배치에서는 짧은 행의 프롬프트 꼬리(오디오 placeholder 토큰 포함)가
  정답으로 남는다. 기본 모델 loss가 단일 행 0.37, Zeroth 8행 배치 12.8, 학습 시작 50이었던 이유. 그 결과 2 epoch 뒤 모델은 더
  나빠졌다(dev 오프라인 noisy CER 6.58 vs 기본 5.87). `scripts/sft_patched.py`가 오른쪽 패딩 + attention mask 기반 마스크로 고친다.
- **완결 문장만 학습하면 스트리밍이 무너진다.** qwen-asr 스트리밍은 0.5 s마다 "지금까지의 부분 오디오"를 전사하고 앞부분을 확정한다.
  완결 문장만 본 모델은 2 s 조각에도 문장을 지어서 끝맺고(기본: "이제 과학적 데이터가." / 학습 후: "이제 과학적 데이터가 거리"),
  그 환각이 확정되어 dev 스트리밍 CER 57.8%(기본 9.7%)가 됐다. 대책: 강제 정렬(Qwen3-ForcedAligner)로 단어 시각을 얻어
  **잘린 오디오 + 그 시점까지의 텍스트** 쌍을 학습셋에 섞는다(진행 중).
