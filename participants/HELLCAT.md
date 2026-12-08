# Hellcat 참가 시스템 (H2, H4, H5)

팀 Hellcat. 인식기는 SenseVoiceSmall이고, 끝 판정기는 S1·W6의 VAD 규칙에 SNR 추정을 더한 것입니다.

| 시스템 | 인식기 | 끝 판정 | 잡음 평균 CER | p90 최종 지연 (최대) | 측정 GPU |
|---|---|---|---|---|---|
| H2 | SenseVoiceSmall (학습 없음) | 완결 대기 400→700 ms (SNR 5→25 dB) | 11.10 | 0.848 s | RTX 5090 |
| **H4** | SenseVoiceSmall 파인튜닝 | 완결 대기 500→800 ms (SNR 5→20 dB), 최종 패스 생략 | **9.92** | 0.887 s | RTX 5090 |
| H5 | H4와 동일 | 완결 대기 450→800 ms (지연 여유를 더 둔 판) | 10.05 | 0.865 s | RTX 5090 |

지연은 L4가 아니라 RTX 5090에서 쟀습니다. 아래 설정과 가중치로 L4 재측정을 부탁드립니다.
0 dB에서 1.0 s를 넘는 발화는 H4 35개, H5 32개입니다(424개 중, p90 한도는 42개). L4에서 여유가 모자라면 H5를 기준으로 봐 주세요.
측정 때는 릴리스와 같은 파일(sha256 아래)을 로컬 경로로 읽었습니다. 그래서 `results/H4.json`, `results/H5.json`의 `environment.config`에는 로컬 경로가 남아 있습니다.

## 1. 인식기: SenseVoiceSmall (`participants/hellcat_sensevoice.py`)

[FunAudioLLM/SenseVoiceSmall](https://huggingface.co/FunAudioLLM/SenseVoiceSmall)은 인코더와 CTC 출력층으로 된 모델입니다(234M). 디코더가 없어 한 번의 순전파로 전사가 나오므로, 0.5 s 청크마다 버퍼 전체를 다시 인식해도 실시간을 넉넉히 따라갑니다(RTFx 약 14).

- **언어와 출력:** 언어는 `ko`로 고정하고 텍스트 정규화는 끕니다(`woitn`). 감정·이벤트 태그와 이모지는 지웁니다.
- **청크 끝 패스:** 패스는 청크 끝마다 한 번 돕니다. 끝 판정기가 돌린 패스는 인식기가 버퍼 길이로 캐시해 두었다가 다시 씁니다. 같은 오디오를 두 번 계산하지 않습니다.
- **최종 패스 생략 (`reuse_partial_ms` 64, W6와 같은 방식):** 마지막 청크 끝 패스가 발화를 끝낸 무음을 이미 64 ms 이상 들었다면, 그 결과를 최종 텍스트로 씁니다. 이 경우 끝 판정 뒤에는 계산이 없습니다. 잡음 조건에서 94~99%의 발화가 여기에 해당합니다.

## 2. 파인튜닝 (H4·H5, `scripts/hellcat_ft_sensevoice.py`)

- **학습 데이터:** `data/scripts/build_train_set.py`로 만든 참가자 학습셋을 그대로 썼습니다.
  - 음성: Zeroth train 6개 샤드 중 0–2, FLEURS ko_kr train (12,597발화, 34.1 h)
  - 잡음: 평가셋 160클립을 제외한 FSD50K 클립 600개(`noise_train_list.csv`)
  - 섞는 SNR은 −3~20 dB이고, 15%는 clean입니다.
- **목표 텍스트:** `<|ko|><|NEUTRAL|><|Speech|><|woitn|>` 뒤에 `evaluation.normalizer.normalize` 결과를 붙입니다(문장부호 없음).
- **학습 설정:** 손실은 CTC와 SenseVoice 태그 CE입니다. AdamW lr 5e-5, 워밍업 300 step 뒤 cosine으로 줄이고, 배치는 오디오 160 s, 2 epoch(1,590 step)입니다. bf16 autocast를 썼고 RTX 5090 1장에서 약 13분 걸렸습니다.
- **체크포인트 선택:** FLEURS **dev** × {clean, 20, 10, 5, 0 dB}의 잡음 평균 CER로만 골랐습니다. 학습과 선택 어디에도 평가셋은 쓰지 않았습니다.

  | | clean | 20 | 10 | 5 | 0 dB | 잡음 평균 |
  |---|---|---|---|---|---|---|
  | 학습 전 | 3.71 | 4.13 | 5.02 | 6.89 | 11.45 | 6.87 |
  | 파인튜닝 (선택된 체크포인트) | 3.24 | 3.35 | 4.48 | 6.28 | 10.64 | 6.19 |

- **가중치:** `hellcat_sensevoice_ft_run1.pt`(fp32 state_dict, 936 MB)는 sha256 `686f12f640cbc3c593db90c6e12671b408fd2ad467d1f7f0aa1015079f540ccd`입니다. 설정의 `checkpoint` URL에서 자동으로 받습니다.

## 3. 끝 판정기 (`participants/hellcat_endpointer.py`)

기본은 S1·W6의 `AdaptiveSileroEndpointer`와 같습니다. 시작 0.5, 종료 0.8/0.65, 텍스트가 종결 어미로 끝나면 짧게 기다리고 아니면 길게 기다립니다. 바꾼 것은 세 가지입니다.

1. **SNR 적응 대기:** 발화 시작 전 오디오로 잡음 전력을 재고, Silero 확률 0.8 이상인 창으로 음성 전력을 잽니다. 이 두 값으로 SNR을 추정합니다. 완결 문장 대기는 추정 SNR 5 dB 이하에서 500 ms, 20 dB 이상에서 800 ms이고, 그 사이는 선형으로 바뀝니다. 매니페스트의 조건 이름이나 시각은 읽지 않고 오디오만 씁니다.
   - 조용할 때는 VAD가 말 끝을 빨리 잡아서 1.0 s 예산이 남습니다. 남는 예산을 문장 사이 쉼에서 더 기다리는 데 씁니다. 그렇지 않으면 두 문장짜리 FLEURS 발화가 첫 문장에서 잘립니다.
2. **미완결 문장 대기 2.5 s:** 문장 중간 쉼에서 잘리는 일을 줄입니다.
3. **텍스트 갱신 시점:** 텍스트는 매 청크 끝의 인식 결과로 갱신합니다(0.5 s 지연 없음).

`end_detect`는 항상 판단에 쓴 마지막 오디오의 위치입니다.

## 4. 설정을 고른 방법 (밝혀 둡니다)

- **기록과 재생:** 끝 판정 파라미터는 공개 평가셋에서 골랐습니다(S1b~W6과 같은 방식). 발화마다 Silero 확률(32 ms 창), 창 전력, 청크 끝 패스 결과를 한 번 기록했습니다. 그 기록 위에서 끝 판정 규칙을 그대로 재생해 후보 설정의 CER과 p90을 계산했습니다. 지연은 끝 판정 시각에 패스 0.10 s와 여유 0.03 s를 더해 보수적으로 잡았습니다.
- **선택 기준:** 잡음 4조건 모두 p90 ≤ 0.92 s인 설정 가운데 잡음 평균 CER이 가장 낮은 것입니다.
- **실측 확인:** 고른 설정을 시뮬레이터로 전체 측정하니 재생값(9.92)과 같은 CER이 나왔습니다.
- **시도했다가 뺀 것:**
  - CTC 공백 길이로 끝을 판정하는 규칙: 문장 사이 쉼에서 끝을 판정해 CER이 올랐습니다.
  - 재생 속도 5개 패스의 문자 투표: 정답 구간 기준으로 0.3%p 개선에 그쳐 계산량 대비 효과가 작았습니다.

## 5. 재현

```bash
pip install funasr silero-vad==6.2.3 soundfile librosa
python baseline/run_qwen3_asr.py --config participants/H4.json --manifest data/eval/manifest.jsonl \
    --audio-root data/eval --out-dir runs/H4
python evaluation/evaluate.py --config participants/H4.json --manifest data/eval/manifest.jsonl \
    --predictions runs/H4/predictions.jsonl --latency runs/H4/latency.jsonl --env runs/H4/environment.json \
    --hardware "NVIDIA L4"
# 파인튜닝 재현: build_train_set.py noise / speech --zeroth-shards 0-2 뒤
python scripts/hellcat_ft_sensevoice.py --out runs/hellcat_ft --epochs 2 --batch_sec 160 --lr 5e-5 --eval_every 400
```

측정 환경(RTX 5090): torch 2.14.1+cu130, funasr 1.4.29, silero-vad 6.2.3. 버전은 `results/H*.json`의 `environment`에 기록되어 있습니다.

## 6. 출처와 라이선스

- SenseVoiceSmall은 FunAudioLLM의 공개 가중치입니다(모델 카드의 라이선스를 따릅니다). 이 모델의 사전학습 데이터에 Zeroth·FLEURS test가 포함됐는지는 확인할 수 없습니다. Whisper·Qwen3-ASR과 같은 조건입니다.
- 파인튜닝 데이터는 Zeroth Korean(CC BY 4.0), FLEURS(CC BY 4.0), FSD50K 클립(CC0·CC BY, `data/LICENSES/FSD50K_train.md`)입니다.
