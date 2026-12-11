# Hellcat 참가 시스템 (H14, H4, H5, H2)

팀 Hellcat. H14는 두 인식기를 나눠 씁니다.
- **중간 결과와 끝 판정:** 가볍고 빠른 SenseVoiceSmall이 맡습니다.
- **끝 판정 뒤 최종 전사:** 참가자 학습셋으로 파인튜닝한 Whisper large-v3-turbo가 한 번 더 듣고 씁니다.

끝 판정기는 H4의 SNR 적응 규칙에 주최 측의 학습된 말 끝 분류기(`eot_v1.pt`)를 더한 것입니다.

| 시스템 | 인식기 | 끝 판정 | 잡음 평균 CER | p90 최종 지연 (최대) | 측정 GPU |
|---|---|---|---|---|---|
| **H14** | SenseVoice 파인튜닝(중간) + Whisper turbo 파인튜닝(최종) | SNR 적응 + `eot_v1` 분류기 | **8.16** | 0.981 s | RTX 5090 |
| H4 | SenseVoiceSmall 파인튜닝 | 완결 대기 500→800 ms (SNR 5→20 dB), 최종 패스 생략 | 9.92 | 0.887 s | RTX 5090 |
| H5 | H4와 동일 | 완결 대기 450→800 ms (지연 여유를 더 둔 판) | 10.05 | 0.865 s | RTX 5090 |
| H2 | SenseVoiceSmall (학습 없음) | 완결 대기 400→700 ms (SNR 5→25 dB) | 11.10 | 0.848 s | RTX 5090 |

조건별 결과 (H14, RTX 5090 단독 실행, 조건마다 424발화):

| | clean | 20 dB | 10 dB | 5 dB | 0 dB | 잡음 평균 |
|---|---|---|---|---|---|---|
| CER (%) | 2.62 | 3.26 | 5.54 | 8.33 | 15.51 | **8.16** |
| p90 최종 지연 (s) | 0.956 | 0.981 | 0.953 | 0.910 | 0.975 | |
| (참고) W7b CER, L4 | 4.52 | 5.36 | 6.76 | 8.60 | 15.39 | 9.03 |

**지연 측정 환경:** 지연은 L4가 아니라 RTX 5090에서 쟀습니다. 우리 팀에는 L4가 없습니다. 아래 설정과 가중치로 L4 재측정을 부탁드립니다.
- Whisper 최종 패스는 RTX 5090에서 발화당 약 75 ms(p90 89 ms)입니다. L4에서는 이보다 길어집니다.
- H14의 p90 여유는 20 dB에서 19 ms뿐입니다. 그래서 L4에서 1.0 s를 넘을 수 있습니다.

**가중치 경로:** 측정 때는 릴리스와 같은 파일(sha256 아래)을 로컬 경로로 읽었습니다. `results/H*.json`의 `environment.config` 경로는 릴리스 주소로 바꿔 적었습니다.

## 1. H14 구성

### 1.1 중간 결과: SenseVoiceSmall 파인튜닝 (`participants/hellcat_sensevoice.py`)

H4와 같습니다.
- **0.5 s 청크마다 다시 인식:** 비자기회귀 CTC 모델이라 청크가 끝날 때마다 버퍼 전체를 다시 인식해도 한 번에 수 ms면 끝납니다.
- **끝 판정기와 공유:** 이 결과를 끝 판정기의 텍스트 규칙(문장이 종결 어미로 끝났는가)이 씁니다. 같은 패스를 캐시로 함께 써서 두 번 계산하지 않습니다.
- **가중치:** 파인튜닝과 가중치는 2절에 있습니다.

### 1.2 최종 전사: Whisper large-v3-turbo 파인튜닝 (`participants/hellcat_hybrid.py`)

끝 판정이 나면 버퍼 전체를 Whisper에 한 번 넣어 최종 텍스트를 만듭니다.
- **버퍼 범위:** VAD 시작에서 preroll만큼 앞부터 끝 판정 시점까지입니다.
- **디코딩:** greedy이고, faster-whisper / CTranslate2 float16으로 돌립니다.
- **조건 분기:** `whisper_below_snr_db`로 추정 SNR이 낮을 때만 Whisper를 쓰게 할 수 있습니다. 하지만 dev에서 Whisper가 모든 조건에서 더 정확해서(아래 표), H14는 항상 Whisper를 씁니다(99 dB).

**파인튜닝** (`scripts/hellcat_whisper_ft.sh`):

- **학습 데이터:** `data/train/train.jsonl`을 썼습니다. H4와 같은 참가자 학습셋입니다.
  - 음성: Zeroth train 샤드 0–2와 FLEURS train, 12,597발화 34.1 h
  - 잡음: 평가셋에 없는 FSD50K, SNR −3~20 dB
  - W4와 달리 잘린 오디오 쌍(`train_v3`)은 넣지 않았습니다. H14의 Whisper는 끝난 발화 전체에만 쓰기 때문입니다.
- **학습 스크립트:** 주최 측 `scripts/whisper_sft.py`를 그대로 쓰되 한 줄만 바꿨습니다.
  - 무엇을: 가중치를 float32로 읽습니다.
  - 이유: Transformers 5.x의 `from_pretrained()`는 체크포인트의 float16을 그대로 둡니다. 그러면 AdamW가 float16 파라미터를 갱신해 두 번째 step부터 손실이 NaN이 됩니다. Colab 환경인 4.57은 float32로 읽어서 이 문제가 없습니다.
  - 원본 파일은 고치지 않았습니다. 스크립트가 고친 사본을 만들어 실행합니다.
- **학습 설정:** 2 epoch(788 step), lr 1e-5, 유효 배치 32(16 × 2), gradient checkpointing, bf16 autocast입니다. RTX 5090 1장에서 약 25분 걸렸습니다.
- **변환:** `ct2-transformers-converter --quantization float16`으로 바꿨습니다. `preprocessor_config.json`(mel 128)은 원본 모델에서 복사했습니다.
- **가중치:** https://github.com/p030610/asr-challenge/releases/tag/hellcat-whisper-ft-v1 에 올렸습니다. 설정의 `whisper` URL에서 다섯 파일을 자동으로 받습니다.
  - `model.bin` sha256 `ad292599f344572920f07439a80df49fb269a095d71cbc34ba02ed04a0c851c4`

**dev에서 인식기 고르기** (`scripts/hellcat_dev_route.py`):
- **방법:** FLEURS **dev** × 5조건(790발화)을 발화 전체로 오프라인 인식했습니다. 평가셋은 읽지 않습니다.
- **결과:** Whisper가 모든 조건에서 SenseVoice보다 정확했습니다.
- **분기 기준점:** 추정 SNR 기준점을 0~40 dB로 바꿔 봐도 Whisper를 더 많이 쓸수록 dev 잡음 평균이 낮아졌습니다. 그래서 항상 Whisper를 씁니다.

| dev CER (%) | clean | 20 dB | 10 dB | 5 dB | 0 dB | 잡음 평균 |
|---|---|---|---|---|---|---|
| SenseVoiceSmall 파인튜닝 | 3.27 | 3.35 | 4.42 | 6.36 | 10.58 | 6.18 |
| Whisper turbo 파인튜닝 | 1.51 | 1.66 | 2.59 | 3.78 | 8.46 | 4.12 |

(위 표는 같은 가중치의 Transformers 판으로 쟀습니다. 앞 100발화에서는 CTranslate2 판의 CER이 똑같았습니다.)

### 1.3 끝 판정기 (`participants/hellcat_eot_endpointer.py`)

VAD 상태 기계와 SNR 추정은 H4의 `hellcat_endpointer.py`와 같습니다. 무음이 250 ms 이어지면 주최 측 말 끝 분류기(`participants/eot_model.py`, `eot_v1.pt`)가 이미 들어온 오디오의 마지막 3 s를 채점합니다. 무음이 이어지는 동안에는 192 ms마다 다시 채점하고, 가장 최근 점수로 판단합니다.

| 분류기 점수 p | 필요한 무음 |
|---|---|
| p ≥ 0.98 (끝났다) | 400 ms (추정 SNR 5 dB 이하) → 800 ms (20 dB 이상) |
| p ≤ 0.3 (아직이다) | 2.5 s |
| 그 사이 | 텍스트 규칙. 종결 어미면 1000 ms (5 dB 이하) → 800 ms (20 dB 이상), 아니면 2.5 s |

- **SNR에 따라 대기를 바꾸는 이유:** 잡음이 크면 분류기가 "끝났다"고 확신할 때 빨리 끊는 편이 낫습니다. 반대로 SenseVoice의 중간 텍스트는 잡음 속에서 덜 믿을 만하므로, 텍스트 규칙만으로 끊을 때는 더 기다립니다. 조용할 때는 두 문장짜리 발화가 첫 문장에서 잘리지 않도록 남는 지연 예산을 문장 사이 쉼에서 기다리는 데 씁니다.
- **추정 SNR 전달:** 끝 판정기는 추정 SNR을 `system.snr_estimate`로 인식기에 넘깁니다(1.2의 분기용).
- **입력:** 매니페스트의 조건 이름이나 시각은 읽지 않고 오디오만 씁니다.
- **지연 시간 산입:** 분류기 계산 시간은 VAD처럼 지연 시계에 들어갑니다.

## 2. SenseVoiceSmall 파인튜닝 (H4·H5·H14, `scripts/hellcat_ft_sensevoice.py`)

- **학습 데이터:** `data/scripts/build_train_set.py`로 만든 참가자 학습셋입니다. Zeroth train 샤드 0–2와 FLEURS ko_kr train(12,597발화, 34.1 h)에, 평가셋 160클립을 제외한 FSD50K 600클립을 SNR −3~20 dB로 섞었습니다(15%는 clean).
- **목표 텍스트:** `<|ko|><|NEUTRAL|><|Speech|><|woitn|>` 뒤에 `evaluation.normalizer.normalize` 결과를 붙입니다.
- **학습 설정:** CTC + 태그 CE 손실, AdamW lr 5e-5, 워밍업 300 step 뒤 cosine, 배치는 오디오 160 s, 2 epoch, bf16. RTX 5090에서 약 13분 걸렸습니다.
- **체크포인트 선택:** FLEURS dev 잡음 평균 CER로만 골랐습니다(6.87 → 6.19). 평가셋은 쓰지 않았습니다.
- **가중치:** https://github.com/p030610/asr-challenge/releases/tag/hellcat-sv-ft-v1 (sha256 `686f12f640cbc3c593db90c6e12671b408fd2ad467d1f7f0aa1015079f540ccd`)

## 3. H4·H5·H2 (이전 제출)

- **인식기:** SenseVoiceSmall이 0.5 s마다 다시 인식합니다. 마지막 청크 패스가 끝 무음을 64 ms 이상 들었으면 최종 패스를 생략합니다(`reuse_partial_ms`, W6과 같은 방식).
- **끝 판정기:** `participants/hellcat_endpointer.py`입니다. S1·W6의 VAD 규칙에 SNR 적응 대기를 더했고, 미완결 문장은 2.5 s를 기다립니다.
- **지연 여유:** 0 dB에서 1.0 s를 넘는 발화는 H4 35개, H5 32개입니다(424개 중 한도 42개).

## 4. 설정을 고른 방법 (밝혀 둡니다)

- **평가셋에서 고른 것:** 끝 판정 파라미터는 공개 평가셋에서 골랐습니다(S1b~W7b와 같은 방식).
  - H14의 대기 시간(분류기가 확신할 때 400→800 ms, 텍스트 규칙 1000→800 ms)은 아래 시도를 시뮬레이터로 전체 측정해 비교한 뒤 골랐습니다.
  - 표의 지연은 3개를 한 GPU에서 동시에 돌린 값이라 단독 실행보다 큽니다.
  - CER은 실행 시간에 영향을 받지 않습니다. H14는 동시 실행 8.17, 단독 실행 8.16이었습니다.
- **dev에서 고른 것:** Whisper 사용 여부는 dev에서 골랐습니다(1.2).

| 시도 | 내용 | 잡음 평균 CER |
|---|---|---|
| H6 | H4 인식기 + 주최 측 `EotEndpointer`(W7b 설정 그대로) | 10.60 |
| H7–H9 | SNR 적응 + 분류기, 대기 시간 3가지 | 10.02 / 9.92 / 10.25 |
| H10–H12 | 분류기는 저잡음에서만 빨리 끊음(H11이 이후 기준) | 9.50 / 9.43 / 9.49 |
| H13 | H11 + 추정 SNR 12 dB 미만일 때만 Whisper 최종 패스 | 8.67 |
| **H14** | H11 + 항상 Whisper 최종 패스 | **8.16** |
| H15 | H14에서 조용할 때 대기 단축 | 8.49 |

- **설정 파일과 결과 파일:** H14만 넣었습니다(측정 결과는 단독 실행). 나머지는 이 표로만 밝혀 둡니다.
- **사전학습 데이터 노출:** SenseVoiceSmall과 Whisper의 사전학습 데이터에 평가셋 원본(Zeroth·FLEURS test)이 들어갔는지는 확인할 수 없습니다. 다른 참가 시스템과 같은 조건입니다.

## 5. 재현

```bash
pip install funasr silero-vad==6.2.3 soundfile librosa faster-whisper
python baseline/run_qwen3_asr.py --config participants/H14.json --manifest data/eval/manifest.jsonl \
    --audio-root data/eval --out-dir runs/H14
python evaluation/evaluate.py --config participants/H14.json --manifest data/eval/manifest.jsonl \
    --predictions runs/H14/predictions.jsonl --latency runs/H14/latency.jsonl --env runs/H14/environment.json \
    --hardware "NVIDIA L4"
# 파인튜닝 재현 (build_train_set.py noise / speech --zeroth-shards 0-2 뒤)
python scripts/hellcat_ft_sensevoice.py --out runs/hellcat_ft --epochs 2 --batch_sec 160 --lr 5e-5 --eval_every 400
bash scripts/hellcat_whisper_ft.sh runs/hellcat_whisper_ft
python scripts/hellcat_dev_route.py participants/H14.json runs/hellcat_whisper_ft/ct2 dev_route.jsonl
```

측정 환경(RTX 5090)은 torch 2.14.1+cu130, funasr 1.4.29, silero-vad 6.2.3, faster-whisper 1.2.1, ctranslate2 4.9.2입니다. 버전은 `results/H*.json`의 `environment`에 기록되어 있습니다.

## 6. 출처와 라이선스

- **사용한 모델:**
  - SenseVoiceSmall: FunAudioLLM 공개 가중치(모델 카드 라이선스)
  - Whisper large-v3-turbo: OpenAI(MIT)
  - `eot_v1.pt`: 주최 측 공개 체크포인트
- **파인튜닝 데이터:**
  - Zeroth Korean(CC BY 4.0)
  - FLEURS(CC BY 4.0)
  - FSD50K 클립(CC0·CC BY, `data/LICENSES/FSD50K_train.md`)
