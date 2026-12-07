# S4: Smart Turn 엔드포인터

| ID | 구성 | 상태 |
|---|---|---|
| S4 | S1 인식기 + `smart_turn_endpointer.SmartTurnEndpointer` (Silero가 쉼을 찾고 Smart Turn v3.2가 종료 여부 판단) | L4에서 측정하지 않음. B4 기록에 투영한 추정 22.78로 B4(18.92)보다 나쁨 (아래) |

### S4: 종료 여부를 모델에게 묻는 엔드포인터 (부정적 결과)

무음 길이 대신 "말이 끝난 것처럼 들리는가"를 음성에서 직접 판단하는 Smart Turn v3.2(8 MB ONNX, CPU)를 쉼 구간에서 호출한다.
파라미터는 본 평가셋을 보지 않고 캠퍼스 시나리오 세트(TTS 100문장 × 5조건)에서 골랐다: 종료 검출 지연 p90이 모든 조건에서
0.85초 이하인 후보 중 조기 절단이 가장 적은 것(400 ms 뒤 호출, 완료 확률 0.9 이상, 600 ms에서 무조건 종료).

| 세트 | 엔드포인터 | 조기 절단 clean → 0 dB | 종료 검출 지연 p90 clean → 0 dB |
|---|---|---|---|
| 캠퍼스 | 무음 500 ms 고정(S1 임계값, 텍스트 미사용) | 18 → 22% | 0.62 → 0.78 s |
| 캠퍼스 | Smart Turn | 13 → 21% | 0.63 → 0.82 s |
| 본 평가셋 | 기본 | 10 → 15% | 0.56 → 1.04 s |
| 본 평가셋 | Smart Turn | 11 → 28% | 0.46 → 0.66 s |

본 평가셋에서는 빠르지만 더 많이 자른다. B4 기록에 투영하면(`endpointer_whatif.py`) 최종 지연 p90은 0.58 → 0.71초로 여유가
크지만 잡음 평균 CER이 22.78로 B4(18.92), S1(17.20)보다 나쁘다. 긴 낭독 문장의 절 경계를 완료로 판단하는 경우가 많고, 0 dB에서는
S1 임계값이 말소리를 무음으로 세는 구간에서 호출이 잦아진다. 짧은 TTS 질문으로 고른 설정이 긴 낭독에 옮겨지지 않은 것이므로,
다시 고르려면 본 평가셋과 성격이 같은 dev(FLEURS dev)에서 해야 한다. 재현: `python evaluation/endpointer_eval.py --spec participants/S4.json`.

의존성(requirements.txt에는 넣지 않음): `onnxruntime>=1.19`, transformers(WhisperFeatureExtractor)
