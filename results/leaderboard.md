## Main ranking (p90 final latency ≤ 1.0 s in every noisy condition)

| # | System | Model | Mode | Endpointer | Noisy CER (%) ↓ | Clean CER | CER 20/10/5/0 dB | Noisy p90 avg (s) ↓ | p90 max (s) | Endpoint err 0 dB (s) | Early cut 0 dB (%) | Revision 0 dB (%) | RTFx ↑ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | W8b | ekgP115/campusvoice-rt-w4-turbo | streaming | custom:participants.eot_endpointer.EotEndpointer | 8.69 | 4.43 | 5.2/6.3/8.4/14.9 | 0.792 | 0.901 | 0.396 | 6.6 | 43.6 | 3.8 |
| 2 | W7b | ekgP115/campusvoice-rt-w4-turbo | streaming | custom:participants.eot_endpointer.EotEndpointer | 9.03 | 4.52 | 5.4/6.8/8.6/15.4 | 0.877 | 0.971 | 0.350 | 8.7 | 45.8 | 6.4 |
| 3 | W8 | ekgP115/campusvoice-rt-w4-turbo | streaming | custom:participants.eot_endpointer.EotEndpointer | 9.17 | 4.66 | 5.5/6.8/8.8/15.7 | 0.753 | 0.832 | 0.344 | 8.7 | 43.5 | 3.7 |
| 4 | H4 | FunAudioLLM/SenseVoiceSmall | streaming | custom:participants.hellcat_endpointer.HellcatEndpointer | 9.92 | 3.98 | 4.3/6.9/10.5/18.0 | 0.859 | 0.890 | 0.516 | 10.8 | 59.5 | 9.2 |
| 5 | H5 | FunAudioLLM/SenseVoiceSmall | streaming | custom:participants.hellcat_endpointer.HellcatEndpointer | 10.05 | 3.97 | 4.3/7.3/10.6/17.9 | 0.848 | 0.886 | 0.484 | 10.8 | 59.5 | 9.1 |
| 6 | H2 | FunAudioLLM/SenseVoiceSmall | streaming | custom:participants.hellcat_endpointer.HellcatEndpointer | 11.10 | 5.20 | 5.9/8.3/11.7/18.5 | 0.809 | 0.879 | 0.424 | 10.8 | 61.0 | 8.8 |
| 7 | S6 | ekgP115/campusvoice-rt-s3-0.6b-v4 | streaming | custom:participants.eot_endpointer.EotEndpointer | 11.68 | 5.70 | 6.8/8.6/11.5/19.9 | 0.760 | 0.840 | 0.424 | 8.0 | 20.8 | 9.0 |
| 8 | W6 | ekgP115/campusvoice-rt-w4-turbo | streaming | custom:participants.adaptive_silero.AdaptiveSileroEndpointer | 12.27 | 6.18 | 6.5/8.9/12.3/21.3 | 0.789 | 0.842 | 0.488 | 15.3 | 42.2 | 4.0 |
| 9 | S5 | ekgP115/campusvoice-rt-s3-0.6b-v4 | streaming | custom:participants.adaptive_silero.AdaptiveSileroEndpointer | 14.26 | 6.19 | 7.2/9.7/14.6/25.6 | 0.921 | 0.939 | 0.532 | 14.4 | 20.3 | 9.8 |
| 10 | S5b | ekgP115/campusvoice-rt-s3-0.6b-v4 | streaming | custom:participants.adaptive_silero.AdaptiveSileroEndpointer | 14.32 | 6.19 | 7.2/9.8/14.7/25.6 | 0.918 | 0.941 | 0.532 | 14.4 | 20.3 | 9.7 |
| 11 | S3b | ekgP115/campusvoice-rt-s3-0.6b | streaming | custom:participants.adaptive_silero.AdaptiveSileroEndpointer | 14.41 | 6.39 | 7.4/9.7/14.7/25.9 | 0.927 | 0.941 | 0.534 | 14.6 | 20.8 | 9.6 |
| 12 | S1b | Qwen/Qwen3-ASR-0.6B | streaming | custom:participants.adaptive_silero.AdaptiveSileroEndpointer | 16.01 | 7.42 | 8.8/11.7/17.1/26.5 | 0.794 | 0.886 | 0.504 | 13.9 | 35.1 | 9.6 |
| 13 | W3 | deepdml/faster-whisper-large-v3-turbo-ct2 | streaming | custom:participants.adaptive_silero.AdaptiveSileroEndpointer | 16.37 | 9.40 | 9.1/12.2/16.5/27.7 | 0.943 | 0.997 | 0.484 | 21.0 | 64.5 | 6.9 |
| 14 | W5 | ekgP115/campusvoice-rt-w4-turbo | offline | custom:participants.adaptive_silero.AdaptiveSileroEndpointer | 16.72 | 10.95 | 10.3/13.3/17.2/26.1 | 0.850 | 0.896 | 0.476 | 22.9 | - | 54.5 |
| 15 | S1 | Qwen/Qwen3-ASR-0.6B | streaming | custom:participants.adaptive_silero.AdaptiveSileroEndpointer | 17.20 | 9.44 | 10.1/12.7/17.8/28.3 | 0.761 | 0.830 | 0.504 | 17.0 | 35.2 | 9.7 |
| 16 | W1 | deepdml/faster-whisper-large-v3-turbo-ct2 | offline | custom:participants.adaptive_silero.AdaptiveSileroEndpointer | 18.22 | 11.69 | 11.1/14.2/18.6/28.9 | 0.854 | 0.911 | 0.476 | 22.9 | - | 53.3 |
| 17 | S2 | Qwen/Qwen3-ASR-1.7B | streaming | custom:participants.adaptive_silero.AdaptiveSileroEndpointer | 18.46 | 8.44 | 9.1/11.7/14.8/38.2 | 0.881 | 0.955 | 0.492 | 17.7 | 39.5 | 5.0 |
| 18 | N1 | nvidia/nemotron-3.5-asr-streaming-0.6b | streaming | custom:participants.adaptive_silero.AdaptiveSileroEndpointer | 20.25 | 10.31 | 10.7/14.4/20.8/35.1 | 0.872 | 0.926 | 0.540 | 16.3 | 0.0 | 10.9 |
| 19 | N0 | nvidia/nemotron-3.5-asr-streaming-0.6b | offline | custom:participants.adaptive_silero.AdaptiveSileroEndpointer | 23.68 | 13.76 | 13.6/18.1/24.8/38.2 | 0.898 | 0.931 | 0.476 | 22.9 | - | 51.9 |

## Outside the latency constraint / no Track B measurement

| # | System | Model | Mode | Endpointer | Noisy CER (%) ↓ | Clean CER | CER 20/10/5/0 dB | Noisy p90 avg (s) ↓ | p90 max (s) | Endpoint err 0 dB (s) | Early cut 0 dB (%) | Revision 0 dB (%) | RTFx ↑ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| - | H14 | FunAudioLLM/SenseVoiceSmall | streaming | custom:participants.hellcat_eot_endpointer.HellcatEotEndpointer | 8.16 | 2.62 | 3.2/5.6/8.3/15.5 | 1.128 | 1.161 | 0.452 | 6.1 | 62.6 | 7.2 |
| - | S3 | ekgP115/campusvoice-rt-s3-0.6b | streaming | custom:participants.adaptive_silero.AdaptiveSileroEndpointer | 13.75 | 5.48 | 6.7/9.1/14.5/24.6 | 0.960 | 1.000 | 0.548 | 12.7 | 20.9 | 9.6 |
| - | W4b | ekgP115/campusvoice-rt-w4-turbo | streaming | custom:participants.adaptive_silero.AdaptiveSileroEndpointer | 14.08 | 8.75 | 8.4/10.6/14.1/23.3 | 0.977 | 1.004 | 0.468 | 18.2 | 44.6 | 7.0 |
| - | W4 | ekgP115/campusvoice-rt-w4-turbo | streaming | custom:participants.adaptive_silero.AdaptiveSileroEndpointer | 14.71 | 8.50 | 8.3/11.2/14.9/24.4 | 0.963 | 1.002 | 0.490 | 19.3 | 44.4 | 7.0 |
| - | W2 | deepdml/faster-whisper-large-v3-turbo-ct2 | streaming | custom:participants.adaptive_silero.AdaptiveSileroEndpointer | 14.97 | 8.13 | 8.4/10.6/14.6/26.2 | 0.984 | 1.034 | 0.488 | 18.9 | 64.8 | 6.7 |
| - | B1 | Qwen/Qwen3-ASR-1.7B | offline | default | 15.32 | 10.31 | 9.9/12.5/16.0/22.9 | 1.490 | 1.593 | 0.560 | 15.1 | - | 22.4 |
| - | B2 | Qwen/Qwen3-ASR-1.7B | streaming | default | 16.42 | 10.77 | 10.8/13.3/17.2/24.3 | 0.979 | 1.143 | 0.560 | 15.1 | 38.4 | 7.7 |
| - | B3 | Qwen/Qwen3-ASR-0.6B | offline | default | 17.95 | 11.53 | 11.4/14.5/19.1/26.9 | 1.070 | 1.244 | 0.560 | 15.1 | - | 52.8 |
| - | B4 | Qwen/Qwen3-ASR-0.6B | streaming | default | 18.92 | 12.01 | 12.0/15.0/20.4/28.4 | 0.887 | 1.084 | 0.560 | 15.1 | 34.1 | 14.8 |
| - | V1 | mistralai/Voxtral-Mini-4B-Realtime-2602 | streaming | custom:participants.adaptive_silero.AdaptiveSileroEndpointer | 22.97 | 9.04 | 10.4/15.0/23.6/42.9 | 2.614 | 2.646 | 0.668 | 15.3 | 0.1 | 1.5 |
