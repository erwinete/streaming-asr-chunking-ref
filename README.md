# Потоковый ASR и чанкование аудио (GigaAM-v4 RNN-T)

Референс потокового распознавания речи по аудио-чанкам на базе **GigaAM-v4 RNN-T** и **Conformer VAD**.

Главная идея: аудио нарезается на короткие пакеты (по умолчанию `160 ms`) и распознаётся **по мере поступления**, не дожидаясь конца фразы. К моменту завершения речи клиента почти вся работа ASR уже выполнена, а на `flush()` при необходимости делается быстрый второй проход по всей реплике целиком для максимальной точности.

---

## Как работает чанкование и поток распознавания

```text
Аудиопоток (микрофон / телефония)
  │  Нарезка в PCM16 чанки фиксированного размера (160 ms по умолчанию)
  ▼
WebSocket (binary frames) ──► ws_orchestrator_ref.py
                                │
                                ▼
                        asr_gigaam.py: ASRStreamSession.feed_chunk()
                          ├─ resample_to_16k()            # приведение входного SR (48k / 8k -> 16 kHz)
                          ├─ 0.8 s ring buffer ──► Conformer VAD (гистерезис 0.45 / 0.35)
                          │                        # трекинг речи и trailing_silence_ms
                          ├─ GigaAM-v4 stream.transcribe_partial()
                          │                        # инкрементально выдаёт delta_e2e -> event "asr_partial"
                          └─ буфер реплики (до 20 s) для опционального 2-pass на финале
                                │
                                ▼ (порог тишины EOT или ручной mic_flush / mic_stop)
                        ASRStreamSession.flush(enable_two_pass=True)
                          ├─ stream.flush()               # добирает хвост из потокового декодера
                          ├─ 2-pass decode (при >= 0.25 s) # полный глобальный контекст (future_context_ms=None)
                          └─ event "asr_final" + метрики (chunk_avg_ms, p95, flush_ms, rtf)
```

### По шагам

1. **Нарезка аудио на чанки (клиент — `client_mic_streamer.js`):**
   - Аудио захватывается с микрофона (через WebAudio) и буферизуется до целевого размера окна: `micSamplesTarget = Math.round(sampleRate * chunkMs / 1000)` (по умолчанию `chunkMs = 160 ms`).
   - Как только накопился чанк, сэмплы квантуются в `Int16Array` (PCM16) и сразу отправляются бинарным WebSocket-фреймом на сервер.

2. **Ресемплинг и VAD на каждом чанке (`ASRStreamSession.feed_chunk`):**
   - Сервер переводит `PCM16 -> float32` (`pcm16_bytes_to_float32`) и приводит частоту дискретизации к `16 kHz` (`resample_to_16k`) — работает как с браузерными `44.1 / 48 kHz`, так и с телефонными `8 kHz`.
   - Чанк дописывается в скользящее окно `0.8 s` (`_vad_ring`) для `Conformer VAD` (порог входа в речь `0.45`, удержания `0.35`, при низком уровне или отсутствии VAD-весов используется RMS-фоллбек `0.012`).
   - Пока клиент говорит, сбрасывается счётчик тишины `trailing_silence_ms`; после остановки речи он инкрементируется на длительность каждого тихого чанка.

3. **Потоковый декодинг (`transcribe_partial`):**
   - Каждый `160 ms` чанк сразу подаётся в `self.stream.transcribe_partial(wav16)` (с настроенным lookahead энкодера `future_context_ms`: `160`, `320` или `640 ms`).
   - Полученная дельта текста (`delta_e2e`) дописывается в `self.e2e_parts`, и клиент мгновенно получает промежуточный результат `asr_partial` (`text_e2e`, время инференса чанка `compute_ms`, `trailing_silence_ms`).

4. **Детекция конца фразы (Smart EOT) и 2-pass `flush()`:**
   - Адаптивный порог тишины `estimate_smart_eot_ms()` оценивает уже распознанный `text_e2e`:
     - `700 ms` — на коротких явно законченных репликах;
     - `900 ms` — стандартная пауза;
     - `1300 ms` — если реплика оборвалась на союзе, предлоге или незавершённом слове.
   - По достижении порога (или по команде `mic_flush` / `mic_stop`) вызывается `sess.flush(enable_two_pass=True)`:
     - сначала вызывается `self.stream.flush()`, чтобы дочитать оставшиеся токены из потокового декодера;
     - затем, если длительность реплики `>= 0.25 s`, накопленные чанки (`_utterance_chunks`, до `20 s`) склеиваются и один раз перепрогоняются полным проходом с глобальным контекстом (`future_context_ms=None`). Это исправляет редкие склейки на границах чанков и повышает точность чисел и окончаний;
     - возвращается финальный текст `text_e2e` / `text_raw` и статистика по скорости обработки (`chunk_avg_ms`, `chunk_p95_ms`, `flush_ms`, `rtf`).

---

## Файлы в репозитории

| Файл | Назначение |
| --- | --- |
| [`asr_gigaam.py`](./asr_gigaam.py) | `GigaAMv4StreamingASR` и `ASRStreamSession`: загрузка модели/VAD, прогрев `warmup()`, `feed_chunk()`, `estimate_smart_eot_ms()`, 2-pass `flush()`, `resample_to_16k()`. |
| [`ws_orchestrator_ref.py`](./ws_orchestrator_ref.py) | Минимальный FastAPI + WebSocket сервис `/ws/asr`: принимает PCM16-чанки, прогоняет через `ASRStreamSession` под `asr_lock`, стримит `asr_partial` и `asr_final`. |
| [`client_mic_streamer.js`](./client_mic_streamer.js) | Клиентский WebAudio-стример: захват микрофона, нарезка на `160 ms` Int16 PCM чанки и отправка по WebSocket. |
| [`requirements.txt`](./requirements.txt) | Зависимости Python. |

---

## Быстрый пример использования в Python (без WebSocket)

```python
import numpy as np
from asr_gigaam import GigaAMv4StreamingASR

asr = GigaAMv4StreamingASR(model_dir="./models/GigaAM-v4", device="cuda", fp16_encoder=True)
asr.warmup(future_context_ms=160)

sess = asr.new_session(future_context_ms=640)

# Подаём аудио чанками по 160 ms (например, из потока 16 kHz float32)
chunk_samples = int(16000 * 0.160)
for off in range(0, len(audio_16k), chunk_samples):
    part = sess.feed_chunk(audio_16k[off : off + chunk_samples], input_sr=16000)
    if part["delta_e2e"]:
        print("partial:", part["text_e2e"], f"({part['compute_ms']} ms)")

final = sess.flush(enable_two_pass=True)
print("FINAL:", final["text_e2e"], "RTF:", final["rtf"])
```

---

## Ключевые параметры ASR и чанкования

| Параметр | Значение по умолчанию | Описание |
| --- | --- | --- |
| Размер чанка на входе (`chunkMs`) | `160 ms` | Рекомендуемый шаг нарезки потока (поддерживаются `160 / 320 / 640 ms`). |
| `future_context_ms` | `160` / `320` / `640 ms` | Lookahead потокового энкодера GigaAM-v4 (меньше — ниже задержка на чанк, больше — выше качество в потоке). |
| Окно Conformer VAD (`_vad_ring`) | `0.8 s` | Скользящий буфер, по которому VAD оценивает вероятность речи. |
| Гистерезис VAD (`vad_prob_threshold`) | `0.45` вход / `0.35` удержание | Предотвращает дробление слов на коротких паузах внутри фразы. |
| RMS-фоллбек (`vad_rms_threshold`) | `0.012` | Порог энергии, если кадр слишком тихий (`< 0.0012`) или VAD-модель не загружена. |
| Порог тишины (`silence_ms` / Smart EOT) | `900 ms` (`700` / `1300 ms`) | Сколько тишины ждать после речи перед `flush()`. |
| 2-pass декодинг на `flush()` | `enable_two_pass=True` | Глобальный перепрогон буфера (до `20 s`, при речи `>= 0.25 s`). |
