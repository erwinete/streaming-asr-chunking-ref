"""
Референс серверной оркестрации WebSocket для потокового ASR + Smart EOT + спекулятивного роутинга.

Показывает паттерн взаимодействия из service.py:
- потоковый приём бинарных PCM16-чанков;
- запуск Conformer VAD + GigaAM-v4 RNN-T в worker-потоке под asr_lock;
- спекулятивный роутинг при паузе >= 240 ms (до наступления EOS);
- срабатывание Smart EOT (700 / 900 / 1300 ms) и 2-pass flush();
- переиспользование speculative_route в ходе бота (0 ms на RAG/CLF при совпадении текста);
- переоткрытие ASR-сессии для непрерывного телефонного режима и поддержка Barge-In.
"""

import asyncio
import json
import os
import threading
import time
from contextlib import asynccontextmanager
from typing import Any, Callable, Dict, Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from asr_gigaam import (
    GigaAMv4StreamingASR,
    estimate_smart_eot_ms,
    pcm16_bytes_to_float32,
)

asr_engine: Optional[GigaAMv4StreamingASR] = None
asr_lock = threading.Lock()


class DummyRouter:
    """Заглушка классификатора/RAG — замените на ваш ONNX-роутер или retriever."""

    def route(
        self,
        user_text: str,
        prev_bot_text: str = "",
        prev_user_text: str = "",
        prev_clf_label: str = "",
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        # Здесь выполняется инференс классификатора + поиск чанков в базе знаний
        return {
            "pred_label": "general_faq",
            "pred_conf": 0.99,
            "chunks": [],
            "router_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }


clf_router = DummyRouter()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global asr_engine
    asr_dir = os.environ.get("GIGAAM_MODEL_DIR", "./models/GigaAM-v4")
    if os.path.isfile(os.path.join(asr_dir, "model.safetensors")):
        asr_engine = GigaAMv4StreamingASR(model_dir=asr_dir, device="cuda", fp16_encoder=True)
        warm = asr_engine.warmup(future_context_ms=160)
        print("[ASR] READY:", warm, flush=True)
    else:
        print(f"[ASR] Model weights not found at {asr_dir}; running without loaded ASR.", flush=True)
    yield


app = FastAPI(title="Streaming GigaAM-v4 + Speculative Routing Reference", lifespan=lifespan)


def default_llm_tts_turn(
    user_text: str,
    route_info: Dict[str, Any],
    kb_fetch_ms: float,
    emit: Callable[[Dict[str, Any]], None],
    cancel_ev: threading.Event,
) -> None:
    """Точка интеграции вашей стриминговой LLM + TTS генерации."""
    # Пример: стримим токены из LLM -> режем на клаузы -> стримим чанки TTS через emit(...)
    # Периодически проверяем cancel_ev.is_set() для мгновенного прерывания по Barge-In.
    if cancel_ev.is_set():
        return
    emit(
        {
            "type": "turn_done",
            "user_text": user_text,
            "pred_label": route_info.get("pred_label"),
            "kb_fetch_ms": kb_fetch_ms,
        }
    )


@app.websocket("/ws/voice")
async def ws_voice(websocket: WebSocket):
    await websocket.accept()
    loop = asyncio.get_running_loop()
    out_q: asyncio.Queue = asyncio.Queue()

    def emit(payload: Dict[str, Any]) -> None:
        loop.call_soon_threadsafe(out_q.put_nowait, payload)

    state: Dict[str, Any] = {
        "history": [],
        "future_context_ms": 640,
        "auto_vad": True,
        "silence_ms": 900,
        "vad_threshold": 0.012,
        "smart_eot": True,
        "enable_two_pass": True,
        "last_clf_label": "",
        "asr_session": None,
        "mic_sr": 16000,
        "mic_active": False,
        "continuous_mic": True,
        "turn_in_progress": False,
        "cancel_event": threading.Event(),
        "speculative_route": None,
        "call_ended": False,
    }

    async def writer_task():
        while True:
            item = await out_q.get()
            if item is None:
                break
            try:
                await websocket.send_json(item)
            except Exception:
                break

    writer = asyncio.create_task(writer_task())

    def _run_bot_turn_sync(user_text: str, asr_metrics: Dict[str, Any], eos_t0: float):
        cancel_ev = threading.Event()
        state["cancel_event"] = cancel_ev
        state["turn_in_progress"] = True
        try:
            clean_txt = user_text.strip()
            if not clean_txt:
                emit({"type": "turn_error", "detail": "Empty utterance"})
                return

            last_bot_msg = next(
                (m["content"] for m in reversed(state["history"]) if m.get("role") == "assistant" and m.get("content")),
                "",
            )
            last_user_msg = next(
                (m["content"] for m in reversed(state["history"]) if m.get("role") == "user" and m.get("content")),
                "",
            )

            # 1. Проверяем, совпал ли финальный текст с тем, что успели спекулятивно пророутить в паузе
            spec = state.pop("speculative_route", None)
            if spec and spec.get("user_text") == clean_txt:
                route_info = spec["route_info"]
                kb_fetch_ms = 0.0
            else:
                route_info = clf_router.route(
                    user_text=clean_txt,
                    prev_bot_text=last_bot_msg,
                    prev_user_text=last_user_msg,
                    prev_clf_label=state.get("last_clf_label", ""),
                )
                kb_fetch_ms = route_info["router_ms"]

            state["last_clf_label"] = route_info.get("pred_label", "")
            emit(
                {
                    "type": "rag_chunks",
                    "kb_fetch_ms": kb_fetch_ms,
                    "speculative_hit": bool(spec and spec.get("user_text") == clean_txt),
                    "pred_label": route_info.get("pred_label"),
                    "eos_to_route_ms": round((time.perf_counter() - eos_t0) * 1000.0, 2),
                    "asr_metrics": asr_metrics,
                }
            )

            # 2. Запускаем генерацию ответа LLM + TTS
            state["history"].append({"role": "user", "content": clean_txt})
            default_llm_tts_turn(clean_txt, route_info, kb_fetch_ms, emit, cancel_ev)
        finally:
            state["turn_in_progress"] = False
            # 3. В непрерывном телефонном режиме автоматически переоткрываем ASR после хода бота
            if (
                state.get("mic_active")
                and state.get("continuous_mic", True)
                and state.get("asr_session") is None
                and not state.get("call_ended")
                and asr_engine is not None
            ):
                with asr_lock:
                    state["asr_session"] = asr_engine.new_session(
                        future_context_ms=int(state["future_context_ms"]),
                        vad_rms_threshold=float(state["vad_threshold"]),
                    )
                emit({"type": "mic_ready", "sample_rate": state["mic_sr"], "continuous": True})

    def _finish_asr_and_respond_sync(trigger_source: str, expected_sess=None):
        with asr_lock:
            sess = state["asr_session"]
            if sess is None or (expected_sess is not None and sess is not expected_sess) or state["turn_in_progress"]:
                return
            state["asr_session"] = None
            eos_t0 = time.perf_counter()
            fin = sess.flush(enable_two_pass=bool(state.get("enable_two_pass", True)))

        user_txt = (fin["text_e2e"] or fin["text_raw"] or "").strip()
        if not user_txt or (trigger_source == "auto_vad" and sess.speech_ms < 220.0 and len(user_txt) <= 2):
            # Шум или пустой хвост — молча переоткрываем микрофон без ложного хода
            if state.get("mic_active") and state.get("continuous_mic", True) and asr_engine is not None:
                with asr_lock:
                    if state["asr_session"] is None:
                        state["asr_session"] = asr_engine.new_session(
                            future_context_ms=int(state["future_context_ms"]),
                            vad_rms_threshold=float(state["vad_threshold"]),
                        )
                emit({"type": "mic_ready", "sample_rate": state["mic_sr"], "continuous": True})
            return

        asr_metrics = {
            "asr_chunk_count": fin["chunk_count"],
            "asr_chunk_avg_ms": fin["chunk_avg_ms"],
            "asr_chunk_p95_ms": fin["chunk_p95_ms"],
            "asr_flush_ms": fin["flush_ms"],
            "asr_total_compute_ms": fin["total_asr_compute_ms"],
            "asr_audio_dur_ms": fin["total_audio_ms"],
            "asr_rtf": fin["rtf"],
        }
        emit({"type": "asr_final", "trigger": trigger_source, **fin})
        _run_bot_turn_sync(user_txt, asr_metrics=asr_metrics, eos_t0=eos_t0)

    try:
        emit({"type": "stand_ready", "asr_ready": bool(asr_engine and asr_engine.ready)})
        while True:
            raw_msg = await websocket.receive()

            # Бинарные фреймы: Int16 PCM чанки (например, по 160 ms)
            if raw_msg.get("bytes") is not None:
                b = raw_msg["bytes"]
                sess = state["asr_session"]
                if sess is not None and not state["turn_in_progress"]:
                    arr = pcm16_bytes_to_float32(b)
                    in_sr = int(state["mic_sr"])

                    def _handle_mic_chunk(a=arr, s=sess, sr=in_sr):
                        with asr_lock:
                            if state["asr_session"] is not s or state["turn_in_progress"]:
                                return
                            part = s.feed_chunk(a, input_sr=sr)
                        emit({"type": "asr_partial", **part})

                        cur_txt = (part.get("text_e2e") or "").strip()
                        # Спекулятивный роутинг во время паузы >= 240 ms (пока ещё ждём EOS)
                        if (
                            part["speech_detected"]
                            and part["trailing_silence_ms"] >= 240.0
                            and cur_txt
                        ):
                            prev_spec = state.get("speculative_route")
                            if not prev_spec or prev_spec.get("user_text") != cur_txt:
                                lb = next((m["content"] for m in reversed(state["history"]) if m.get("role") == "assistant" and m.get("content")), "")
                                lu = next((m["content"] for m in reversed(state["history"]) if m.get("role") == "user" and m.get("content")), "")
                                r_spec = clf_router.route(
                                    user_text=cur_txt,
                                    prev_bot_text=lb,
                                    prev_user_text=lu,
                                    prev_clf_label=state.get("last_clf_label", ""),
                                )
                                state["speculative_route"] = {"user_text": cur_txt, "route_info": r_spec}

                        eff_sil = (
                            float(estimate_smart_eot_ms(cur_txt, base_silence_ms=float(state["silence_ms"])))
                            if state.get("smart_eot", True)
                            else float(state["silence_ms"])
                        )
                        if state["auto_vad"] and part["speech_detected"] and part["trailing_silence_ms"] >= eff_sil:
                            _finish_asr_and_respond_sync("auto_vad", expected_sess=s)

                    await asyncio.to_thread(_handle_mic_chunk)
                continue

            # Текстовые управляющие сообщения JSON
            txt = raw_msg.get("text")
            if not txt:
                continue
            msg = json.loads(txt)
            mtype = msg.get("type")

            if mtype == "mic_start":
                if asr_engine is None:
                    emit({"type": "turn_error", "detail": "GigaAM-v4 ASR is not loaded."})
                    continue
                state["mic_sr"] = int(msg.get("sample_rate", 16000))
                state["mic_active"] = True
                state["continuous_mic"] = bool(msg.get("continuous", True))

                def _open_mic():
                    with asr_lock:
                        state["asr_session"] = asr_engine.new_session(
                            future_context_ms=int(state["future_context_ms"]),
                            vad_rms_threshold=float(state["vad_threshold"]),
                        )
                    emit({"type": "mic_ready", "sample_rate": state["mic_sr"], "continuous": state["continuous_mic"]})

                await asyncio.to_thread(_open_mic)

            elif mtype == "barge_in":
                state["cancel_event"].set()
                state["turn_in_progress"] = False
                if asr_engine is not None and state.get("mic_active"):
                    def _reopen_after_barge():
                        with asr_lock:
                            state["asr_session"] = asr_engine.new_session(
                                future_context_ms=int(state["future_context_ms"]),
                                vad_rms_threshold=float(state["vad_threshold"]),
                            )
                        emit({"type": "barge_in_ack", "mic_ready": True})

                    await asyncio.to_thread(_reopen_after_barge)
                else:
                    emit({"type": "barge_in_ack", "mic_ready": False})

            elif mtype == "mic_flush":
                asyncio.create_task(asyncio.to_thread(_finish_asr_and_respond_sync, "manual_flush"))

            elif mtype == "mic_stop":
                state["mic_active"] = False
                asyncio.create_task(asyncio.to_thread(_finish_asr_and_respond_sync, "manual_stop"))

    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        state["cancel_event"].set()
        await out_q.put(None)
        writer.cancel()
