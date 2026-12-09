"""
Минимальный FastAPI + WebSocket обработчик для потокового GigaAM-v4 ASR по чанкам.

Протокол WebSocket (/ws/asr):
- Клиент -> Сервер (JSON): {"type": "mic_start", "sample_rate": 48000, "future_context_ms": 640, "silence_ms": 900, "continuous": true}
- Клиент -> Сервер (binary): Int16 PCM чанки (например, по 160 ms)
- Клиент -> Сервер (JSON): {"type": "mic_flush"} или {"type": "mic_stop"}
- Сервер -> Клиент (JSON):
    - {"type": "asr_partial", "chunk_idx": ..., "delta_e2e": ..., "text_e2e": ..., "trailing_silence_ms": ..., "smart_eot_ms": ...}
    - {"type": "asr_final", "trigger": "auto_vad" | "manual_flush" | "manual_stop", "text_e2e": ..., "two_pass_used": ..., "rtf": ...}
"""

import asyncio
import json
import os
import threading
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from asr_gigaam import (
    GigaAMv4StreamingASR,
    estimate_smart_eot_ms,
    pcm16_bytes_to_float32,
)

asr_engine: Optional[GigaAMv4StreamingASR] = None
asr_lock = threading.Lock()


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


app = FastAPI(title="Streaming GigaAM-v4 ASR Reference", lifespan=lifespan)


@app.websocket("/ws/asr")
async def ws_asr(websocket: WebSocket):
    await websocket.accept()
    loop = asyncio.get_running_loop()
    out_q: asyncio.Queue = asyncio.Queue()

    def emit(payload: Dict[str, Any]) -> None:
        loop.call_soon_threadsafe(out_q.put_nowait, payload)

    state: Dict[str, Any] = {
        "future_context_ms": 640,
        "auto_vad": True,
        "silence_ms": 900,
        "vad_threshold": 0.012,
        "smart_eot": True,
        "enable_two_pass": True,
        "asr_session": None,
        "mic_sr": 16000,
        "mic_active": False,
        "continuous_mic": True,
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

    def _reopen_session_locked():
        if asr_engine is None:
            return False
        state["asr_session"] = asr_engine.new_session(
            future_context_ms=int(state["future_context_ms"]),
            vad_rms_threshold=float(state["vad_threshold"]),
        )
        return True

    def _finish_asr_sync(trigger_source: str, expected_sess=None):
        with asr_lock:
            sess = state["asr_session"]
            if sess is None or (expected_sess is not None and sess is not expected_sess):
                return
            state["asr_session"] = None
            fin = sess.flush(enable_two_pass=bool(state.get("enable_two_pass", True)))

        user_txt = (fin["text_e2e"] or fin["text_raw"] or "").strip()
        if user_txt and not (trigger_source == "auto_vad" and sess.speech_ms < 220.0 and len(user_txt) <= 2):
            emit({"type": "asr_final", "trigger": trigger_source, **fin})

        # Если поток непрерывный — сразу открываем новую сессию под следующую фразу
        if state.get("mic_active") and state.get("continuous_mic", True):
            with asr_lock:
                opened = _reopen_session_locked()
            if opened:
                emit({"type": "mic_ready", "sample_rate": state["mic_sr"], "continuous": True})

    try:
        emit({"type": "asr_ready", "ready": bool(asr_engine and asr_engine.ready)})
        while True:
            raw_msg = await websocket.receive()

            # 1. Входящий бинарный PCM16-чанк
            if raw_msg.get("bytes") is not None:
                b = raw_msg["bytes"]
                sess = state["asr_session"]
                if sess is not None:
                    arr = pcm16_bytes_to_float32(b)
                    in_sr = int(state["mic_sr"])

                    def _handle_chunk(a=arr, s=sess, sr=in_sr):
                        with asr_lock:
                            if state["asr_session"] is not s:
                                return
                            part = s.feed_chunk(a, input_sr=sr)
                        emit({"type": "asr_partial", **part})

                        cur_txt = (part.get("text_e2e") or "").strip()
                        eff_sil = (
                            float(estimate_smart_eot_ms(cur_txt, base_silence_ms=float(state["silence_ms"])))
                            if state.get("smart_eot", True)
                            else float(state["silence_ms"])
                        )
                        if state["auto_vad"] and part["speech_detected"] and part["trailing_silence_ms"] >= eff_sil:
                            _finish_asr_sync("auto_vad", expected_sess=s)

                    await asyncio.to_thread(_handle_chunk)
                continue

            # 2. Управляющие JSON-сообщения
            txt = raw_msg.get("text")
            if not txt:
                continue
            msg = json.loads(txt)
            mtype = msg.get("type")

            if mtype == "mic_start":
                if asr_engine is None:
                    emit({"type": "asr_error", "detail": "GigaAM-v4 ASR is not loaded."})
                    continue
                state["mic_sr"] = int(msg.get("sample_rate", 16000))
                state["mic_active"] = True
                for k in ("future_context_ms", "silence_ms", "vad_threshold", "auto_vad", "smart_eot", "enable_two_pass"):
                    if k in msg and msg[k] is not None:
                        state[k] = msg[k]
                if "continuous" in msg:
                    state["continuous_mic"] = bool(msg["continuous"])

                def _open_mic():
                    with asr_lock:
                        _reopen_session_locked()
                    emit({
                        "type": "mic_ready",
                        "sample_rate": state["mic_sr"],
                        "future_context_ms": state["future_context_ms"],
                        "continuous": state["continuous_mic"],
                    })

                await asyncio.to_thread(_open_mic)

            elif mtype == "mic_flush":
                asyncio.create_task(asyncio.to_thread(_finish_asr_sync, "manual_flush"))

            elif mtype == "mic_stop":
                state["mic_active"] = False
                asyncio.create_task(asyncio.to_thread(_finish_asr_sync, "manual_stop"))

    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        await out_q.put(None)
        writer.cancel()
