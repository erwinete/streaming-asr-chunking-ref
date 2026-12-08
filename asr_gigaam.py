import math
import os
import re
import statistics
import sys
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import safetensors.torch
import soundfile as sf
import torch
import torchaudio
from scipy.signal import resample_poly

_ffmpeg_dir = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Microsoft", "WinGet", "Links")
if os.path.isdir(_ffmpeg_dir) and _ffmpeg_dir not in os.environ.get("PATH", ""):
    os.environ["PATH"] = _ffmpeg_dir + os.pathsep + os.environ.get("PATH", "")


def _sf_load(path, *args, **kwargs):
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    return torch.from_numpy(data.T), sr


torchaudio.load = _sf_load

TARGET_ASR_SR = 16000


def resample_to_16k(audio: np.ndarray, orig_sr: int) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0 or orig_sr == TARGET_ASR_SR:
        return arr
    g = math.gcd(int(orig_sr), TARGET_ASR_SR)
    up = TARGET_ASR_SR // g
    down = int(orig_sr) // g
    return resample_poly(arr, up, down).astype(np.float32, copy=False)


def pcm16_bytes_to_float32(raw_bytes: bytes) -> np.ndarray:
    if not raw_bytes:
        return np.zeros(0, dtype=np.float32)
    arr = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32)
    return arr / 32768.0


_SHORT_COMPLETE_RE = re.compile(
    r"^(?:(?:спасибо|благодарю)(?:\s+(?:большое|вам))?(?:\s*,?\s*(?:до\s+свидания|всего\s+доброго|пока))?|до\s+свидания|всего\s+доброго|переведите\s+(?:меня\s+)?на\s+(?:оператора|специалиста)|соедините\s+(?:меня\s+)?со?\s+(?:оператором|специалистом))$",
    re.IGNORECASE,
)
_INCOMPLETE_TAIL_RE = re.compile(
    r"(?:\b(?:и|а|но|или|что|чтобы|как|если|когда|потому|для|по|на|в|во|с|со|к|ко|у|от|до|при|про|из|без|под|над|о|об|номер|договор|сумма|тысяч|рублей|хотел|могу|нужно|надо|подскажите(?:\s+пожалуйста)?|скажите(?:\s+пожалуйста)?|уточните(?:\s+пожалуйста)?|почему|зачем|сколько|где|какие|какой|какая)\b|,|—|\.\.\.)$",
    re.IGNORECASE,
)


def estimate_smart_eot_ms(text_e2e: str, base_silence_ms: float = 900.0) -> float:
    """Adaptive endpointing threshold that waits patiently for caller completion."""
    s = re.sub(r"\s+", " ", (text_e2e or "").strip())
    if not s:
        return float(base_silence_ms)
    low = s.lower().strip(" .!?,")
    if _SHORT_COMPLETE_RE.match(low):
        return min(float(base_silence_ms), 700.0)
    if _INCOMPLETE_TAIL_RE.search(s.strip()):
        return max(float(base_silence_ms), 1300.0)
    return float(base_silence_ms)


@dataclass
class ASRStreamSession:
    stream: object
    future_context_ms: int = 160
    vad_rms_threshold: float = 0.012
    vad_model: Optional[object] = None
    asr_model: Optional[object] = None
    cuda_stream: Optional[Any] = None
    vad_prob_threshold: float = 0.45
    e2e_parts: List[str] = field(default_factory=list)
    raw_parts: List[str] = field(default_factory=list)
    chunk_times_ms: List[float] = field(default_factory=list)
    chunk_idx: int = 0
    total_audio_samples: int = 0
    speech_detected: bool = False
    speech_ms: float = 0.0
    trailing_silence_ms: float = 0.0
    last_vad_prob: float = 0.0
    flushed: bool = False
    _vad_ring: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    _utterance_chunks: List[np.ndarray] = field(default_factory=list)
    _utterance_samples_kept: int = 0

    def feed_chunk(self, audio_f32: np.ndarray, input_sr: int = TARGET_ASR_SR) -> Dict[str, object]:
        wav16 = resample_to_16k(audio_f32, input_sr)
        if wav16.size == 0 or self.flushed:
            cur_e2e = "".join(self.e2e_parts).strip()
            return {
                "chunk_idx": self.chunk_idx,
                "chunk_audio_ms": 0.0,
                "compute_ms": 0.0,
                "rms": 0.0,
                "vad_prob": 0.0,
                "vad_speaking": False,
                "speech_detected": self.speech_detected,
                "trailing_silence_ms": round(self.trailing_silence_ms, 1),
                "smart_eot_ms": estimate_smart_eot_ms(cur_e2e),
                "delta_e2e": "",
                "delta_raw": "",
                "text_e2e": cur_e2e,
                "text_raw": "".join(self.raw_parts).strip(),
            }

        self.chunk_idx += 1
        self.total_audio_samples += wav16.size
        chunk_ms = wav16.size * 1000.0 / TARGET_ASR_SR
        rms = float(np.sqrt(np.mean(wav16 * wav16)))

        # Keep rolling 0.8s window for Conformer VAD & up to 20s utterance buffer for optional 2-pass decode
        if self._utterance_samples_kept < 20 * TARGET_ASR_SR:
            self._utterance_chunks.append(wav16.copy())
            self._utterance_samples_kept += wav16.size
        self._vad_ring = np.concatenate([self._vad_ring, wav16])[-int(0.8 * TARGET_ASR_SR) :]

        stream_ctx = torch.cuda.stream(self.cuda_stream) if self.cuda_stream is not None else nullcontext()
        vad_prob = 0.0
        if self.vad_model is not None and rms >= 0.0012 and self._vad_ring.size >= 400:
            try:
                with stream_ctx:
                    probs = self.vad_model.speech_probs(torch.from_numpy(self._vad_ring))
                if probs.numel() > 0:
                    n_tail = max(1, int(round(chunk_ms / 40.0)))
                    vad_prob = float(probs[-n_tail:].max().item())
            except Exception:
                vad_prob = 1.0 if rms >= self.vad_rms_threshold else 0.0
            # Hysteresis: 0.45 enters speech, 0.35 keeps speech active
            eff_thresh = 0.35 if (self.speech_detected and self.trailing_silence_ms == 0.0) else self.vad_prob_threshold
            speaking = vad_prob >= eff_thresh
        else:
            speaking = rms >= self.vad_rms_threshold
            vad_prob = 1.0 if speaking else 0.0
        self.last_vad_prob = vad_prob

        if speaking:
            self.speech_detected = True
            self.speech_ms += chunk_ms
            self.trailing_silence_ms = 0.0
        elif self.speech_detected:
            self.trailing_silence_ms += chunk_ms

        t0 = time.perf_counter()
        with stream_ctx:
            res = self.stream.transcribe_partial(torch.from_numpy(wav16))
        if self.cuda_stream is not None:
            self.cuda_stream.synchronize()
        elif torch.cuda.is_available():
            torch.cuda.synchronize()
        compute_ms = (time.perf_counter() - t0) * 1000.0
        self.chunk_times_ms.append(compute_ms)

        delta_e2e = res["e2e"].text if isinstance(res, dict) else str(res)
        delta_raw = res["raw"].text if isinstance(res, dict) and "raw" in res else delta_e2e
        if delta_e2e:
            self.e2e_parts.append(delta_e2e)
        if delta_raw:
            self.raw_parts.append(delta_raw)

        cur_e2e = "".join(self.e2e_parts).strip()
        return {
            "chunk_idx": self.chunk_idx,
            "chunk_audio_ms": round(chunk_ms, 1),
            "compute_ms": round(compute_ms, 2),
            "rms": round(rms, 5),
            "vad_prob": round(vad_prob, 3),
            "vad_speaking": speaking,
            "speech_detected": self.speech_detected,
            "trailing_silence_ms": round(self.trailing_silence_ms, 1),
            "smart_eot_ms": estimate_smart_eot_ms(cur_e2e),
            "delta_e2e": delta_e2e,
            "delta_raw": delta_raw,
            "text_e2e": cur_e2e,
            "text_raw": "".join(self.raw_parts).strip(),
        }

    def flush(self, enable_two_pass: bool = True) -> Dict[str, object]:
        if self.flushed:
            return {
                "text_e2e": "".join(self.e2e_parts).strip(),
                "text_raw": "".join(self.raw_parts).strip(),
                "flush_ms": 0.0,
                "two_pass_used": False,
                "chunk_count": self.chunk_idx,
                "chunk_avg_ms": 0.0,
                "chunk_p95_ms": 0.0,
                "total_asr_compute_ms": 0.0,
                "total_audio_ms": round(self.total_audio_samples * 1000.0 / TARGET_ASR_SR, 1),
                "rtf": 0.0,
            }
        self.flushed = True
        t0 = time.perf_counter()
        stream_ctx = torch.cuda.stream(self.cuda_stream) if self.cuda_stream is not None else nullcontext()
        with stream_ctx:
            res = self.stream.flush()
        if self.cuda_stream is not None:
            self.cuda_stream.synchronize()
        elif torch.cuda.is_available():
            torch.cuda.synchronize()

        delta_e2e = res["e2e"].text if isinstance(res, dict) else str(res)
        delta_raw = res["raw"].text if isinstance(res, dict) and "raw" in res else delta_e2e
        if delta_e2e:
            self.e2e_parts.append(delta_e2e)
        if delta_raw:
            self.raw_parts.append(delta_raw)

        text_e2e = "".join(self.e2e_parts).strip()
        text_raw = "".join(self.raw_parts).strip()
        two_pass_used = False

        # Full global-context 2-pass decode on every utterance >= 0.25s for maximum GigaAM-v4 accuracy
        if (
            enable_two_pass
            and self.asr_model is not None
            and self._utterance_chunks
            and self.total_audio_samples >= int(0.25 * TARGET_ASR_SR)
        ):
            try:
                full_wav = np.concatenate(self._utterance_chunks).astype(np.float32, copy=False)
                inner = self.asr_model.model
                dev = inner._device
                wav_t = torch.from_numpy(full_wav).to(device=dev, dtype=torch.float32).unsqueeze(0)
                lens_t = torch.tensor([full_wav.size], device=dev, dtype=torch.long)
                with torch.inference_mode():
                    enc, enc_lens = inner.forward(wav_t, lens_t, future_context_ms=None)
                    dec = inner._decode(enc, enc_lens, lens_t, False)
                if "e2e" in dec and dec["e2e"]:
                    cand_e2e = (dec["e2e"][0][0] or "").strip()
                    if cand_e2e:
                        text_e2e = cand_e2e
                        two_pass_used = True
                if "raw" in dec and dec["raw"]:
                    cand_raw = (dec["raw"][0][0] or "").strip()
                    if cand_raw:
                        text_raw = cand_raw
                if self.cuda_stream is not None:
                    self.cuda_stream.synchronize()
                elif torch.cuda.is_available():
                    torch.cuda.synchronize()
            except Exception:
                pass

        flush_ms = (time.perf_counter() - t0) * 1000.0
        total_audio_ms = self.total_audio_samples * 1000.0 / TARGET_ASR_SR
        total_compute_ms = sum(self.chunk_times_ms) + flush_ms
        avg_ms = statistics.mean(self.chunk_times_ms) if self.chunk_times_ms else 0.0
        p95_ms = (
            float(np.percentile(self.chunk_times_ms, 95))
            if len(self.chunk_times_ms) >= 2
            else (self.chunk_times_ms[0] if self.chunk_times_ms else 0.0)
        )
        return {
            "text_e2e": text_e2e,
            "text_raw": text_raw,
            "flush_ms": round(flush_ms, 2),
            "two_pass_used": two_pass_used,
            "chunk_count": self.chunk_idx,
            "chunk_avg_ms": round(avg_ms, 2),
            "chunk_p95_ms": round(p95_ms, 2),
            "total_asr_compute_ms": round(total_compute_ms, 2),
            "total_audio_ms": round(total_audio_ms, 1),
            "rtf": round(total_compute_ms / max(total_audio_ms, 1.0), 4),
        }


class GigaAMv4StreamingASR:
    """Resident streaming GigaAM-v4 RNN-T ASR (160/320/640 ms future context)."""

    def __init__(
        self,
        model_dir: Optional[str] = None,
        device: str = "cuda",
        fp16_encoder: bool = True,
    ):
        self.model_dir = Path(model_dir or os.environ.get("GIGAAM_MODEL_DIR", "./models/GigaAM-v4"))
        self.device = device
        weights = self.model_dir / "model.safetensors"
        if not weights.is_file():
            raise FileNotFoundError(
                f"GigaAM-v4 weights not found at {weights}. Download GigaAM-v4 assets into {self.model_dir}."
            )
        t0 = time.perf_counter()
        # Instantiate directly without transformers v5 meta-device init context
        # (torchaudio MelScale creates CPU filterbank tensors during __init__).
        model_dir_str = str(self.model_dir)
        if model_dir_str not in sys.path:
            sys.path.insert(0, model_dir_str)
        import modeling_gigaam as mg

        cfg = mg.GigaAMConfig.from_pretrained(model_dir_str, local_files_only=True)
        cfg._tokenizer_paths = {
            Path(node["model_path"]).name: str(self.model_dir / Path(node["model_path"]).name)
            for node in cfg.cfg.get("decodings", {}).values()
            if node.get("model_path")
        }
        model = mg.GigaAMModel(cfg)
        sd = safetensors.torch.load_file(str(weights), device="cpu")
        model.load_state_dict(sd, strict=True)
        object.__setattr__(
            model,
            "_longform_vad_asset_paths",
            (str(self.model_dir / "vad.safetensors"), str(self.model_dir / "vad_config.json")),
        )
        model.to(device)
        if torch.device(device).type == "cuda":
            enc_dtype = torch.float16 if fp16_encoder else torch.float32
            model.model.encoder.to(dtype=enc_dtype)
            model.model.preprocessor.float()
            if hasattr(model.model, "heads"):
                model.model.heads.float()
            model.model.cfg.encoder_autocast_dtype = "float16" if fp16_encoder else "float32"
        else:
            model.model.float()
            model.model.cfg.encoder_autocast_dtype = "float32"
        self.model = model.eval()
        vad_w = self.model_dir / "vad.safetensors"
        vad_c = self.model_dir / "vad_config.json"
        self.vad_model = None
        if vad_w.is_file() and vad_c.is_file():
            try:
                self.vad_model = mg._load_vad_from_assets(str(vad_w), str(vad_c), device=device)
            except Exception:
                self.vad_model = None
        self.load_s = round(time.perf_counter() - t0, 2)
        self.engine_name = "gigaam-v4-rnnt"
        self.cuda_stream = None
        self.ready = False

    def warmup(self, future_context_ms: int = 160) -> Dict[str, object]:
        t0 = time.perf_counter()
        sess = self.new_session(future_context_ms=future_context_ms)
        dummy = (np.sin(np.linspace(0, 20, int(0.32 * TARGET_ASR_SR))) * 0.02).astype(np.float32)
        sess.feed_chunk(dummy, TARGET_ASR_SR)
        sess.feed_chunk(dummy, TARGET_ASR_SR)
        sess.flush(enable_two_pass=False)

        # Benchmark clean warm latency on one 320 ms packet
        sess2 = self.new_session(future_context_ms=future_context_ms)
        r = sess2.feed_chunk(dummy, TARGET_ASR_SR)
        f = sess2.flush(enable_two_pass=False)
        self.ready = True
        return {
            "asr_engine": self.engine_name,
            "asr_vad": "gigaam-v4-conformer-vad" if self.vad_model is not None else "rms-fallback",
            "asr_load_s": self.load_s,
            "asr_warmup_s": round(time.perf_counter() - t0, 2),
            "asr_warm_chunk_320ms_compute_ms": r["compute_ms"],
            "asr_warm_flush_ms": f["flush_ms"],
        }

    def new_session(
        self,
        future_context_ms: int = 160,
        vad_rms_threshold: float = 0.012,
    ) -> ASRStreamSession:
        if future_context_ms not in (160, 320, 640):
            future_context_ms = 160
        stream = self.model.create_stream(future_context_ms=future_context_ms)
        return ASRStreamSession(
            stream=stream,
            future_context_ms=future_context_ms,
            vad_rms_threshold=vad_rms_threshold,
            vad_model=self.vad_model,
            asr_model=self.model,
            cuda_stream=self.cuda_stream,
        )

    def transcribe_file_full(self, wav_path: str) -> Dict[str, object]:
        t0 = time.perf_counter()
        stream_ctx = torch.cuda.stream(self.cuda_stream) if self.cuda_stream is not None else nullcontext()
        with stream_ctx:
            res = self.model.transcribe(str(wav_path))
        if self.cuda_stream is not None:
            self.cuda_stream.synchronize()
        elif torch.cuda.is_available():
            torch.cuda.synchronize()
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "e2e": res["e2e"].text if isinstance(res, dict) else str(res),
            "raw": res["raw"].text if isinstance(res, dict) and "raw" in res else "",
            "elapsed_ms": ms,
        }
