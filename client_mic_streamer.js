/**
 * Клиентский WebAudio-модуль для потокового ASR:
 * - захват микрофона через getUserMedia;
 * - буферизация и нарезка на чанки фиксированной длительности (по умолчанию 160 ms);
 * - конвертация Float32 [-1..1] -> Int16 PCM и отправка бинарных фреймов по WebSocket.
 */

export function createMicChunkStreamer({
  ws,
  chunkMs = 160,
  futureContextMs = 640,
  silenceMs = 900,
  continuous = true,
  onMicMeter = () => {},
}) {
  let audioCtx = null;
  let micStream = null;
  let micSource = null;
  let micProc = null;
  let micZeroGain = null;
  let micBuf = [];
  let micSamplesTarget = 2560;
  let isRecording = false;

  function ensureAudioCtx() {
    if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    if (audioCtx.state === "suspended") audioCtx.resume();
    return audioCtx;
  }

  async function startMic() {
    ensureAudioCtx();
    micStream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });

    const sr = audioCtx.sampleRate;
    micSamplesTarget = Math.round((sr * chunkMs) / 1000);
    micBuf = [];

    ws.send(
      JSON.stringify({
        type: "mic_start",
        sample_rate: sr,
        future_context_ms: futureContextMs,
        silence_ms: silenceMs,
        continuous,
      })
    );

    micSource = audioCtx.createMediaStreamSource(micStream);
    micProc = audioCtx.createScriptProcessor(2048, 1, 1);
    micZeroGain = audioCtx.createGain();
    micZeroGain.gain.value = 0;

    micProc.onaudioprocess = (ev) => {
      if (!isRecording) return;
      const inp = ev.inputBuffer.getChannelData(0);

      let sumSq = 0;
      for (let i = 0; i < inp.length; i++) {
        const s = inp[i];
        sumSq += s * s;
        micBuf.push(s);
      }
      onMicMeter(Math.sqrt(sumSq / Math.max(1, inp.length)));

      // Нарезка ровными чанками по micSamplesTarget (160 ms) -> Int16 PCM по WebSocket
      while (micBuf.length >= micSamplesTarget) {
        const slice = micBuf.splice(0, micSamplesTarget);
        const pcm = new Int16Array(slice.length);
        for (let i = 0; i < slice.length; i++) {
          const v = Math.max(-1, Math.min(1, slice[i]));
          pcm[i] = v < 0 ? v * 32768 : v * 32767;
        }
        if (ws && ws.readyState === 1) ws.send(pcm.buffer);
      }
    };

    micSource.connect(micProc);
    micProc.connect(micZeroGain);
    micZeroGain.connect(audioCtx.destination);
    isRecording = true;
  }

  function flushMic() {
    if (ws && ws.readyState === 1) {
      ws.send(JSON.stringify({ type: "mic_flush" }));
    }
  }

  function stopMic(sendStop = true) {
    if (!isRecording) return;
    isRecording = false;
    if (micProc) {
      micProc.disconnect();
      micProc = null;
    }
    if (micZeroGain) {
      micZeroGain.disconnect();
      micZeroGain = null;
    }
    if (micSource) {
      micSource.disconnect();
      micSource = null;
    }
    if (micStream) {
      micStream.getTracks().forEach((t) => t.stop());
      micStream = null;
    }
    if (sendStop && ws && ws.readyState === 1) {
      ws.send(JSON.stringify({ type: "mic_stop" }));
    }
  }

  return { startMic, flushMic, stopMic };
}
