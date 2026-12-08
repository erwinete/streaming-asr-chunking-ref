/**
 * Референсный модуль захвата микрофона для потокового ASR (извлечён из voice_stand.html):
 * - нарезка в PCM16 чанки фиксированной длительности (по умолчанию 160 ms);
 * - echo-gate во время воспроизведения ответа бота (+ 220 ms эхо-хвост);
 * - кольцевой преролл 420 ms + Barge-In по RMS (> 0.032 два кадра подряд),
 *   чтобы не обрезать первые слоги при перебивании бота.
 */

export function createTelephonyMicStreamer({
  ws,
  chunkMs = 160,
  continuous = true,
  allowBargeIn = true,
  isBotCurrentlySpeaking = () => false,
  getBotAudioEndsAtMs = () => 0,
  onResetAudioPlayback = () => {},
  onMicMeter = () => {},
  onBargeIn = () => {},
}) {
  let audioCtx = null;
  let micStream = null;
  let micSource = null;
  let micProc = null;
  let micZeroGain = null;
  let micBuf = [];
  let micPreroll = [];
  let micSamplesTarget = 2560;
  let isRecording = false;
  let bargeStreak = 0;
  let lastBargeTs = 0;
  let bargePassUntil = 0;

  function ensureAudioCtx() {
    if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    if (audioCtx.state === "suspended") audioCtx.resume();
    return audioCtx;
  }

  async function startMic() {
    ensureAudioCtx();
    onResetAudioPlayback();
    micStream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });

    const sr = audioCtx.sampleRate;
    micSamplesTarget = Math.round((sr * chunkMs) / 1000);
    micBuf = [];
    micPreroll = [];
    bargeStreak = 0;
    bargePassUntil = 0;

    ws.send(JSON.stringify({ type: "mic_start", sample_rate: sr, continuous }));

    micSource = audioCtx.createMediaStreamSource(micStream);
    micProc = audioCtx.createScriptProcessor(2048, 1, 1);
    micZeroGain = audioCtx.createGain();
    micZeroGain.gain.value = 0;

    const prerollMax = Math.round(sr * 0.42); // 420 ms преролл для первых слогов при Barge-In

    micProc.onaudioprocess = (ev) => {
      if (!isRecording) return;
      const inp = ev.inputBuffer.getChannelData(0);
      let sumSq = 0;
      for (let i = 0; i < inp.length; i++) {
        const s = inp[i];
        sumSq += s * s;
      }
      const frameRms = Math.sqrt(sumSq / Math.max(1, inp.length));
      onMicMeter(frameRms);

      const nowMs = Date.now();
      const botSpeaking = isBotCurrentlySpeaking();
      const inEchoTail = !botSpeaking && nowMs < getBotAudioEndsAtMs() + 220;

      if (botSpeaking) {
        for (let i = 0; i < inp.length; i++) micPreroll.push(inp[i]);
        if (micPreroll.length > prerollMax) {
          micPreroll.splice(0, micPreroll.length - prerollMax);
        }

        if (allowBargeIn) {
          bargeStreak = frameRms > 0.032 ? bargeStreak + 1 : 0;
          if (bargeStreak >= 2 && nowMs - lastBargeTs > 700) {
            lastBargeTs = nowMs;
            bargeStreak = 0;
            bargePassUntil = nowMs + 600;
            onResetAudioPlayback();
            onBargeIn();
            if (ws && ws.readyState === 1) {
              ws.send(JSON.stringify({ type: "barge_in" }));
            }
            // Отдаём накопленный преролл, чтобы начало фразы не обрезалось
            micBuf = micPreroll.slice();
            micPreroll = [];
          } else {
            return;
          }
        } else {
          bargeStreak = 0;
          return;
        }
      } else if (inEchoTail && nowMs > bargePassUntil && frameRms < 0.015) {
        bargeStreak = 0;
        return;
      } else {
        bargeStreak = 0;
        for (let i = 0; i < inp.length; i++) micBuf.push(inp[i]);
        micPreroll = [];
      }

      // Нарезка ровными чанками (по умолчанию 160 ms) -> Int16 PCM по WebSocket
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

  return { startMic, stopMic };
}
