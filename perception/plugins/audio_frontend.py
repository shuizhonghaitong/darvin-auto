#!/usr/bin/env python3
"""
plugins/audio_frontend.py — Fan-noise front-end for the robot ASR card.

The microphone of this robot always carries a stationary, low-frequency
cooling-fan noise floor. A raw SenseVoice/Paraformer decode of that audio is
exactly where the historical "low recognition in the real fan / background-noise
environment" loss comes from. This module is a deterministic, model-free
pre-processing chain applied to the *segmented utterance buffer* the VAD has
already accumulated, before it is handed to the offline ASR decoder:

    high-pass  ->  steady-state spectral subtraction  ->  AGC

* **high-pass** (zero-phase, two cascaded biquad sections) cuts the sub-~110 Hz
  rumble a fan produces and that carries no speech content;
* **steady-state spectral subtraction** estimates the (stationary) fan spectrum
  as a low percentile of the magnitude STFT across time and removes it with an
  over-subtraction factor and a spectral floor (classic "improved" spectral
  subtraction). Stationary noise is precisely the fan case;
* **AGC** restores a consistent speech level after suppression so the decoder
  sees the same input scale whether the fan is loud or quiet.

Design constraints honoured here:

* **numpy only** — no scipy, no ONNX, nothing to download or bake and no extra
  image dependency, so the offline / "no runtime download" contract is
  untouched and the build does not grow;
* **frame-independent / zero-phase** — it runs on a whole utterance, never
  across ROS2 chunk boundaries, so there is no filter state to desynchronise;
* **defensive, not silent** — any numeric failure logs a warning and returns
  the *raw* buffer unchanged. A broken front-end must never turn a real
  utterance into silence or an empty transcript: the worst it can do is be a
  no-op, and that no-op is logged, not swallowed.

An optional GT-CRN neural denoiser (``gtcrn_simple.onnx``) can be enabled on
top via ``frontend.denoise``; it is OFF by default because the DSP chain
already targets the stationary fan and a second ONNX load in the transcription
worker is a resource / readiness risk on a 4 GiB, two-instance edge box.
"""

from __future__ import annotations

import logging
import os

import numpy as np

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000


# ── numpy DSP primitives (no scipy) ───────────────────────────────────────────

def _lfilter(b, a, x):
    """Direct-form II transposed FIR/IIR filter, numpy-only (single pass)."""
    b = np.asarray(b, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)
    if a[0] != 1.0:
        b = b / a[0]
        a = a / a[0]
    nb, na = len(b), len(a)
    y = np.zeros_like(x, dtype=np.float64)
    z1 = np.zeros(na - 1)
    for n in range(len(x)):
        zi = x[n] + z1[0]
        z1[0] = z1[1] - a[1] * zi if na > 2 else -a[1] * zi
        # generic shift
        for k in range(na - 1, 1, -1):
            z1[k - 1] = z1[k] - a[k] * zi
        acc = b[0] * zi
        for k in range(1, nb):
            acc += b[k] * z1[k - 1] if k - 1 < len(z1) else b[k] * 0.0
        y[n] = acc
    return y


def _biquad(b0, b1, b2, a1, a2, x):
    """Direct-form I second-order section (correct x- and y-history)."""
    xn = np.asarray(x, dtype=np.float64)
    y = np.empty_like(xn)
    x1 = x2 = y1 = y2 = 0.0
    for n in range(len(xn)):
        yn = b0 * xn[n] + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        y[n] = yn
        x2, x1 = x1, xn[n]
        y2, y1 = y1, yn
    return y


def _hp_biquad_coeffs(f0, fs, q=0.7071):
    w0 = 2.0 * np.pi * f0 / fs
    cw, sw = np.cos(w0), np.sin(w0)
    alpha = sw / (2.0 * q)
    b = np.array([(1.0 + cw) / 2.0, -(1.0 + cw), (1.0 + cw) / 2.0]) / (1.0 + alpha)
    a = np.array([1.0, -2.0 * cw / (1.0 + alpha), (1.0 - alpha) / (1.0 + alpha)])
    return b, a


def _highpass(x, cutoff, fs=SAMPLE_RATE, sections=2):
    """Zero-phase cascaded high-pass (forward then backward on a padded signal)."""
    pad = max(16, int(0.02 * fs))
    xp = np.pad(x, (pad, pad), mode="reflect").astype(np.float64)
    out = xp
    for _ in range(sections):
        b, a = _hp_biquad_coeffs(cutoff, fs)
        b0, b1, b2 = b
        a1, a2 = a[1], a[2]
        out = _biquad(b0, b1, b2, a1, a2, out)
        out = _biquad(b0, b1, b2, a1, a2, out[::-1])[::-1]
    return out[pad:len(out) - pad].astype(np.float32)


def _stft(x, nfft=512, hop=128):
    win = np.hanning(nfft + 1)[:-1].astype(np.float64)
    pad = nfft // 2
    xp = np.pad(x, (pad, pad), mode="reflect").astype(np.float64)
    nframes = 1 + (len(xp) - nfft) // hop
    if nframes < 1:
        nframes = 1
    idx = np.arange(nfft)[None, :] + hop * np.arange(nframes)[:, None]
    idx = np.minimum(idx, len(xp) - 1)
    frames = xp[idx] * win[None, :]
    return np.fft.rfft(frames, axis=1), win, hop, pad


def _istft(spec, win, hop, pad, xlen):
    nfr = spec.shape[0]
    ifft = np.fft.irfft(spec, n=win.size, axis=1)
    w2 = win ** 2
    nfft = win.size
    out = np.zeros((nfr - 1) * hop + nfft)
    wout = np.zeros_like(out)
    for k in range(nfr):
        s = k * hop
        out[s:s + nfft] += ifft[k] * win
        wout[s:s + nfft] += w2
    wout[wout < 1e-8] = 1e-8
    out /= wout
    return out[pad:pad + xlen].astype(np.float32)


def _spectral_subtract(x, over_sub=2.0, floor_db=-35.0, nfft=512, hop=128, noise_pct=15.0):
    """Improved spectral subtraction for stationary (fan) noise, numpy-only."""
    spec, win, hop, pad = _stft(x, nfft, hop)
    mag = np.abs(spec)
    ang = np.angle(spec)
    noise = np.percentile(mag, noise_pct, axis=1, keepdims=True)
    noise = np.maximum(noise, mag.max(initial=0.0) * 1e-4)
    est = mag - over_sub * noise
    est = np.maximum(est, mag * (10.0 ** (floor_db / 20.0)))
    new_spec = est * np.exp(1j * ang)
    return _istft(new_spec, win, hop, pad, len(x))


def _agc(x, target_rms=0.08, max_gain=8.0):
    rms = float(np.sqrt(np.mean(np.square(x)))) + 1e-9
    gain = min(target_rms / rms, max_gain)
    return (x * gain).astype(np.float32)


def _gtcrn_denoise(x, model):
    """GT-CRN neural enhancement. Version-tolerant: the Jetson image ships
    sherpa-onnx 1.13.x (``GtcrnModelConfig``) while newer wheels use the nested
    ``OfflineSpeechDenoiserGtcrnModelConfig`` under ``.model``. Both are handled."""
    global _GTCRN_CACHE
    import sherpa_onnx  # lazy: only when denoise is enabled

    cache = globals().get("_GTCRN_CACHE")
    if cache is None or cache.get("model") != model:
        gtcrn_cfg = None
        if hasattr(sherpa_onnx, "OfflineSpeechDenoiserGtcrnModelConfig"):
            gtcrn_cfg = sherpa_onnx.OfflineSpeechDenoiserGtcrnModelConfig(model=model)
        elif hasattr(sherpa_onnx, "GtcrnModelConfig"):
            gtcrn_cfg = sherpa_onnx.GtcrnModelConfig(model=model)
        else:
            raise RuntimeError("this sherpa_onnx has no GT-CRN config; denoise disabled")
        if hasattr(sherpa_onnx, "OfflineSpeechDenoiserModelConfig"):
            cfg = sherpa_onnx.OfflineSpeechDenoiserConfig(
                model=sherpa_onnx.OfflineSpeechDenoiserModelConfig(gtcrn=gtcrn_cfg))
        else:
            cfg = sherpa_onnx.OfflineSpeechDenoiserConfig(gtcrn=gtcrn_cfg)
        ns = sherpa_onnx.OfflineSpeechDenoiser(cfg)
        globals()["_GTCRN_CACHE"] = {"model": model, "ns": ns}
        cache = globals()["_GTCRN_CACHE"]
    ns_ = cache["ns"]
    if hasattr(sherpa_onnx, "OfflineSpeechDenoiserSource"):  # sherpa-onnx 1.13.x
        src = sherpa_onnx.OfflineSpeechDenoiserSource(samples=list(x), sample_rate=SAMPLE_RATE)
        out = ns_.run(src)
    else:  # sherpa-onnx >= 2.x: run(samples, sample_rate) -> DenoisedAudio
        out = ns_.run(samples=list(x), sample_rate=SAMPLE_RATE)
    samples = out.samples
    return np.asarray(samples, dtype=np.float32)


def _rebase_denoise_path(path: str) -> str:
    """Map a historical /models/... denoise path onto PHANTHY_MODELS_DIR so the
    baked copy inside the image is found (mirrors plugins/asr.py:_rebase_model_dir)."""
    root = os.environ.get("PHANTHY_MODELS_DIR", "/models")
    if path.startswith("/models/") and root != "/models":
        return root.rstrip("/") + path[len("/models"):]
    return path


class AudioFrontend:
    """A composable fan-noise front-end applied to 16 kHz mono PCM16 buffers."""

    def __init__(self, enabled=True, hpf_cutoff=100.0, ss_enabled=False, ss_over=1.2,
                 ss_floor_db=-25.0, agc_enabled=False, agc_target_rms=0.08,
                 agc_max_gain=8.0, denoise_model=None, sample_rate=SAMPLE_RATE):
        # Defaults are the measured winner of the competition-244 front-end
        # panel (see config.yaml): HPF alone; spectral subtraction and AGC
        # were measured to hurt on this domain and default off.
        self.enabled = bool(enabled)
        self.hpf_cutoff = float(hpf_cutoff)
        self.ss_enabled = bool(ss_enabled)
        self.ss_over = float(ss_over)
        self.ss_floor_db = float(ss_floor_db)
        self.agc_enabled = bool(agc_enabled)
        self.agc_target_rms = float(agc_target_rms)
        self.agc_max_gain = float(agc_max_gain)
        self.denoise_model = denoise_model
        self.sample_rate = int(sample_rate)
        self._warned = False

    def describe(self):
        if not self.enabled:
            return "off"
        parts = [f"hpf={self.hpf_cutoff:.0f}Hz"]
        if self.ss_enabled:
            parts.append(f"ss(over={self.ss_over:g},floor={self.ss_floor_db:g}dB)")
        if self.denoise_model:
            parts.append("gtcrn")
        if self.agc_enabled:
            parts.append(f"agc(target={self.agc_target_rms:g},cap={self.agc_max_gain:g}x)")
        return "+".join(parts)

    def process(self, pcm16, sample_rate=None):
        """Processed PCM16 (same rate/width). Never raises; on any problem the
        raw input is returned so ASR keeps working (degradation is logged)."""
        if not self.enabled or len(pcm16) // 2 < 256:  # < 16 ms: nothing to clean
            return pcm16
        try:
            x = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0
            x = x.copy()
            if self.hpf_cutoff > 0:
                x = _highpass(x, self.hpf_cutoff, self.sample_rate)
            if self.ss_enabled and x.size >= 512:
                x = _spectral_subtract(x, self.ss_over, self.ss_floor_db)
            if self.denoise_model and os.path.exists(self.denoise_model):
                x = _gtcrn_denoise(x, self.denoise_model)
            if self.agc_enabled:
                x = _agc(x, self.agc_target_rms, self.agc_max_gain)
            x = np.clip(x, -1.0, 1.0)
            return (x * 32767).astype(np.int16).tobytes()
        except Exception:
            if not self._warned:
                log.warning("[asr-frontend] front-end failed; passing raw audio "
                            "through (ASR continues without enhancement).", exc_info=True)
                self._warned = True
            return pcm16


def build_from_config(cfg):
    """Build an :class:`AudioFrontend` from the ``asr:`` config block.

    A stock config with no ``frontend:`` section still yields an enabled DSP
    front-end (the safe default for this noisy-robot domain); a later config
    flip needs no code change.
    """
    fc = (cfg.get("frontend") or {}) if isinstance(cfg, dict) else {}
    denoise = fc.get("denoise", False)
    denoise_model = None
    if denoise is True:
        denoise_model = _rebase_denoise_path(fc.get("denoise_model", "/models/sherpa-onnx/denoise/gtcrn_simple.onnx"))
    elif isinstance(denoise, str) and denoise:
        denoise_model = denoise
    return AudioFrontend(
        enabled=bool(fc.get("enabled", True)),
        hpf_cutoff=float(fc.get("hpf_cutoff", 100.0)),
        ss_enabled=bool(fc.get("spectral_subtraction", False)),
        ss_over=float(fc.get("ss_over", 1.2)),
        ss_floor_db=float(fc.get("ss_floor_db", -25.0)),
        agc_enabled=bool(fc.get("agc", False)),
        agc_target_rms=float(fc.get("agc_target_rms", 0.08)),
        agc_max_gain=float(fc.get("agc_max_gain", 8.0)),
        denoise_model=denoise_model,
        sample_rate=int(fc.get("sample_rate", SAMPLE_RATE)),
    )
