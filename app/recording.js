// The sound that was received.

/** Of the recording, and of what the decoder gets. */
export const RATE = 16000

/** The last `seconds` of the sound, in memory: 115 MB for an hour, taken as it fills. */
export class Recording {
  #blocks = []
  #count
  /** Samples written in all. */
  length = 0

  constructor(seconds = 3600, block = 60 * RATE) {
    this.block = block
    this.capacity = seconds * RATE
    this.#count = Math.ceil(this.capacity / block) + 1      // one is always being written over
  }

  get seconds() { return this.length / RATE }

  write(samples) {
    let done = 0
    while (done < samples.length) {
      const n = Math.floor(this.length / this.block) % this.#count
      const at = this.length % this.block
      const block = this.#blocks[n] ??= new Int16Array(this.block)
      const part = Math.min(this.block - at, samples.length - done)
      for (let i = 0; i < part; i++) block[at + i] = Math.max(-32768, Math.min(32767, Math.round(samples[done + i] * 32768)))
      this.length += part
      done += part
    }
  }

  /** The sound between these times, or as much of it as there is; null if it is gone. */
  read(from, to) {
    const first = Math.max(Math.round(from * RATE), this.length - this.capacity, 0)
    const last = Math.min(Math.round(to * RATE), this.length)
    if (last <= first) return null
    const out = new Int16Array(last - first)
    for (let i = first; i < last;) {
      const at = i % this.block
      const part = Math.min(this.block - at, last - i)
      out.set(this.#blocks[Math.floor(i / this.block) % this.#count].subarray(at, at + part), i - first)
      i += part
    }
    return out
  }
}

/** Samples from -1 to 1, as the recording has them. */
export const toPcm = (samples) => Int16Array.from(samples, (v) => Math.max(-32768, Math.min(32767, Math.round(v * 32768))))

/**
 * Of two pieces of one recording, {pcm, from}, the later one with what the earlier one has before it; null if some is
 * missing between them. from: when it begins, in seconds.
 */
export function joined(earlier, later) {
  const before = Math.round((later.from - earlier.from) * RATE)
  if (before <= 0) return later
  if (before > earlier.pcm.length) return null
  const pcm = new Int16Array(before + later.pcm.length)
  pcm.set(earlier.pcm.subarray(0, before))
  pcm.set(later.pcm, before)
  return { pcm, from: earlier.from }
}

/** From the rate of the sound card to RATE, where the browser does not do it: a windowed sinc, piece by piece. */
export class Resampler {
  #ratio; #half; #table; #buf; #pos
  static PHASES = 256

  constructor(rate) {
    this.#ratio = rate / RATE
    const cutoff = 0.45 / Math.max(this.#ratio, 1)          // cycles per sample of the input
    this.#half = Math.ceil(16 * Math.max(this.#ratio, 1))
    this.#buf = new Float32Array(this.#half)
    this.#pos = this.#half
    const { PHASES } = Resampler
    const taps = 2 * this.#half
    this.#table = Array.from({ length: PHASES + 1 }, (_, p) => {
      const w = Float32Array.from({ length: taps }, (_, i) => {
        const d = i - this.#half + 1 - p / PHASES
        const sinc = d === 0 ? 2 * cutoff : Math.sin(2 * Math.PI * cutoff * d) / (Math.PI * d)
        const u = d / this.#half
        return Math.abs(u) >= 1 ? 0 : sinc * (0.42 + 0.5 * Math.cos(Math.PI * u) + 0.08 * Math.cos(2 * Math.PI * u))
      })
      const sum = w.reduce((a, b) => a + b, 0)
      return w.map((v) => v / sum)
    })
  }

  push(samples) {
    if (this.#ratio === 1) return samples
    const buf = new Float32Array(this.#buf.length + samples.length)
    buf.set(this.#buf)
    buf.set(samples, this.#buf.length)
    const out = []
    while (Math.floor(this.#pos) + this.#half < buf.length) {
      const at = Math.floor(this.#pos)
      const w = this.#table[Math.round((this.#pos - at) * Resampler.PHASES)]
      const from = at - this.#half + 1
      let sum = 0
      for (let i = 0; i < w.length; i++) sum += buf[from + i] * w[i]
      out.push(sum)
      this.#pos += this.#ratio
    }
    const drop = Math.max(0, Math.min(buf.length, Math.floor(this.#pos) - this.#half + 1))
    this.#buf = buf.slice(drop)
    this.#pos -= drop
    return Float32Array.from(out)
  }
}

/** A WAV file: one channel, 16 bits, RATE. */
export function wav(pcm) {
  const head = new DataView(new ArrayBuffer(44))
  const text = (at, s) => [...s].forEach((c, i) => head.setUint8(at + i, c.charCodeAt(0)))
  text(0, 'RIFF'); head.setUint32(4, 36 + pcm.length * 2, true); text(8, 'WAVEfmt '); head.setUint32(16, 16, true)
  head.setUint16(20, 1, true); head.setUint16(22, 1, true); head.setUint32(24, RATE, true); head.setUint32(28, RATE * 2, true)
  head.setUint16(32, 2, true); head.setUint16(34, 16, true); text(36, 'data'); head.setUint32(40, pcm.length * 2, true)
  return new Blob([head, pcm], { type: 'audio/wav' })
}
