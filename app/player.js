// Plays what was received, from anywhere in it.

const FADE = 0.005              // seconds: without it there is a click
const LOUD = 0.67               // the loudest of it is played so
const FLOOR = 0.01              // quietest peak to scale up by
const PEAKS = 2048              // peak buckets kept for a sound's waveform
const CHUNK = 65536             // samples read at once, so long files stay light
const envelopes = new WeakMap() // AudioBuffer -> normalized peak envelope

/** What the player plays: samples of any scale, as a sound of this rate. */
export function soundOf(samples, rate, scale = 1) {
  const buffer = new AudioBuffer({ length: Math.max(1, samples.length), numberOfChannels: 1, sampleRate: rate })
  const to = buffer.getChannelData(0)
  let peak = FLOOR
  for (let i = 0; i < samples.length; i++) { to[i] = samples[i] * scale; peak = Math.max(peak, Math.abs(to[i])) }
  return { buffer, gain: LOUD / peak, seconds: buffer.duration }
}

/** A piece of it. Not by getChannelData: Firefox takes that away when the sound is played. */
export function samplesOf({ buffer }, from, to) {
  const piece = new Float32Array(Math.max(0, Math.min(to, buffer.length) - from))
  if (piece.length) buffer.copyFromChannel(piece, 0, from)
  return piece
}

/** Normalized peak amplitude across the whole buffer, read in bounded chunks and kept per buffer. */
function peaksOf(buffer) {
  const total = buffer.length
  if (!(total > 0)) return new Float32Array(0)
  const kept = envelopes.get(buffer)
  if (kept) return kept
  const bins = Math.min(total, PEAKS)
  const out = new Float32Array(bins)
  const scratch = new Float32Array(Math.min(total, CHUNK))
  let peak = FLOOR
  let b = 0
  for (let start = 0; start < total; start += scratch.length) {
    const n = Math.min(scratch.length, total - start)
    const slice = n === scratch.length ? scratch : scratch.subarray(0, n)
    buffer.copyFromChannel(slice, 0, start)
    const end = start + n
    while (b < bins) {
      const binStart = Math.floor(b * total / bins)
      if (binStart >= end) break
      const binEnd = Math.floor((b + 1) * total / bins)
      const from = Math.max(start, binStart) - start
      const to = Math.min(end, binEnd) - start
      let max = out[b]
      for (let i = from; i < to; i++) {
        const v = Math.abs(slice[i])
        if (v > max) max = v
      }
      out[b] = max
      if (max > peak) peak = max
      if (binEnd > end) break
      b++
    }
  }
  for (let i = 0; i < bins; i++) out[i] /= peak
  envelopes.set(buffer, out)
  return out
}

/** Normalized peak amplitude of `sound` (0..1) in `bars` buckets across the whole clip. */
export function waveformOf(sound, bars) {
  const buffer = sound?.buffer
  const count = Number.isFinite(bars) ? Math.floor(bars) : 0
  if (!(buffer?.length > 0) || count < 1) return new Float32Array(0)
  const env = peaksOf(buffer)
  const out = new Float32Array(count)
  for (let i = 0; i < count; i++) {
    const from = Math.floor(i * env.length / count)
    const to = Math.max(from + 1, Math.floor((i + 1) * env.length / count))
    let max = 0
    for (let j = from; j < to; j++) if (env[j] > max) max = env[j]
    out[i] = max
  }
  return out
}

export class Player {
  playing = false
  /** Called when it starts and stops, and when it is moved. */
  onchange = () => {}
  #context
  #source                       // {node, gain}
  #began = 0
  #from = 0
  #to = 0
  #turn = 0

  /** Where it is, in seconds. The sound comes out a little after it was handed over. */
  get at() {
    if (!this.playing) return this.#from
    return Math.min(this.#to, this.#from + Math.max(0, this.#context.currentTime - this.#began - (this.#context.outputLatency || 0)))
  }

  static get canChoose() { return 'setSinkId' in (globalThis.AudioContext?.prototype ?? {}) }

  /** sound: of soundOf; sink: the id of an output, or '' for the usual one. After all of it, it is at its beginning again. */
  async play({ buffer, gain: loud, seconds }, sink, from = 0, to = seconds) {
    this.pause()
    const turn = ++this.#turn
    this.#context ??= new AudioContext()
    const context = this.#context
    if (Player.canChoose && context.sinkId !== sink) await context.setSinkId(sink)
    await context.resume()
    if (turn !== this.#turn) return     // something else was asked for meanwhile
    const node = new AudioBufferSourceNode(context, { buffer })
    const gain = new GainNode(context, { gain: 0 })
    node.connect(gain).connect(context.destination)
    const now = context.currentTime
    const end = now + to - from
    gain.gain.setValueAtTime(0, now)
    gain.gain.linearRampToValueAtTime(loud, now + FADE)
    gain.gain.setValueAtTime(loud, Math.max(now + FADE, end - FADE))
    gain.gain.linearRampToValueAtTime(0, Math.max(now + 2 * FADE, end))
    const source = { node, gain }
    node.onended = () => { if (this.#source === source) this.#halt(to >= seconds ? 0 : to) }
    this.#source = source
    this.#began = now
    this.#from = from
    this.#to = to
    node.start(now, from, to - from)
    this.playing = true
    this.onchange()
  }

  #halt(at) {
    this.#turn++
    const { node, gain } = this.#source ?? {}
    this.#source = null
    if (node) {
      const now = this.#context.currentTime
      gain.gain.cancelScheduledValues(now)
      gain.gain.setTargetAtTime(0, now, FADE / 3)
      node.stop(now + 2 * FADE)
    }
    this.playing = false
    this.#from = at
    this.onchange()
  }

  /** It stays where it is. */
  pause() { this.#halt(this.at) }
  /** To there, without a sound. */
  move(at) { this.#halt(at) }
  stop() { this.#halt(0) }
}
