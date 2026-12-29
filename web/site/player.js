// Plays what was received, from anywhere in it.

const FADE = 0.005              // seconds: without it there is a click
const LOUD = 0.67               // the loudest of it is played so

/** What the player plays: samples of any scale, as a sound of this rate. */
export function soundOf(samples, rate, scale = 1) {
  const buffer = new AudioBuffer({ length: Math.max(1, samples.length), numberOfChannels: 1, sampleRate: rate })
  const to = buffer.getChannelData(0)
  let peak = 0.01
  for (let i = 0; i < samples.length; i++) { to[i] = samples[i] * scale; peak = Math.max(peak, Math.abs(to[i])) }
  return { buffer, gain: LOUD / peak, seconds: buffer.duration }
}

/** A piece of it. Not by getChannelData: Firefox takes that away when the sound is played. */
export function samplesOf({ buffer }, from, to) {
  const piece = new Float32Array(Math.max(0, Math.min(to, buffer.length) - from))
  if (piece.length) buffer.copyFromChannel(piece, 0, from)
  return piece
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
