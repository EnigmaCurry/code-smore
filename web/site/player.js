// Plays what was received.
import { RATE } from './recording.js'

export class Player {
  playing = false
  /** Called when it starts and stops. */
  onchange = () => {}
  #context
  #source
  #began = 0
  #seconds = 1

  /** How many seconds of it have been heard: the sound comes out a little after it was handed over. */
  get at() { return this.playing ? Math.min(this.#seconds, Math.max(0, this.#context.currentTime - this.#began - (this.#context.outputLatency || 0))) : 0 }

  static get canChoose() { return 'setSinkId' in (globalThis.AudioContext?.prototype ?? {}) }

  /** sink: the id of an output, or '' for the usual one. */
  async play(pcm, sink) {
    this.stop()
    this.#context ??= new AudioContext()
    const context = this.#context
    if (Player.canChoose && context.sinkId !== sink) await context.setSinkId(sink)
    await context.resume()
    const peak = pcm.reduce((a, s) => Math.max(a, Math.abs(s)), 300)
    const fade = RATE / 200
    const buffer = context.createBuffer(1, pcm.length, RATE)
    buffer.copyToChannel(Float32Array.from(pcm, (s, i) => 0.67 * s / peak * Math.min(1, i / fade, (pcm.length - 1 - i) / fade)), 0)
    this.stop()                         // another one may have begun meanwhile
    const source = new AudioBufferSourceNode(context, { buffer })
    source.connect(context.destination)
    source.onended = () => { if (this.#source === source) this.stop() }
    this.#source = source
    this.#began = context.currentTime
    this.#seconds = buffer.duration
    source.start()
    this.playing = true
    this.onchange()
  }

  stop() {
    const source = this.#source
    this.#source = null
    source?.stop()
    if (!this.playing) return
    this.playing = false
    this.onchange()
  }
}
