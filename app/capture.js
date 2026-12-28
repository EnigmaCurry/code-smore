// In the audio thread: hands the sound on to the decoder's worker, a tenth of a second at a time.
class Capture extends AudioWorkletProcessor {
  constructor() {
    super()
    this.size = Math.round(sampleRate / 10)
    this.piece = new Float32Array(this.size)
    this.at = 0
    this.port.onmessage = ({ data }) => { this.to = data }
  }

  process([input]) {
    const n = input[0]?.length ?? 0
    for (let i = 0; i < n; i++) {
      let sum = 0
      for (const channel of input) sum += channel[i]
      this.piece[this.at++] = sum / input.length
      if (this.at === this.size) {
        this.to?.postMessage(this.piece, [this.piece.buffer])
        this.piece = new Float32Array(this.size)
        this.at = 0
      }
    }
    return true
  }
}
registerProcessor('capture', Capture)
