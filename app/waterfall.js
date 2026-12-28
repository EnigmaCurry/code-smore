import { COLUMNS, HIGH, LOW } from './decoder.js'

export const HEIGHT = 160           // eight seconds
const STEP = (HIGH - LOW) / (COLUMNS - 1)
const NEAR = 40

export const column = (hz) => Math.max(0, Math.min(COLUMNS - 1, Math.round((hz - LOW) / STEP)))
export const pitch = (column) => LOW + column * STEP

/** Black, blue, cyan, yellow; in the byte order of an ImageData. */
const COLORS = Uint32Array.from({ length: 256 }, (_, i) => {
  const stops = [[0, 0x02030f], [70, 0x0a1e78], [130, 0x1478dc], [180, 0x28e6e6], [220, 0xe6ff32], [256, 0xffffa0]]
  const k = stops.findLastIndex(([at]) => at <= i)
  const [[a, from], [b, to]] = [stops[k], stops[k + 1]]
  const part = (shift) => {
    const p = from >> shift & 255
    const q = to >> shift & 255
    return Math.trunc(p + (q - p) * (i - a) / (b - a))
  }
  return (255 << 24 | part(0) << 16 | part(8) << 8 | part(16)) >>> 0
})

/** The picture: the newest row on top. */
export class Waterfall {
  pixels = new Uint32Array(COLUMNS * HEIGHT).fill(COLORS[0])
  #values = new Uint8Array(COLUMNS * HEIGHT)

  /** Rows from Decoder.waterfall. */
  add(rows) {
    const n = rows.length / COLUMNS
    const fresh = Math.min(n, HEIGHT)
    this.#values.copyWithin(fresh * COLUMNS, 0)
    this.pixels.copyWithin(fresh * COLUMNS, 0)
    for (let y = 0; y < fresh; y++) {
      for (let x = 0; x < COLUMNS; x++) {
        const v = rows[(n - 1 - y) * COLUMNS + x]
        this.#values[y * COLUMNS + x] = v
        this.pixels[y * COLUMNS + x] = COLORS[v]
      }
    }
  }

  /** The strongest signal of the last few seconds close to this pitch. */
  nearest(hz) {
    const c = column(hz)
    const reach = Math.round(NEAR / STEP)
    let best = c
    let most = -1
    for (let x = Math.max(0, c - reach); x <= Math.min(COLUMNS - 1, c + reach); x++) {
      let sum = 0
      for (let y = 0; y < HEIGHT / 2; y++) sum += this.#values[y * COLUMNS + x]
      if (sum > most || sum === most && Math.abs(x - c) < Math.abs(best - c)) { best = x; most = sum }
    }
    return pitch(best)
  }
}
