// The dits and dahs in a piece of the recording, and which letters they are of: for the player. It has all of the sound at
// once, also that of an old bookmark, and needs no more than the sound and what was copied.
import { HIGH, LOW } from './decoder.js'
import { RATE } from './recording.js'
import { beganAt, codeOf, isCall } from './transcript.js'

const HOP = RATE / 200          // 5 ms
const SHAPE = [1, 2, 3, 2, 1]   // of a window of so many hops
const AROUND = 150              // hops: the loudness is that of the sound this much before and after
const OVER = 6                  // a mark is so many times the noise, if the signal is that strong
const SHORT = 0.015             // seconds: anything shorter is a crackle, or no gap
const WANDER = 30               // Hz that the pitch may be off

/** Of each `hop`, the sound at this pitch. */
function heard(pcm, hz, hop, count = Math.floor(pcm.length / hop)) {
  const turn = 2 * Math.PI * hz / RATE
  const [cos, sin] = [Math.cos(turn), Math.sin(turn)]
  const [re, im] = [new Float32Array(count), new Float32Array(count)]
  for (let k = 0; k < count; k++) {
    let [c, s, x, y] = [Math.cos(turn * k * hop), Math.sin(turn * k * hop), 0, 0]
    for (let i = k * hop; i < (k + 1) * hop; i++) {
      x += pcm[i] * c
      y += pcm[i] * s
      const next = c * cos - s * sin
      s = s * cos + c * sin
      c = next
    }
    re[k] = x / hop
    im[k] = y / hop
  }
  return { re, im }
}

/** The strongest pitch about this one, or of all of them. */
function pitchOf(pcm, hz) {
  const some = pcm.subarray(0, 15 * RATE)
  const [from, to] = hz == null ? [LOW, HIGH] : [hz - WANDER, hz + WANDER]
  let [best, most] = [hz ?? LOW, -1]
  for (let f = from; f <= to; f += 10) {
    const { re, im } = heard(some, f, 5 * HOP)
    const power = re.reduce((sum, x, k) => sum + x * x + im[k] * im[k], 0)
    if (power > most) { most = power; best = f }
  }
  return best
}

/** When the key was down: [{from, to}] in seconds. hz: about the pitch, or null. */
export function marksOf(pcm, hz = null) {
  const { re, im } = heard(pcm, pitchOf(pcm, hz), HOP)
  const all = SHAPE.reduce((a, b) => a + b)
  const loud = Float32Array.from(re, (_, k) => {
    let [x, y] = [0, 0]
    SHAPE.forEach((w, i) => { const at = k + i - 2; x += w * (re[at] ?? 0); y += w * (im[at] ?? 0) })
    return Math.hypot(x, y) / all
  })
  const sorted = loud.slice().sort()
  const part = (p) => sorted[Math.floor((sorted.length - 1) * p)] ?? 0
  const least = Math.max(1, Math.min(part(0.15) * OVER, part(0.95) * 0.4))
  const time = (k) => (k + 0.5) * HOP / RATE
  const marks = []
  let down = null
  for (let k = 0; k < loud.length; k++) {
    let peak = 0
    for (let i = Math.max(0, k - AROUND); i < Math.min(loud.length, k + AROUND); i++) if (loud[i] > peak) peak = loud[i]
    const half = Math.max(peak / 2, least)
    // when it went through that, between the last hop and this one
    const through = () => k ? time(k - 1 + Math.max(0, Math.min(1, (half - loud[k - 1]) / (loud[k] - loud[k - 1])))) : 0
    if (down == null && loud[k] > half * 1.1) down = through()
    else if (down != null && loud[k] < half * 0.9) { marks.push({ from: down, to: through() }); down = null }
  }
  if (down != null) marks.push({ from: down, to: pcm.length / RATE })
  const whole = []
  for (const m of marks) if (whole.length && m.from - whole.at(-1).to < SHORT) whole.at(-1).to = m.to; else whole.push(m)
  return whole.filter((m) => m.to - m.from >= SHORT)
}

/** {dit: about how long one is, long: from how long on it is a dah}, in seconds. */
function speedOf(marks, wpm) {
  const lengths = marks.map((m) => m.to - m.from).sort((a, b) => a - b)
  const usual = 1.2 / (wpm ?? 20)
  if (!lengths.length) return { dit: usual, long: 2 * usual }
  const at = (p) => lengths[Math.floor((lengths.length - 1) * p)]
  let [dit, dah] = [at(0.1), at(0.9)]
  if (dah < 1.8 * dit) return at(0.5) < 2 * usual ? { dit: at(0.5), long: 2 * at(0.5) } : { dit: at(0.5) / 3, long: at(0.5) / 1.5 }
  for (let i = 0; i < 5; i++) {
    const long = Math.sqrt(dit * dah)
    const mean = (some) => some.reduce((a, b) => a + b, 0) / some.length
    dit = mean(lengths.filter((l) => l < long))
    dah = mean(lengths.filter((l) => l >= long))
  }
  return { dit, long: Math.sqrt(dit * dah) }
}

const lettersOf = (words) => words.flatMap((word, i) => [...word.matchAll(/<[^>]*>|R~|./gu)]
  .map(({ 0: text, index }) => ({ text, call: isCall(word), word: i, column: index, code: text === 'R~' ? '.-.' : codeOf(text) ?? '' })))

/**
 * The marks of these words in the sound: {seconds, dit, marks: [{from, to, letter}], letters: [{text, call, word, column, from, to}]}.
 * word: which one it is in; column: where in it.
 * letter: null if it is of none. Those of the words before and after may be there too, and some may have been copied
 * wrong: it is the way with the least that does not fit.
 */
export function keyingOf(pcm, words, { hz = null, wpm = null } = {}) {
  const marks = marksOf(pcm, hz).map((m) => ({ ...m, letter: null }))
  const { dit, long } = speedOf(marks, wpm)
  const wanted = lettersOf(words)
  const [L, M] = [wanted.length, marks.length]
  const result = { seconds: pcm.length / RATE, dit, marks, letters: [] }
  if (!M || L * M > 1e7) return result
  const dahs = marks.map((m) => m.to - m.from >= long)
  // is there room for the end of a letter before this mark?
  const room = Array.from({ length: M + 1 }, (_, j) => !j || j === M || marks[j].from - marks[j - 1].to > 2 * dit)
  const [MARK, LETTER, BOTH] = [1, 2, 3]
  const way = new Uint8Array((L + 1) * (M + 1))
  let before = null
  for (let i = 0; i <= L; i++) {
    const now = new Float32Array(M + 1)
    const { code } = wanted[i - 1] ?? {}
    const unused = i === 0 || i === L ? 0.4 : 1
    for (let j = 0; j <= M; j++) {
      let [least, by] = i || j ? [Infinity, 0] : [0, 0]
      if (j) { least = now[j - 1] + unused; by = MARK }
      if (i) {
        const without = before[j] + code.length + 0.5
        if (without < least) { least = without; by = LETTER }
        const first = j - code.length
        if (code && first >= 0) {
          let off = before[first] + (room[first] ? 0 : 0.6) + (room[j] ? 0 : 0.6)
          for (let k = 0; k < code.length; k++) off += (dahs[first + k] !== (code[k] === '-')) + (k && room[first + k] ? 1 : 0)
          if (off < least) { least = off; by = BOTH }
        }
      }
      now[j] = least
      way[i * (M + 1) + j] = by
    }
    before = now
  }
  for (let i = L, j = M; i || j;) {
    const by = way[i * (M + 1) + j]
    if (by === MARK) { j--; continue }
    i--
    if (by === LETTER) continue
    const { code, ...its } = wanted[i]
    const letter = { ...its, from: marks[j - code.length].from, to: marks[j - 1].to }
    for (let k = 0; k < code.length; k++) marks[--j].letter = letter
    result.letters.unshift(letter)
  }
  return result
}

const PIECE = 25                // words
const USUAL = 600               // Hz, if it is not known

/** The keying of a long sound, worked out only where it is looked at. */
export class Tape {
  #known = new WeakMap()        // by the last word of a piece

  /** read: gives the samples, -1 to 1, from one to another, at RATE. offset: when it begins, in the time of the messages. */
  constructor(read, offset = 0) { this.read = read; this.offset = offset }

  /** Between these seconds of it: [{at, lane, hz, words, keying}], the keying as of keyingOf, its times from `at` on. */
  parts(messages, from, to) {
    const parts = []
    for (const { words, telemetry, pitch, lane } of messages) {
      const { wpm, hz } = telemetry
      const began = (word) => beganAt(word, wpm) - this.offset
      for (let i = 0; i < words.length; i += PIECE) {
        const piece = words.slice(i, i + PIECE)
        const next = words[i + PIECE]
        const last = piece.at(-1)
        const at = Math.max(0, began(piece[0]) - 0.1)
        const end = next ? began(next) - 0.05 : last.to - this.offset + 0.1
        if (end < from || at > to) continue
        let known = this.#known.get(last)
        if (known?.end !== end) {
          const sound = this.read(Math.round(at * RATE), Math.round(end * RATE)).map((v) => v * 32767)
          const keying = keyingOf(sound, piece.map((w) => w.text), { hz: pitch ?? hz, wpm })
          // what is before and after it is of others
          const [first, final] = [keying.letters[0], keying.letters.at(-1)]
          keying.marks = keying.marks.filter((m) => first && m.from >= first.from && m.to <= final.to)
          known = { end, keying }
          this.#known.set(last, known)
        }
        parts.push({ at, lane: lane ?? 0, hz: pitch ?? hz ?? USUAL, words: piece, keying: known.keying })
      }
    }
    return parts
  }
}
