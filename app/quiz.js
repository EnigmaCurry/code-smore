// Pure-JS Morse synthesis and Fast Enough Character Recognition (FECR) quiz engine.
// Ports src/fecr_quiz.rs and src/morse.rs timing/envelope semantics with zero dependencies.

export const MORSE_MAP = Object.freeze({
  A: '.-',
  B: '-...',
  C: '-.-.',
  D: '-..',
  E: '.',
  F: '..-.',
  G: '--.',
  H: '....',
  I: '..',
  J: '.---',
  K: '-.-',
  L: '.-..',
  M: '--',
  N: '-.',
  O: '---',
  P: '.--.',
  Q: '--.-',
  R: '.-.',
  S: '...',
  T: '-',
  U: '..-',
  V: '...-',
  W: '.--',
  X: '-..-',
  Y: '-.--',
  Z: '--..',
  1: '.----',
  2: '..---',
  3: '...--',
  4: '....-',
  5: '.....',
  6: '-....',
  7: '--...',
  8: '---..',
  9: '----.',
  0: '-----',
  '.': '.-.-.-',
  ',': '--..--',
  '?': '..--..',
  '!': '-.-.--',
  '-': '-....-',
  '/': '-..-.',
  '@': '.--.-.',
  '(': '-.--.',
  ')': '-.--.-',
})

export const PRESETS = Object.freeze({
  alnum: 'ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890',
  letters: 'ABCDEFGHIJKLMNOPQRSTUVWXYZ',
  numbers: '0123456789',
  punct: '.,?!-/@()',
})

export const DEFAULTS = Object.freeze({
  characters: PRESETS.alnum,
  preset: 'alnum',
  wpm: 20,
  toneHz: 600,
  trials: 26,
  randomize: false,
  showText: false,
  baselineMs: 500,
})

export const GRADE_MESSAGES = Object.freeze({
  'A+': 'Phenomenal! You nailed both speed and accuracy.',
  A: 'Excellent work! Hit 100% accuracy within 1 dit for A+.',
  B: 'Great job! Keep honing your skills.',
  C: 'Good effort! Practice to improve both speed and accuracy.',
  D: 'Keep at it! You can do better with more focus.',
  F: "Don't give up! Consistency and practice will help.",
})

const STORAGE_KEY = 'quiz'
const GAP_MS = 500
const DEFAULT_RATE = 44100
const GAIN = 0.67
const STOP_FADE = 0.005

const clampInt = (v, min, max, fallback) => {
  if (v === '' || v == null || typeof v === 'boolean' || (typeof v === 'string' && !v.trim())) return fallback
  const n = Number(v)
  if (!Number.isFinite(n)) return fallback
  return Math.max(min, Math.min(max, Math.round(n)))
}

/** Converts WPM to standard PARIS dot length in milliseconds (matching src/morse.rs integer truncation). */
export function wpmToDotMs(wpm) {
  const n = Number(wpm)
  if (!Number.isFinite(n) || n <= 0) return 60
  return Math.max(1, Math.trunc(1200 / n))
}

/** Uppercases, keeps characters present in MORSE_MAP, and deduplicates in order of appearance. */
export function normalizeCharSet(input) {
  const seen = new Set()
  let out = ''
  for (const raw of String(input ?? '').toUpperCase()) {
    if (Object.prototype.hasOwnProperty.call(MORSE_MAP, raw) && !seen.has(raw)) {
      seen.add(raw)
      out += raw
    }
  }
  return out
}

/** Returns matching preset key for a normalized character set, or 'custom'. */
export function detectPreset(charSet) {
  const norm = normalizeCharSet(charSet)
  for (const [key, chars] of Object.entries(PRESETS)) {
    if (norm === chars) return key
  }
  return 'custom'
}

/**
 * Raised-cosine (Hann) attack/release ramp length in samples, matching src/morse.rs.
 * Uses a 5 ms ramp clamped to [1, floor(totalSamples / 2)] when totalSamples >= 2.
 */
export function rampSamples(totalSamples, sampleRate = DEFAULT_RATE) {
  if (totalSamples < 2) return 0
  const ramp = Math.round(0.005 * sampleRate)
  return Math.max(1, Math.min(Math.floor(totalSamples / 2), ramp))
}

/** Raised-cosine (Hann) key-shaping envelope in [0, 1], matching src/morse.rs. */
export function raisedCosineEnvelope(sampleIndex, totalSamples, ramp) {
  if (ramp === 0 || totalSamples === 0) return 1
  if (sampleIndex < ramp) {
    const t = sampleIndex / ramp
    return 0.5 * (1 - Math.cos(Math.PI * t))
  }
  if (sampleIndex >= totalSamples - ramp) {
    const r = totalSamples - 1 - sampleIndex
    const t = r / ramp
    return 0.5 * (1 - Math.cos(Math.PI * t))
  }
  return 1
}

/** Synthesizes a single sine tone with a 5 ms raised-cosine attack/release envelope. */
export function synthesizeTonePcm(durationMs, toneHz, sampleRate = DEFAULT_RATE) {
  const totalSamples = Math.max(0, Math.floor((sampleRate * durationMs) / 1000))
  const out = new Float32Array(totalSamples)
  if (totalSamples === 0 || !(toneHz > 0)) return out
  const ramp = rampSamples(totalSamples, sampleRate)
  const omega = (2 * Math.PI * toneHz) / sampleRate
  for (let i = 0; i < totalSamples; i++) {
    out[i] = Math.sin(omega * i) * raisedCosineEnvelope(i, totalSamples, ramp) + 0
  }
  return out
}

/**
 * Synthesizes Morse PCM for text with standard 1:3:1:3:7 timing and 5 ms Hann ramps.
 * Unknown characters are skipped.
 */
export function synthesizeMorsePcm(text, { dotMs, toneHz, sampleRate = DEFAULT_RATE }) {
  const dot = Math.max(1, dotMs)
  const dash = dot * 3
  const intraGap = dot
  const charGap = dot * 3
  const wordGap = dot * 7

  const segments = []
  const rawWords = String(text ?? '').trim().split(/\s+/).filter(Boolean)
  let emittedWord = false

  for (const word of rawWords) {
    const codes = []
    for (const ch of word.toUpperCase()) {
      if (Object.prototype.hasOwnProperty.call(MORSE_MAP, ch)) {
        codes.push(MORSE_MAP[ch])
      }
    }
    if (!codes.length) continue
    if (emittedWord) segments.push([0, wordGap])
    emittedWord = true
    for (let ci = 0; ci < codes.length; ci++) {
      if (ci > 0) segments.push([0, charGap])
      const code = codes[ci]
      for (let ei = 0; ei < code.length; ei++) {
        if (ei > 0) segments.push([0, intraGap])
        segments.push([toneHz, code[ei] === '-' ? dash : dot])
      }
    }
  }

  let totalSamples = 0
  const lengths = segments.map(([, dur]) => {
    const n = Math.max(0, Math.floor((sampleRate * dur) / 1000))
    totalSamples += n
    return n
  })
  const out = new Float32Array(totalSamples)
  let offset = 0
  for (let i = 0; i < segments.length; i++) {
    const [freq, dur] = segments[i]
    const n = lengths[i]
    if (freq > 0 && n > 0) {
      out.set(synthesizeTonePcm(dur, freq, sampleRate), offset)
    }
    offset += n
  }
  return out
}

function shuffleInPlace(arr, rng) {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1))
    ;[arr[i], arr[j]] = [arr[j], arr[i]]
  }
  return arr
}

/**
 * Generates the trial prompt sequence.
 * - randomize === false: shuffles unique characters, repeats cyclically to `trials`, then shuffles.
 * - randomize === true: samples `trials` independently with replacement.
 */
export function buildPrompts(charSet, trials, randomize = false, rng = Math.random) {
  const letters = [...normalizeCharSet(charSet)]
  const count = Math.max(0, Math.floor(Number(trials) || 0))
  if (!letters.length || count === 0) return []
  const prompts = []
  if (randomize) {
    for (let i = 0; i < count; i++) {
      prompts.push(letters[Math.floor(rng() * letters.length)])
    }
    return prompts
  }
  const deck = shuffleInPlace([...letters], rng)
  for (let i = 0; i < count; i++) {
    prompts.push(deck[i % deck.length])
  }
  return shuffleInPlace(prompts, rng)
}

/** Summarizes trial outcomes, per-character timing, speed rating, and grade. */
export function summarizeResults({ prompts, responses, reactionMs, dotMs, toneHz = DEFAULTS.toneHz, calibration = false, baselineMs = 0 }) {
  const total = Math.min(prompts.length, responses.length, reactionMs.length)
  let correct = 0
  let totalMs = 0
  let correctSum = 0
  let incorrectSum = 0
  const rts = []
  const correctRts = []
  const stats = new Map()

  for (let i = 0; i < total; i++) {
    const ch = prompts[i]
    const ok = Boolean(responses[i])
    const rt = Math.max(0, Number(reactionMs[i]) || 0)
    totalMs += rt
    rts.push(rt)
    let entry = stats.get(ch)
    if (!entry) {
      entry = { character: ch, count: 0, timesCorrect: 0, timesIncorrect: 0, correctSum: 0, incorrectSum: 0 }
      stats.set(ch, entry)
    }
    entry.count += 1
    if (ok) {
      correct += 1
      correctSum += rt
      correctRts.push(rt)
      entry.timesCorrect += 1
      entry.correctSum += rt
    } else {
      incorrectSum += rt
      entry.timesIncorrect += 1
      entry.incorrectSum += rt
    }
  }

  const incorrect = total - correct
  const percentageCorrect = total > 0 ? (correct / total) * 100 : 0
  const avgMs = total > 0 ? totalMs / total : 0
  const avgCorrectMs = correct > 0 ? correctSum / correct : 0
  const avgIncorrectMs = incorrect > 0 ? incorrectSum / incorrect : 0

  let stdDevMs = 0
  if (total > 1) {
    let sqSum = 0
    for (const rt of rts) sqSum += (rt - avgMs) ** 2
    stdDevMs = Math.sqrt(sqSum / total)
  }

  let correctStdDevMs = null
  if (correct === 1) {
    correctStdDevMs = 0
  } else if (correct > 1) {
    let sqSum = 0
    for (const rt of correctRts) sqSum += (rt - avgCorrectMs) ** 2
    correctStdDevMs = Math.sqrt(sqSum / correct)
  }

  const rows = [...stats.values()].map((e) => ({
    character: e.character,
    morse: MORSE_MAP[e.character] ?? '',
    count: e.count,
    timesCorrect: e.timesCorrect,
    timesIncorrect: e.timesIncorrect,
    avgCorrectMs: e.timesCorrect > 0 ? e.correctSum / e.timesCorrect : null,
    avgIncorrectMs: e.timesIncorrect > 0 ? e.incorrectSum / e.timesIncorrect : null,
  }))

  rows.sort((a, b) =>
    (a.timesIncorrect - b.timesIncorrect)
    || ((a.avgCorrectMs ?? Infinity) - (b.avgCorrectMs ?? Infinity))
    || a.character.localeCompare(b.character)
  )

  const speedScore = correct > 0 && avgCorrectMs <= dotMs
    ? 'Excellent'
    : correct > 0 && avgCorrectMs <= dotMs * 2
      ? 'Good'
      : 'Needs Improvement'

  const grade = total > 0 && correct === total && speedScore === 'Excellent'
    ? 'A+'
    : percentageCorrect >= 90
      ? 'A'
      : percentageCorrect >= 80
        ? 'B'
        : percentageCorrect >= 70
          ? 'C'
          : percentageCorrect >= 60
            ? 'D'
            : 'F'

  let message = GRADE_MESSAGES[grade]
  if (grade === 'A') {
    if (total > 0 && correct === total) {
      message = 'Excellent work — 100% accuracy! Bring average correct reaction within 1 dit for A+.'
    } else if (speedScore === 'Excellent') {
      message = 'Excellent work and sub-dit speed! Hit 100% accuracy for A+.'
    } else {
      message = 'Excellent work! Hit 100% accuracy within 1 dit for A+.'
    }
  }

  const missedCharacters = rows.filter((r) => r.timesIncorrect > 0).map((r) => r.character)

  return {
    total,
    correct,
    incorrect,
    percentageCorrect,
    totalMs,
    avgMs,
    stdDevMs,
    avgCorrectMs,
    correctStdDevMs,
    avgIncorrectMs,
    dotMs,
    toneHz,
    baselineMs: calibration ? 0 : baselineMs,
    calibration: Boolean(calibration),
    calibratedBaselineMs: calibration ? Math.round(avgMs) : null,
    speedScore,
    grade,
    message,
    rows,
    missedCharacters,
  }
}

/** Lightweight WebAudio player for synthesized quiz tones with sink routing and clickless cutoff. */
class ToneAudio {
  #context = null
  #current = null
  #rate = DEFAULT_RATE

  async prepare(sink = '') {
    if (typeof AudioContext === 'undefined') return
    this.#context ??= new AudioContext({ latencyHint: 'interactive' })
    const context = this.#context
    this.#rate = context.sampleRate || DEFAULT_RATE
    if (typeof context.setSinkId === 'function' && (context.sinkId ?? '') !== sink) {
      await context.setSinkId(sink)
    }
    if (context.state === 'suspended') {
      await context.resume()
    }
  }

  get sampleRate() {
    return this.#rate
  }

  play(pcm) {
    this.stop()
    const context = this.#context
    if (!context || !pcm?.length) return Promise.resolve(true)
    const buffer = context.createBuffer(1, pcm.length, this.#rate)
    buffer.getChannelData(0).set(pcm)
    const node = context.createBufferSource()
    node.buffer = buffer
    const gain = context.createGain()
    const now = context.currentTime
    gain.gain.setValueAtTime(GAIN, now)
    node.connect(gain).connect(context.destination)
    return new Promise((resolve) => {
      const active = { node, gain, resolve, done: false }
      this.#current = active
      node.onended = () => {
        if (this.#current === active) this.#current = null
        if (!active.done) {
          active.done = true
          resolve(true)
        }
      }
      node.start(now)
    })
  }

  stop() {
    const active = this.#current
    this.#current = null
    if (!active) return
    if (!active.done) {
      active.done = true
      active.resolve(false)
    }
    const context = this.#context
    if (!context) return
    try {
      const now = context.currentTime
      active.gain.gain.cancelScheduledValues(now)
      active.gain.gain.setValueAtTime(active.gain.gain.value, now)
      active.gain.gain.linearRampToValueAtTime(0, now + STOP_FADE)
      active.node.stop(now + STOP_FADE + 0.005)
    } catch { /* already stopped */ }
  }
}

export class FecrQuiz {
  onchange = () => {}
  settings = { ...DEFAULTS }
  phase = 'idle'
  calibration = false
  charSet = DEFAULTS.characters
  dotMs = wpmToDotMs(DEFAULTS.wpm)
  toneHz = DEFAULTS.toneHz
  prompts = []
  responses = []
  typed = []
  reactionMs = []
  trialIndex = 0
  currentPrompt = null
  hintVisible = false
  playingChar = null
  lastFeedback = null
  results = null
  error = null

  #prepareOutput
  #onAudioActive
  #audio
  #audioActive = false
  #now
  #setTimer
  #clearTimer
  #rng
  #storage
  #gapMs
  #run = 0
  #timer = null
  #hintTimer = null
  #audioEndTime = null
  #trialStartTime = null

  constructor({
    prepareOutput = async () => ({ sink: '' }),
    onAudioActive = () => {},
    audio = null,
    now = () => (globalThis.performance?.now?.() ?? Date.now()),
    setTimer = (fn, ms) => setTimeout(fn, ms),
    clearTimer = (id) => clearTimeout(id),
    rng = Math.random,
    storage = null,
    gapMs = GAP_MS,
  } = {}) {
    this.#prepareOutput = prepareOutput
    this.#onAudioActive = onAudioActive
    this.#audio = audio ?? new ToneAudio()
    this.#now = now
    this.#setTimer = setTimer
    this.#clearTimer = clearTimer
    this.#rng = rng
    this.#storage = storage
    this.#gapMs = gapMs
    this.#loadSettings()
  }

  get active() {
    return this.phase === 'warmup' || this.phase === 'gap' || this.phase === 'playing' || this.phase === 'awaiting'
  }

  get hintDelayMs() {
    return this.settings.baselineMs + 2 * this.dotMs
  }

  #getStorage() {
    if (this.#storage) return this.#storage
    try { return globalThis.localStorage ?? null } catch { return null }
  }

  #loadSettings() {
    try {
      const store = this.#getStorage()
      const raw = store?.getItem(STORAGE_KEY)
      if (!raw) return
      const parsed = JSON.parse(raw)
      if (!parsed || typeof parsed !== 'object') return
      const chars = normalizeCharSet(parsed.characters)
      this.settings.characters = chars || DEFAULTS.characters
      this.settings.preset = Object.prototype.hasOwnProperty.call(PRESETS, parsed.preset) && PRESETS[parsed.preset] === this.settings.characters
        ? parsed.preset
        : detectPreset(this.settings.characters)
      this.settings.wpm = clampInt(parsed.wpm, 5, 60, DEFAULTS.wpm)
      this.settings.toneHz = clampInt(parsed.toneHz, 300, 1200, DEFAULTS.toneHz)
      this.settings.trials = clampInt(parsed.trials, 1, 200, DEFAULTS.trials)
      this.settings.randomize = Boolean(parsed.randomize)
      this.settings.showText = Boolean(parsed.showText)
      this.settings.baselineMs = clampInt(parsed.baselineMs, 0, 2000, DEFAULTS.baselineMs)
      this.charSet = this.settings.characters
      this.dotMs = wpmToDotMs(this.settings.wpm)
      this.toneHz = this.settings.toneHz
    } catch { /* use defaults */ }
  }

  #saveSettings() {
    try {
      this.#getStorage()?.setItem(STORAGE_KEY, JSON.stringify(this.settings))
    } catch { /* session only */ }
  }

  set(name, value) {
    if (name === 'characters') {
      const norm = normalizeCharSet(value)
      this.settings.characters = norm
      this.settings.preset = detectPreset(norm)
      this.charSet = norm
    } else if (name === 'preset') {
      if (Object.prototype.hasOwnProperty.call(PRESETS, value)) {
        this.settings.preset = value
        this.settings.characters = PRESETS[value]
        this.charSet = PRESETS[value]
      }
    } else if (name === 'wpm') {
      this.settings.wpm = clampInt(value, 5, 60, this.settings.wpm)
      this.dotMs = wpmToDotMs(this.settings.wpm)
    } else if (name === 'toneHz') {
      this.settings.toneHz = clampInt(value, 300, 1200, this.settings.toneHz)
      this.toneHz = this.settings.toneHz
    } else if (name === 'trials') {
      this.settings.trials = clampInt(value, 1, 200, this.settings.trials)
    } else if (name === 'baselineMs') {
      this.settings.baselineMs = clampInt(value, 0, 2000, this.settings.baselineMs)
    } else if (name === 'randomize' || name === 'showText') {
      this.settings[name] = Boolean(value)
    } else {
      return
    }
    this.error = null
    this.#saveSettings()
    this.onchange()
  }

  setPreset(preset) {
    this.set('preset', preset)
  }

  #setAudioActive(on) {
    const next = Boolean(on)
    if (this.#audioActive === next) return
    this.#audioActive = next
    this.#onAudioActive(next)
  }

  #clearPendingTimer() {
    if (this.#timer != null) {
      this.#clearTimer(this.#timer)
      this.#timer = null
    }
    if (this.#hintTimer != null) {
      this.#clearTimer(this.#hintTimer)
      this.#hintTimer = null
    }
  }

  async start({ calibration = false, characters = null } = {}) {
    const charSet = normalizeCharSet(characters ?? this.settings.characters)
    if (!charSet.length) {
      this.error = 'Choose at least one valid Morse character (A–Z, 0–9, or .,?!-/@()).'
      this.onchange()
      return false
    }
    if (characters != null) {
      this.settings.characters = charSet
      this.settings.preset = detectPreset(charSet)
      this.#saveSettings()
    }
    if (this.active) this.stop({ showResults: false })
    else if (this.playingChar != null) this.stopPreview()

    const run = ++this.#run
    this.error = null
    const out = await this.#prepareOutput(() => this.start({ calibration, characters }))
    if (!out || run !== this.#run) return false

    try {
      await this.#audio.prepare(out.sink ?? '')
    } catch (e) {
      if (run !== this.#run) return false
      this.error = `Could not start quiz audio: ${e?.message ?? e}`
      this.onchange()
      return false
    }
    if (run !== this.#run) return false

    this.calibration = Boolean(calibration)
    this.charSet = charSet
    this.dotMs = wpmToDotMs(this.settings.wpm)
    this.toneHz = this.settings.toneHz
    this.prompts = buildPrompts(charSet, this.settings.trials, this.settings.randomize, this.#rng)
    this.responses = []
    this.typed = []
    this.reactionMs = []
    this.trialIndex = 0
    this.currentPrompt = null
    this.hintVisible = false
    this.lastFeedback = null
    this.results = null
    this.#audioEndTime = null
    this.#trialStartTime = null
    this.#setAudioActive(true)

    if (!this.calibration) {
      this.phase = 'warmup'
      this.onchange()
      const warmupPcm = synthesizeMorsePcm('VVV', {
        dotMs: this.dotMs,
        toneHz: this.settings.toneHz,
        sampleRate: this.#audio.sampleRate,
      })
      let completed = false
      try {
        completed = await this.#audio.play(warmupPcm)
      } catch (e) {
        this.#failPlayback(run, e)
        return false
      }
      if (run !== this.#run || !completed) return false
    }

    this.#beginTrial(run)
    return true
  }

  #failPlayback(run, err) {
    if (run !== this.#run) return
    this.stop({ showResults: false })
    this.error = `Quiz audio playback failed: ${err?.message ?? err}`
    this.onchange()
  }

  #beginTrial(run) {
    if (run !== this.#run) return
    if (this.trialIndex >= this.prompts.length) {
      this.#finish(run)
      return
    }
    this.phase = 'gap'
    this.currentPrompt = null
    this.hintVisible = false
    this.#audioEndTime = null
    this.#trialStartTime = null
    this.onchange()
    this.#clearPendingTimer()
    this.#timer = this.#setTimer(() => this.#runTrial(run), this.#gapMs)
  }

  async #runTrial(run) {
    if (run !== this.#run) return
    this.#timer = null
    const idx = this.trialIndex
    const target = this.prompts[idx]
    if (!target) {
      this.#finish(run)
      return
    }
    this.currentPrompt = target

    if (this.calibration) {
      const cuePcm = synthesizeTonePcm(this.dotMs, this.settings.toneHz, this.#audio.sampleRate)
      // Non-blocking cue tone at the exact instant the character is shown.
      try {
        const cue = this.#audio.play(cuePcm)
        cue?.catch?.((e) => this.#failPlayback(run, e))
      } catch (e) {
        this.#failPlayback(run, e)
        return
      }
      this.#trialStartTime = this.#now()
      this.hintVisible = true
      this.phase = 'awaiting'
      this.onchange()
      return
    }

    this.hintVisible = false
    this.phase = 'playing'
    this.#audioEndTime = null
    this.onchange()
    const pcm = synthesizeMorsePcm(target, {
      dotMs: this.dotMs,
      toneHz: this.settings.toneHz,
      sampleRate: this.#audio.sampleRate,
    })
    let completed = false
    try {
      completed = await this.#audio.play(pcm)
    } catch (e) {
      this.#failPlayback(run, e)
      return
    }
    if (run !== this.#run || !completed || this.trialIndex !== idx || this.phase !== 'playing') return
    this.#audioEndTime = this.#now()
    this.hintVisible = false
    this.phase = 'awaiting'
    this.#clearPendingTimer()
    this.#hintTimer = this.#setTimer(() => {
      this.#hintTimer = null
      if (run !== this.#run || this.trialIndex !== idx || this.phase !== 'awaiting') return
      this.hintVisible = true
      if (this.settings.showText) this.onchange()
    }, this.hintDelayMs)
    this.onchange()
  }

  submitAnswer(inputChar) {
    if (this.phase !== 'playing' && this.phase !== 'awaiting') return null
    const raw = String(inputChar ?? '')
    if (raw.length !== 1) return null
    const ch = raw.toUpperCase()
    if (!Object.prototype.hasOwnProperty.call(MORSE_MAP, ch)) return null

    const expected = this.currentPrompt
    const correct = ch === expected
    let rt = 0
    if (this.calibration) {
      const elapsed = this.#now() - (this.#trialStartTime ?? this.#now())
      rt = Math.max(0, Math.round(elapsed))
      this.#audio.stop()
    } else if (this.phase === 'playing') {
      // Early recognition before character audio finishes: accept immediately, cut off tone cleanly, record 0 ms.
      this.#audio.stop()
      rt = 0
    } else {
      const elapsed = this.#now() - (this.#audioEndTime ?? this.#now())
      rt = Math.max(0, Math.round(elapsed - this.settings.baselineMs))
    }

    this.#clearPendingTimer()
    this.hintVisible = false
    this.responses.push(correct)
    this.typed.push(ch)
    this.reactionMs.push(rt)
    this.lastFeedback = { expected, actual: ch, correct, reactionMs: rt }
    this.trialIndex += 1

    if (this.trialIndex >= this.prompts.length) {
      this.#finish(this.#run)
    } else {
      this.#beginTrial(this.#run)
    }
    return this.lastFeedback
  }

  stopPreview() {
    if (this.active) return false
    const hadPreview = this.playingChar != null
    this.#run++
    this.#audio.stop()
    this.#setAudioActive(false)
    this.playingChar = null
    if (hadPreview) this.onchange()
    return hadPreview
  }

  async playCharacter(inputChar) {
    if (this.active) return false
    const ch = String(inputChar ?? '').toUpperCase()
    if (ch.length !== 1 || !Object.prototype.hasOwnProperty.call(MORSE_MAP, ch)) return false
    if (this.playingChar === ch) {
      this.stopPreview()
      return false
    }

    const run = ++this.#run
    const hadPreview = this.playingChar != null
    this.#audio.stop()
    this.#setAudioActive(false)
    this.playingChar = null
    this.error = null
    if (hadPreview) this.onchange()

    const out = await this.#prepareOutput(() => this.playCharacter(ch))
    if (!out || run !== this.#run || this.active) return false

    try {
      await this.#audio.prepare(out.sink ?? '')
    } catch (e) {
      if (run !== this.#run) return false
      this.error = `Could not play character audio: ${e?.message ?? e}`
      this.onchange()
      return false
    }
    if (run !== this.#run || this.active) return false

    this.playingChar = ch
    this.#setAudioActive(true)
    this.onchange()

    const pcm = synthesizeMorsePcm(ch, {
      dotMs: this.results?.dotMs ?? this.dotMs,
      toneHz: this.results?.toneHz ?? this.settings.toneHz,
      sampleRate: this.#audio.sampleRate,
    })
    try {
      await this.#audio.play(pcm)
    } catch (e) {
      if (run !== this.#run) return false
      this.playingChar = null
      this.#setAudioActive(false)
      this.error = `Character audio playback failed: ${e?.message ?? e}`
      this.onchange()
      return false
    }
    if (run !== this.#run) return false
    this.playingChar = null
    this.#setAudioActive(false)
    this.onchange()
    return true
  }

  #finish(run) {
    if (run !== this.#run) return
    this.#clearPendingTimer()
    this.#audio.stop()
    this.#setAudioActive(false)
    this.currentPrompt = null
    this.hintVisible = false
    this.playingChar = null
    this.prompts = this.prompts.slice(0, this.responses.length)
    this.results = summarizeResults({
      prompts: this.prompts,
      responses: this.responses,
      reactionMs: this.reactionMs,
      dotMs: this.dotMs,
      toneHz: this.toneHz,
      calibration: this.calibration,
      baselineMs: this.settings.baselineMs,
    })
    this.phase = 'results'
    this.onchange()
  }

  stop({ showResults = true } = {}) {
    const hadPreview = this.playingChar != null
    this.#run++
    this.#clearPendingTimer()
    this.#audio.stop()
    this.#setAudioActive(false)
    this.currentPrompt = null
    this.hintVisible = false
    this.playingChar = null
    if (!this.active) {
      if (hadPreview) this.onchange()
      return
    }
    if (showResults && this.responses.length > 0) {
      this.prompts = this.prompts.slice(0, this.responses.length)
      this.results = summarizeResults({
        prompts: this.prompts,
        responses: this.responses,
        reactionMs: this.reactionMs,
        dotMs: this.dotMs,
        toneHz: this.toneHz,
        calibration: this.calibration,
        baselineMs: this.settings.baselineMs,
      })
      this.phase = 'results'
    } else {
      this.phase = 'idle'
    }
    this.onchange()
  }

  reset() {
    this.stop({ showResults: false })
    this.hintVisible = false
    this.results = null
    this.lastFeedback = null
    this.error = null
    this.phase = 'idle'
    this.onchange()
  }
}

export const Quiz = FecrQuiz
