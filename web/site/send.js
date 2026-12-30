// Pure-JS Morse (CW) encoder, decoder, synthesizer, WAV exporter, and live keyer.
// Ports src/main.rs (`send`) and src/morse.rs timing/envelope semantics with zero dependencies.
import { MORSE_MAP, synthesizeTonePcm, wpmToDotMs } from './quiz.js'
import { RATE, toPcm, wav } from './recording.js'

export const PROSIGN_MAP = Object.freeze({
  '<BT>': '-...-',
  '<AR>': '.-.-.',
  '<BK>': '-...-.-',
  '<KN>': '-.--.',
  '<SK>': '...-.-',
  '<AS>': '.-...',
  '<SOS>': '...---...',
})

export const SEND_MORSE_MAP = Object.freeze({
  ...MORSE_MAP,
  '=': '-...-',
  '+': '.-.-.',
  ...PROSIGN_MAP,
})

const REVERSE_MORSE_MAP = Object.freeze((() => {
  const rev = Object.create(null)
  for (const [ch, code] of Object.entries(MORSE_MAP)) rev[code] = ch
  rev['-...-'] = '='
  rev['.-.-.'] = '+'
  rev['-...-.-'] = '<BK>'
  rev['...-.-'] = '<SK>'
  rev['.-...'] = '<AS>'
  rev['...---...'] = '<SOS>'
  return rev
})())

const PROSIGN_KEYS = Object.keys(PROSIGN_MAP)
const PROSIGN_RE = /^<(?:BT|AR|BK|KN|SK|AS|SOS)>/i

export const SEND_DEFAULTS = Object.freeze({
  text: '',
  wpm: 20,
  farnsworthWpm: 20,
  toneHz: 600,
  morseInput: false,
  showText: false,
  liveKeyer: false,
})

const STORAGE_KEY = 'send'
const DEFAULT_RATE = 44100
const GAIN = 0.67
const STOP_FADE = 0.005
const RESUME_FADE = 0.005
const TICK_MS = 35

const clampInt = (v, min, max, fallback) => {
  if (v === '' || v == null || typeof v === 'boolean' || (typeof v === 'string' && !v.trim())) return fallback
  const n = Number(v)
  if (!Number.isFinite(n)) return fallback
  return Math.max(min, Math.min(max, Math.round(n)))
}

/**
 * Computes Morse element and gap durations in milliseconds using standard 1:3:1:3:7
 * timing or the ARRL/PARIS Farnsworth formula when `farnsworthWpm < wpm`.
 */
export function farnsworthGapsMs(wpm, farnsworthWpm = wpm) {
  const speed = clampInt(wpm, 5, 60, SEND_DEFAULTS.wpm)
  const dotMs = wpmToDotMs(speed)
  const dashMs = 3 * dotMs
  const intraGapMs = dotMs
  const eff = Number(farnsworthWpm)
  if (!Number.isFinite(eff) || eff <= 0 || eff >= speed) {
    return { dotMs, dashMs, intraGapMs, charGapMs: 3 * dotMs, wordGapMs: 7 * dotMs }
  }
  const tDelay = Math.max(19 * dotMs, (60000 / eff) - 31 * dotMs)
  const unit = tDelay / 19
  return {
    dotMs,
    dashMs,
    intraGapMs,
    charGapMs: Math.round(3 * unit),
    wordGapMs: Math.round(7 * unit),
  }
}

/**
 * Scans plain text into Morse tokens, recognizing case-insensitive `<PROSIGN>` tags
 * and skipping unsupported characters.
 */
function tokenizeText(input, { holdIncompleteProsign = false, baseOffset = 0, hadToken = false, pendingWordBreak = false } = {}) {
  const text = String(input ?? '')
  const tokens = []
  let emitted = Boolean(hadToken)
  let sawSpace = Boolean(pendingWordBreak)
  let i = 0

  while (i < text.length) {
    const ch = text[i]
    if (/\s/.test(ch)) {
      if (emitted) sawSpace = true
      i++
      continue
    }
    if (ch === '<') {
      const rest = text.slice(i)
      const match = PROSIGN_RE.exec(rest)
      if (match) {
        const tag = match[0].toUpperCase()
        tokens.push({
          display: tag,
          morse: PROSIGN_MAP[tag],
          inputStart: baseOffset + i,
          inputEnd: baseOffset + i + match[0].length,
          wordBreakBefore: emitted && sawSpace,
        })
        emitted = true
        sawSpace = false
        i += match[0].length
        continue
      }
      if (holdIncompleteProsign) {
        const upperRest = rest.toUpperCase()
        if (PROSIGN_KEYS.some((k) => k.startsWith(upperRest))) {
          break
        }
      }
      i++
      continue
    }
    const upper = ch.toUpperCase()
    if (Object.prototype.hasOwnProperty.call(SEND_MORSE_MAP, upper)) {
      tokens.push({
        display: upper,
        morse: SEND_MORSE_MAP[upper],
        inputStart: baseOffset + i,
        inputEnd: baseOffset + i + 1,
        wordBreakBefore: emitted && sawSpace,
      })
      emitted = true
      sawSpace = false
    }
    i++
  }

  return { tokens, consumed: i, hadToken: emitted, trailingWordBreak: emitted && sawSpace }
}

/**
 * Scans raw Morse input (`.-` with 1-2 spaces between characters and `/` or `3+` spaces
 * between words, matching `src/morse.rs`).
 */
function tokenizeMorse(input, {
  holdTrailingToken = false,
  baseOffset = 0,
  hadToken = false,
  pendingWordBreak = false,
  leadingSpaces = 0,
} = {}) {
  const text = String(input ?? '')
  const tokens = []
  let emitted = Boolean(hadToken)
  let sawWordBreak = Boolean(pendingWordBreak)
  let trailingSpaces = Number(leadingSpaces) || 0
  let i = 0

  while (i < text.length) {
    const ch = text[i]
    if (ch === '/') {
      if (emitted) sawWordBreak = true
      trailingSpaces = 0
      i++
      continue
    }
    if (ch === ' ') {
      trailingSpaces++
      if (emitted && trailingSpaces >= 3) sawWordBreak = true
      i++
      continue
    }
    if (/[\t\r\n\f\v]/.test(ch)) {
      trailingSpaces = 0
      i++
      continue
    }
    const tokMatch = /^[^\s/]+/.exec(text.slice(i))
    if (!tokMatch) {
      i++
      continue
    }
    const rawTok = tokMatch[0]
    const end = i + rawTok.length
    if (holdTrailingToken && end === text.length) {
      break
    }
    const morse = rawTok.replace(/[^.-]/g, '')
    if (morse.length > 0) {
      tokens.push({
        display: REVERSE_MORSE_MAP[morse] ?? '?',
        morse,
        inputStart: baseOffset + i,
        inputEnd: baseOffset + end,
        wordBreakBefore: emitted && sawWordBreak,
      })
      emitted = true
      sawWordBreak = false
      trailingSpaces = 0
    } else {
      trailingSpaces = 0
    }
    i = end
  }

  return { tokens, consumed: i, hadToken: emitted, trailingWordBreak: emitted && sawWordBreak, trailingSpaces }
}

/** Converts plain text (including `<PROSIGN>` tags) to canonical Morse (`' '` chars, `' / '` words). */
export function textToMorse(text) {
  const { tokens } = tokenizeText(text)
  const words = []
  let cur = []
  for (const tok of tokens) {
    if (tok.wordBreakBefore && cur.length) {
      words.push(cur.join(' '))
      cur = []
    }
    cur.push(tok.morse)
  }
  if (cur.length) words.push(cur.join(' '))
  return words.join(' / ')
}

/**
 * Decodes Morse code (`.-` with 1-2 spaces between characters and `/` or `3+` spaces
 * between words) into plain text / prosign tags. Unknown `.-` sequences render as `?`.
 */
export function morseToText(morseCode) {
  const { tokens } = tokenizeMorse(morseCode)
  const words = []
  let cur = []
  for (const tok of tokens) {
    if (tok.wordBreakBefore && cur.length) {
      words.push(cur.join(''))
      cur = []
    }
    cur.push(tok.display)
  }
  if (cur.length) words.push(cur.join(''))
  return words.join(' ')
}

/**
 * Builds a complete timed CW transmission plan (tokens, audio segments, total duration,
 * canonical Morse text, and decoded text) for plain text or raw Morse input.
 */
export function planCw(input, {
  morseInput = false,
  wpm = SEND_DEFAULTS.wpm,
  farnsworthWpm = wpm,
  toneHz = SEND_DEFAULTS.toneHz,
} = {}) {
  const speed = clampInt(wpm, 5, 60, SEND_DEFAULTS.wpm)
  const spacing = clampInt(farnsworthWpm, 5, speed, speed)
  const hz = clampInt(toneHz, 300, 1200, SEND_DEFAULTS.toneHz)
  const timing = farnsworthGapsMs(speed, spacing)
  const { tokens: rawTokens } = morseInput ? tokenizeMorse(input) : tokenizeText(input)

  const tokens = []
  const segments = []
  const morseWords = []
  const textWords = []
  let curMorse = []
  let curText = []
  let cursorMs = 0

  for (let i = 0; i < rawTokens.length; i++) {
    const tok = rawTokens[i]
    if (i > 0) {
      if (tok.wordBreakBefore) {
        segments.push([0, timing.wordGapMs])
        cursorMs += timing.wordGapMs
        if (curMorse.length) {
          morseWords.push(curMorse.join(' '))
          textWords.push(curText.join(''))
          curMorse = []
          curText = []
        }
      } else {
        segments.push([0, timing.charGapMs])
        cursorMs += timing.charGapMs
      }
    }
    const startMs = cursorMs
    const code = tok.morse
    for (let ei = 0; ei < code.length; ei++) {
      if (ei > 0) {
        segments.push([0, timing.intraGapMs])
        cursorMs += timing.intraGapMs
      }
      const dur = code[ei] === '-' ? timing.dashMs : timing.dotMs
      segments.push([hz, dur])
      cursorMs += dur
    }
    const endMs = cursorMs
    tokens.push({
      index: i,
      display: tok.display,
      morse: code,
      inputStart: tok.inputStart,
      inputEnd: tok.inputEnd,
      startMs,
      endMs,
      wordBreakBefore: tok.wordBreakBefore,
    })
    curMorse.push(code)
    curText.push(tok.display)
  }

  if (curMorse.length) {
    morseWords.push(curMorse.join(' '))
    textWords.push(curText.join(''))
  }

  return {
    tokens,
    segments,
    totalMs: cursorMs,
    morseText: morseWords.join(' / '),
    decodedText: textWords.join(' '),
    timing,
    wpm: speed,
    farnsworthWpm: spacing,
    toneHz: hz,
  }
}

/** Synthesizes click-free 5 ms raised-cosine PCM for a CW plan, with optional silence padding and gain scale. */
export function synthesizePlanPcm(plan, { sampleRate = DEFAULT_RATE, leadInMs = 0, tailMs = 0, scale = 1 } = {}) {
  const segments = plan?.segments ?? []
  const leadSamples = Math.max(0, Math.floor((sampleRate * leadInMs) / 1000))
  const tailSamples = Math.max(0, Math.floor((sampleRate * tailMs) / 1000))
  let bodySamples = 0
  const lengths = segments.map(([, dur]) => {
    const n = Math.max(0, Math.floor((sampleRate * dur) / 1000))
    bodySamples += n
    return n
  })
  const out = new Float32Array(leadSamples + bodySamples + tailSamples)
  let offset = leadSamples
  for (let i = 0; i < segments.length; i++) {
    const [freq, dur] = segments[i]
    const n = lengths[i]
    if (freq > 0 && n > 0) {
      const tone = synthesizeTonePcm(dur, freq, sampleRate)
      if (scale === 1) {
        out.set(tone, offset)
      } else {
        for (let j = 0; j < tone.length; j++) out[offset + j] = tone[j] * scale
      }
    }
    offset += n
  }
  return out
}

/** Synthesizes a 16 kHz mono 16-bit WAV Blob with clean lead-in/tail padding for players and the ML decoder. */
export function buildSendWavBlob(input, opts = {}) {
  const plan = planCw(input, opts)
  if (!plan.tokens.length) return null
  const samples = synthesizePlanPcm(plan, {
    sampleRate: RATE,
    leadInMs: 350,
    tailMs: 500,
    scale: 0.8,
  })
  const pcm = toPcm(samples)
  return { blob: wav(pcm), seconds: pcm.length / RATE, plan }
}

/** Synthesizes PCM for a single Morse code string (used by live keyer timeline scheduling). */
function synthesizeCodePcm(code, timing, toneHz, sampleRate) {
  const segments = []
  for (let ei = 0; ei < code.length; ei++) {
    if (ei > 0) segments.push([0, timing.intraGapMs])
    segments.push([toneHz, code[ei] === '-' ? timing.dashMs : timing.dotMs])
  }
  return synthesizePlanPcm({ segments }, { sampleRate })
}

/** WebAudio playback engine supporting both compose playback (with offset resume) and timeline-scheduled live keying. */
class SendAudio {
  #context = null
  #current = null
  #scheduled = new Set()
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

  get currentTime() {
    return this.#context ? this.#context.currentTime : 0
  }

  play(pcm, offsetSec = 0) {
    this.stop()
    const context = this.#context
    if (!context || !pcm?.length) return Promise.resolve(true)
    const duration = pcm.length / this.#rate
    const startOffset = Math.max(0, Math.min(duration, Number(offsetSec) || 0))
    if (startOffset >= duration - 0.001) return Promise.resolve(true)

    const buffer = context.createBuffer(1, pcm.length, this.#rate)
    buffer.getChannelData(0).set(pcm)
    const node = context.createBufferSource()
    node.buffer = buffer
    const gain = context.createGain()
    const now = context.currentTime
    if (startOffset > 0) {
      gain.gain.setValueAtTime(0, now)
      gain.gain.linearRampToValueAtTime(GAIN, now + RESUME_FADE)
    } else {
      gain.gain.setValueAtTime(GAIN, now)
    }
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
      node.start(now, startOffset)
    })
  }

  schedule(pcm, startTimeSec) {
    const context = this.#context
    const durSec = (pcm?.length ?? 0) / this.#rate
    if (!context || !pcm?.length) return { startTime: startTimeSec, endTime: startTimeSec + durSec }
    const buffer = context.createBuffer(1, pcm.length, this.#rate)
    buffer.getChannelData(0).set(pcm)
    const node = context.createBufferSource()
    node.buffer = buffer
    const gain = context.createGain()
    const startAt = Math.max(context.currentTime, startTimeSec)
    gain.gain.setValueAtTime(GAIN, startAt)
    node.connect(gain).connect(context.destination)
    const entry = { node, gain, startTime: startAt, endTime: startAt + durSec }
    this.#scheduled.add(entry)
    node.onended = () => { this.#scheduled.delete(entry) }
    node.start(startAt)
    return { startTime: startAt, endTime: startAt + durSec }
  }

  stop() {
    const context = this.#context
    const now = context ? context.currentTime : 0

    const active = this.#current
    this.#current = null
    if (active) {
      if (!active.done) {
        active.done = true
        active.resolve(false)
      }
      if (context) {
        try {
          active.gain.gain.cancelScheduledValues(now)
          active.gain.gain.setValueAtTime(active.gain.gain.value, now)
          active.gain.gain.linearRampToValueAtTime(0, now + STOP_FADE)
          active.node.stop(now + STOP_FADE + 0.005)
        } catch { /* already stopped */ }
      }
    }

    if (this.#scheduled.size) {
      const entries = [...this.#scheduled]
      this.#scheduled.clear()
      for (const entry of entries) {
        if (!context) continue
        try {
          entry.gain.gain.cancelScheduledValues(now)
          if (entry.startTime > now + 0.002) {
            entry.gain.gain.setValueAtTime(0, now)
            entry.node.stop(now)
          } else {
            entry.gain.gain.setValueAtTime(entry.gain.gain.value, now)
            entry.gain.gain.linearRampToValueAtTime(0, now + STOP_FADE)
            entry.node.stop(now + STOP_FADE + 0.005)
          }
        } catch { /* already stopped */ }
      }
    }
  }
}

export class CwSender {
  onchange = () => {}
  settings = { ...SEND_DEFAULTS }
  phase = 'idle'
  liveArmed = false
  plan = null
  atMs = 0
  activeTokenIndex = -1
  sentCount = 0
  queuedCount = 0
  liveTokens = []
  error = null

  #prepareOutput
  #onAudioActive
  #audio
  #audioActive = false
  #now
  #setTimer
  #clearTimer
  #storage
  #run = 0
  #timer = null
  #playStartedAt = 0
  #playStartOffsetMs = 0
  #liveCursor = 0
  #liveNextTime = 0
  #liveLastEndTime = 0
  #liveHadToken = false
  #liveNeedWordGap = false
  #liveTrailingSpaces = 0

  constructor({
    prepareOutput = async () => ({ sink: '' }),
    onAudioActive = () => {},
    audio = null,
    now = () => (globalThis.performance?.now?.() ?? Date.now()),
    setTimer = (fn, ms) => setTimeout(fn, ms),
    clearTimer = (id) => clearTimeout(id),
    storage = null,
  } = {}) {
    this.#prepareOutput = prepareOutput
    this.#onAudioActive = onAudioActive
    this.#audio = audio ?? new SendAudio()
    this.#now = now
    this.#setTimer = setTimer
    this.#clearTimer = clearTimer
    this.#storage = storage
    this.#loadSettings()
  }

  get active() {
    return this.phase === 'playing' || this.phase === 'paused' || this.liveArmed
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
      if (typeof parsed.text === 'string') this.settings.text = parsed.text
      const wpm = clampInt(parsed.wpm, 5, 60, SEND_DEFAULTS.wpm)
      this.settings.wpm = wpm
      this.settings.farnsworthWpm = clampInt(parsed.farnsworthWpm, 5, wpm, wpm)
      this.settings.toneHz = clampInt(parsed.toneHz, 300, 1200, SEND_DEFAULTS.toneHz)
      this.settings.morseInput = Boolean(parsed.morseInput)
      this.settings.showText = Boolean(parsed.showText)
      this.settings.liveKeyer = Boolean(parsed.liveKeyer)
    } catch { /* use defaults */ }
  }

  #saveSettings() {
    try {
      this.#getStorage()?.setItem(STORAGE_KEY, JSON.stringify(this.settings))
    } catch { /* session only */ }
  }

  #setAudioActive(on) {
    const next = Boolean(on)
    if (this.#audioActive === next) return
    this.#audioActive = next
    this.#onAudioActive(next)
  }

  #clearTicker() {
    if (this.#timer != null) {
      this.#clearTimer(this.#timer)
      this.#timer = null
    }
  }

  /** Computes the current plan for the configured text and settings. */
  currentPlan() {
    return planCw(this.settings.text, {
      morseInput: this.settings.morseInput,
      wpm: this.settings.wpm,
      farnsworthWpm: this.settings.farnsworthWpm,
      toneHz: this.settings.toneHz,
    })
  }

  set(name, value) {
    if (name === 'text') {
      const prev = this.settings.text
      const next = String(value ?? '')
      this.settings.text = next
      this.error = null
      this.#saveSettings()
      if (this.liveArmed) {
        this.#onLiveTextChanged(prev, next)
      } else if (this.phase === 'paused' || this.phase === 'playing') {
        this.stop()
        return
      }
      this.onchange()
      return
    }
    if (name === 'wpm') {
      const prevWpm = this.settings.wpm
      const nextWpm = clampInt(value, 5, 60, prevWpm)
      this.settings.wpm = nextWpm
      if (this.settings.farnsworthWpm === prevWpm) {
        this.settings.farnsworthWpm = nextWpm
      } else if (this.settings.farnsworthWpm > nextWpm) {
        this.settings.farnsworthWpm = nextWpm
      }
      if (this.phase === 'paused') this.#resetPaused()
    } else if (name === 'farnsworthWpm') {
      this.settings.farnsworthWpm = clampInt(value, 5, this.settings.wpm, this.settings.farnsworthWpm)
      if (this.phase === 'paused') this.#resetPaused()
    } else if (name === 'toneHz') {
      this.settings.toneHz = clampInt(value, 300, 1200, this.settings.toneHz)
      if (this.phase === 'paused') this.#resetPaused()
    } else if (name === 'morseInput') {
      const next = Boolean(value)
      if (this.settings.morseInput !== next) {
        this.settings.morseInput = next
        if (this.active) this.stop()
      }
    } else if (name === 'showText') {
      this.settings.showText = Boolean(value)
    } else if (name === 'liveKeyer') {
      const next = Boolean(value)
      if (this.settings.liveKeyer !== next) {
        this.settings.liveKeyer = next
        if (this.active) this.stop()
      }
    } else {
      return
    }
    this.error = null
    this.#saveSettings()
    this.onchange()
  }

  #resetPaused() {
    this.#run++
    this.phase = 'idle'
    this.plan = null
    this.atMs = 0
    this.activeTokenIndex = -1
    this.sentCount = 0
    this.queuedCount = 0
  }

  #syncComposeProgress(ms) {
    const plan = this.plan
    if (!plan || !plan.tokens.length) {
      this.atMs = 0
      this.activeTokenIndex = -1
      this.sentCount = 0
      this.queuedCount = 0
      return
    }
    const clamped = Math.max(0, Math.min(plan.totalMs, ms))
    this.atMs = clamped
    let sent = 0
    let active = -1
    for (let i = 0; i < plan.tokens.length; i++) {
      const tok = plan.tokens[i]
      if (clamped >= tok.endMs) {
        sent = i + 1
      } else if (clamped >= tok.startMs && clamped < tok.endMs) {
        active = i
        break
      } else {
        break
      }
    }
    this.sentCount = sent
    this.activeTokenIndex = active
    this.queuedCount = plan.tokens.length - sent - (active >= 0 ? 1 : 0)
  }

  #scheduleComposeTick(run) {
    this.#clearTicker()
    this.#timer = this.#setTimer(() => {
      if (run !== this.#run || this.phase !== 'playing') return
      const elapsed = this.#now() - this.#playStartedAt
      this.#syncComposeProgress(this.#playStartOffsetMs + elapsed)
      this.onchange()
      if (this.phase === 'playing') this.#scheduleComposeTick(run)
    }, TICK_MS)
  }

  async play() {
    if (this.settings.liveKeyer) return this.startLive()
    if (this.phase === 'playing') return true

    const freshPlan = this.currentPlan()
    if (!freshPlan.tokens.length) {
      this.error = this.settings.morseInput
        ? 'Enter Morse code using dots (.) and dashes (-).'
        : 'Enter at least one valid Morse character to send.'
      this.onchange()
      return false
    }

    const resuming = this.phase === 'paused' && this.plan && this.atMs > 0 && this.atMs < this.plan.totalMs
    const plan = resuming ? this.plan : freshPlan
    const offsetMs = resuming ? this.atMs : 0

    const run = ++this.#run
    this.error = null
    const out = await this.#prepareOutput(() => this.play())
    if (!out || run !== this.#run) return false

    try {
      await this.#audio.prepare(out.sink ?? '')
    } catch (e) {
      if (run !== this.#run) return false
      this.error = `Could not start CW audio: ${e?.message ?? e}`
      this.onchange()
      return false
    }
    if (run !== this.#run) return false

    const pcm = synthesizePlanPcm(plan, { sampleRate: this.#audio.sampleRate })
    this.plan = plan
    this.phase = 'playing'
    this.#playStartedAt = this.#now()
    this.#playStartOffsetMs = offsetMs
    this.#syncComposeProgress(offsetMs)
    this.#setAudioActive(true)
    this.#scheduleComposeTick(run)
    this.onchange()

    let completed = false
    try {
      completed = await this.#audio.play(pcm, offsetMs / 1000)
    } catch (e) {
      this.#failPlayback(run, e)
      return false
    }
    if (run !== this.#run || !completed) return false

    this.#clearTicker()
    this.phase = 'idle'
    this.plan = null
    this.atMs = 0
    this.activeTokenIndex = -1
    this.sentCount = 0
    this.queuedCount = 0
    this.#setAudioActive(false)
    this.onchange()
    return true
  }

  pause() {
    if (this.phase !== 'playing') return false
    this.#run++
    this.#clearTicker()
    const elapsed = this.#now() - this.#playStartedAt
    this.#syncComposeProgress(this.#playStartOffsetMs + elapsed)
    this.#audio.stop()
    this.#setAudioActive(false)
    this.phase = 'paused'
    this.onchange()
    return true
  }

  async startLive() {
    if (this.liveArmed) return true
    if (this.phase === 'playing' || this.phase === 'paused') this.stop()

    const run = ++this.#run
    this.error = null
    const out = await this.#prepareOutput(() => this.startLive())
    if (!out || run !== this.#run) return false

    try {
      await this.#audio.prepare(out.sink ?? '')
    } catch (e) {
      if (run !== this.#run) return false
      this.error = `Could not start live keyer audio: ${e?.message ?? e}`
      this.onchange()
      return false
    }
    if (run !== this.#run) return false

    this.settings.liveKeyer = true
    this.#saveSettings()
    this.liveArmed = true
    this.phase = 'live'
    this.plan = null
    this.atMs = 0
    this.liveTokens = []
    this.activeTokenIndex = -1
    this.sentCount = 0
    this.queuedCount = 0
    this.#liveCursor = this.settings.text.length
    this.#liveNextTime = 0
    this.#liveLastEndTime = 0
    this.#liveHadToken = false
    this.#liveNeedWordGap = false
    this.#liveTrailingSpaces = 0
    this.onchange()
    return true
  }

  stopLive() {
    if (!this.liveArmed) return false
    this.stop()
    return true
  }

  /** Clears the buffer and flushes queued audio; keeps live keyer armed if it was armed. */
  clearBuffer() {
    const wasArmed = this.liveArmed
    this.settings.text = ''
    this.error = null
    this.#saveSettings()
    if (wasArmed) {
      this.#clearTicker()
      this.#audio.stop()
      this.#setAudioActive(false)
      this.liveTokens = []
      this.activeTokenIndex = -1
      this.sentCount = 0
      this.queuedCount = 0
      this.#liveCursor = 0
      this.#liveNextTime = 0
      this.#liveLastEndTime = 0
      this.#liveHadToken = false
      this.#liveNeedWordGap = false
      this.#liveTrailingSpaces = 0
      this.onchange()
    } else {
      this.stop()
    }
  }

  #onLiveTextChanged(prev, next) {
    if (!this.liveArmed) return
    if (next.length === 0) {
      this.#clearTicker()
      this.#audio.stop()
      this.#setAudioActive(false)
      this.liveTokens = []
      this.activeTokenIndex = -1
      this.sentCount = 0
      this.queuedCount = 0
      this.#liveCursor = 0
      this.#liveNextTime = 0
      this.#liveLastEndTime = 0
      this.#liveHadToken = false
      this.#liveNeedWordGap = false
      this.#liveTrailingSpaces = 0
      return
    }

    // If the user edited or backspaced inside the already-consumed prefix, advance the cursor to
    // the end of `next` so existing suffix characters are never re-transmitted, and recompute
    // trailing separator state from `next`.
    if (next.length < this.#liveCursor || !next.startsWith(prev.slice(0, this.#liveCursor))) {
      this.#liveCursor = next.length
      if (this.settings.morseInput) {
        const tail = next.match(/[\s/]*$/)?.[0] ?? ''
        this.#liveTrailingSpaces = tail.match(/ *$/)?.[0].length ?? 0
        this.#liveNeedWordGap = this.#liveHadToken && /\/|[ ]{3,}/.test(tail)
      } else {
        this.#liveTrailingSpaces = 0
        this.#liveNeedWordGap = this.#liveHadToken && /\s$/.test(next)
      }
      return
    }

    const delta = next.slice(this.#liveCursor)
    if (!delta) return

    const scan = this.settings.morseInput
      ? tokenizeMorse(delta, {
        holdTrailingToken: true,
        baseOffset: this.#liveCursor,
        hadToken: this.#liveHadToken,
        pendingWordBreak: this.#liveNeedWordGap,
        leadingSpaces: this.#liveTrailingSpaces,
      })
      : tokenizeText(delta, {
        holdIncompleteProsign: true,
        baseOffset: this.#liveCursor,
        hadToken: this.#liveHadToken,
        pendingWordBreak: this.#liveNeedWordGap,
      })

    this.#liveCursor += scan.consumed
    this.#liveNeedWordGap = scan.trailingWordBreak
    this.#liveTrailingSpaces = this.settings.morseInput ? scan.trailingSpaces : 0
    if (!scan.tokens.length) return

    const timing = farnsworthGapsMs(this.settings.wpm, this.settings.farnsworthWpm)
    const sampleRate = this.#audio.sampleRate
    const run = this.#run

    try {
      for (const tok of scan.tokens) {
        const now = this.#audio.currentTime
        const gapMs = tok.wordBreakBefore ? timing.wordGapMs : timing.charGapMs
        const gapSec = gapMs / 1000
        let startSec
        if (this.#liveNextTime > now + 0.005) {
          startSec = this.#liveNextTime + gapSec
        } else {
          const minAfterPrev = this.#liveLastEndTime > 0 ? this.#liveLastEndTime + gapSec : 0
          startSec = Math.max(now + 0.02, minAfterPrev)
        }
        const pcm = synthesizeCodePcm(tok.morse, timing, this.settings.toneHz, sampleRate)
        const scheduled = this.#audio.schedule(pcm, startSec)
        this.liveTokens.push({
          index: this.liveTokens.length,
          display: tok.display,
          morse: tok.morse,
          inputStart: tok.inputStart,
          inputEnd: tok.inputEnd,
          startSec: scheduled.startTime,
          endSec: scheduled.endTime,
          wordBreakBefore: tok.wordBreakBefore,
        })
        this.#liveNextTime = scheduled.endTime
        this.#liveLastEndTime = scheduled.endTime
        this.#liveHadToken = true
      }
      this.#setAudioActive(true)
      this.#syncLiveProgress()
      this.#scheduleLiveTick(run)
    } catch (e) {
      this.#failPlayback(run, e)
    }
  }

  #syncLiveProgress() {
    const now = this.#audio.currentTime
    let sent = 0
    let active = -1
    let queued = 0
    for (let i = 0; i < this.liveTokens.length; i++) {
      const tok = this.liveTokens[i]
      if (now >= tok.endSec) {
        sent++
      } else if (now >= tok.startSec && now < tok.endSec) {
        active = i
      } else {
        queued++
      }
    }
    this.sentCount = sent
    this.activeTokenIndex = active
    this.queuedCount = queued
    return active >= 0 || queued > 0
  }

  #scheduleLiveTick(run) {
    if (this.#timer != null) return
    const tick = () => {
      this.#timer = null
      if (run !== this.#run || !this.liveArmed) return
      const stillBusy = this.#syncLiveProgress()
      if (!stillBusy) {
        this.#setAudioActive(false)
        this.onchange()
        return
      }
      this.onchange()
      this.#timer = this.#setTimer(tick, TICK_MS)
    }
    this.#timer = this.#setTimer(tick, TICK_MS)
  }

  /** Exports current input as a 16 kHz mono 16-bit WAV Blob, or sets `error` and returns `null`. */
  buildWav() {
    const result = buildSendWavBlob(this.settings.text, {
      morseInput: this.settings.morseInput,
      wpm: this.settings.wpm,
      farnsworthWpm: this.settings.farnsworthWpm,
      toneHz: this.settings.toneHz,
    })
    if (!result) {
      this.error = this.settings.morseInput
        ? 'Enter Morse code using dots (.) and dashes (-).'
        : 'Enter at least one valid Morse character to export.'
      this.onchange()
      return null
    }
    this.error = null
    return result
  }

  #failPlayback(run, err) {
    if (run !== this.#run) return
    this.stop()
    this.error = `CW audio playback failed: ${err?.message ?? err}`
    this.onchange()
  }

  stop() {
    this.#run++
    this.#clearTicker()
    this.#audio.stop()
    this.#setAudioActive(false)
    this.phase = 'idle'
    this.liveArmed = false
    this.plan = null
    this.atMs = 0
    this.activeTokenIndex = -1
    this.sentCount = 0
    this.queuedCount = 0
    this.liveTokens = []
    this.#liveCursor = 0
    this.#liveNextTime = 0
    this.#liveLastEndTime = 0
    this.#liveHadToken = false
    this.#liveNeedWordGap = false
    this.#liveTrailingSpaces = 0
    this.onchange()
  }
}
