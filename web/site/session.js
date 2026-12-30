// Everything the page shows, and what can be done. After Session.kt of the Android app.
import { keyingOf, Tape } from './keying.js'
import { Library } from './library.js'
import { Player, samplesOf, soundOf } from './player.js'
import { joined, RATE, toPcm } from './recording.js'
import { Replay } from './replay.js'
import { add, beganAt, EMPTY, keyed, keyingSeconds, textOf } from './transcript.js'
import { Waterfall } from './waterfall.js'

const MARGIN = 0.5
const BEFORE = 0.08
const GONE = 'The sound of this one is gone: only bookmarks and transcripts keep theirs'
/** Sound adapters, as the ones between a radio and a computer are called. */
const ADAPTER = /usb|digirig|codec|signalink|rigblaster|interface/i

export const DISPLAY = 'display'
export const FILE = 'file'
export const SIM = 'sim'
const END = { tokens: [], guess: '', pitch: null, end: true, signal: false, level: -100, telemetry: {} }

const DEFAULTS = { width: 120, size: 22, guess: false, letters: true, dits: false, view: 'tall', minimized: false, rising: true, zoom: 1, screenOn: true, deaf: true, source: '', output: '', theme: null, mode: 'dark', simPreset: 'quiet', simSound: true, simNoise: true }

/** Tightens [from, to] to the selected character slice of a boundary word using keyingOf, with proportional fallback. */
function trimWordBounds(pcm, pcmFrom, word, { startCol, endCol }, { hz, wpm }, trimStart, trimEnd) {
  const coarseFrom = beganAt(word, wpm) - BEFORE
  const coarseTo = word.to + BEFORE
  const keying = pcm?.length ? keyingOf(pcm, [word.text], { hz, wpm }) : null
  const tokens = [...word.text.matchAll(/<[^>]*>|R~|./gu)]
  const unitWpm = wpm ?? 20
  const durs = tokens.map(([t]) => keyingSeconds(t, unitWpm))
  const total = durs.reduce((a, b) => a + b, 0)
  const wordStart = beganAt(word, wpm)
  const wordSpan = Math.max(0, word.to - wordStart)

  let from = coarseFrom
  if (trimStart) {
    const hit = keying?.letters.find((l) => l.column >= startCol && l.column < endCol)
    if (hit && hit.column === startCol) {
      const prev = keying.letters.findLast((l) => l.column < startCol)
      const pad = prev && hit.from > prev.to ? Math.min(BEFORE, (hit.from - prev.to) / 2) : BEFORE
      from = pcmFrom + hit.from - pad
    } else if (total > 0) {
      const before = tokens.reduce((sum, t, i) => sum + (t.index < startCol ? durs[i] : 0), 0)
      from = wordStart + wordSpan * (before / total) - BEFORE
    }
  }

  let to = coarseTo
  if (trimEnd) {
    const lastToken = tokens.findLast((t) => t.index < endCol)
    const hit = keying?.letters.findLast((l) => l.column >= startCol && l.column < endCol)
    if (hit && lastToken && hit.column === lastToken.index) {
      const next = keying.letters.find((l) => l.column >= endCol)
      const pad = next && next.from > hit.to ? Math.min(BEFORE, (next.from - hit.to) / 2) : BEFORE
      to = pcmFrom + hit.to + pad
    } else if (total > 0) {
      const upto = tokens.reduce((sum, t, i) => sum + (t.index < endCol ? durs[i] : 0), 0)
      to = wordStart + wordSpan * (upto / total) + BEFORE
    }
  }

  from = Math.max(coarseFrom, Math.min(coarseTo, from))
  to = Math.max(coarseFrom, Math.min(coarseTo, to))
  return to > from ? { from, to } : { from: coarseFrom, to: coarseTo }
}

/** Just this word's sound and keying out of an opened recording or saved transcript, or null if it has no samples. */
export function wordClipOf(within, message, word, toSound = soundOf) {
  if (within?.tape?.offset == null || !within.sound) return null
  const at = (t) => Math.max(0, Math.min(within.sound.seconds, t - within.tape.offset))
  const from = at(beganAt(word, message.telemetry.wpm) - BEFORE)
  const to = at(word.to + BEFORE)
  if (!(to > from)) return null
  const first = Math.round(from * RATE)
  const samples = samplesOf(within.sound, first, Math.round(to * RATE))
  if (!samples.length) return null
  const keying = keyingOf(samples.map((v) => v * 32767), [word.text], { hz: message.pitch ?? message.telemetry.hz, wpm: message.telemetry.wpm })
  return { message, word, sound: toSound(samples, RATE), title: word.text, keying, within, from: first / RATE }
}

/** Just the selected words (or sub-word slice) out of an opened recording or saved transcript, or null if it has no samples. */
export function selectionClipOf(within, hits, toSound = soundOf) {
  if (within?.tape?.offset == null || !within.sound || !hits?.length) return null
  const first = hits[0]
  const last = hits.at(-1)
  const offset = within.tape.offset
  const at = (t) => Math.max(0, Math.min(within.sound.seconds, t - offset))
  const readWordPcm = (h) => {
    const f = at(beganAt(h.word, h.message.telemetry.wpm) - BEFORE)
    const t = at(h.word.to + BEFORE)
    if (!(t > f)) return null
    const startSample = Math.round(f * RATE)
    const samples = samplesOf(within.sound, startSample, Math.round(t * RATE))
    return samples.length ? { pcm: samples.map((v) => v * 32767), from: offset + startSample / RATE } : null
  }

  let from = beganAt(first.word, first.message.telemetry.wpm) - BEFORE
  let to = last.word.to + BEFORE
  const firstStart = first.startCol ?? 0
  const firstEnd = first.endCol ?? first.word.text.length
  const lastStart = last.startCol ?? 0
  const lastEnd = last.endCol ?? last.word.text.length
  const trimFirst = firstStart > 0
  const trimLast = lastEnd < last.word.text.length
  if (first === last && (trimFirst || trimLast)) {
    const w = readWordPcm(first)
    if (w) ({ from, to } = trimWordBounds(w.pcm, w.from, first.word, { startCol: firstStart, endCol: firstEnd }, { hz: first.message.pitch ?? first.message.telemetry.hz, wpm: first.message.telemetry.wpm }, trimFirst, trimLast))
  } else {
    if (trimFirst) {
      const w = readWordPcm(first)
      if (w) from = trimWordBounds(w.pcm, w.from, first.word, { startCol: firstStart, endCol: firstEnd }, { hz: first.message.pitch ?? first.message.telemetry.hz, wpm: first.message.telemetry.wpm }, true, false).from
    }
    if (trimLast) {
      const w = readWordPcm(last)
      if (w) to = trimWordBounds(w.pcm, w.from, last.word, { startCol: lastStart, endCol: lastEnd }, { hz: last.message.pitch ?? last.message.telemetry.hz, wpm: last.message.telemetry.wpm }, false, true).to
    }
  }

  const clipFrom = at(from)
  const clipTo = at(to)
  if (!(clipTo > clipFrom)) return null
  const firstSample = Math.round(clipFrom * RATE)
  const samples = samplesOf(within.sound, firstSample, Math.round(clipTo * RATE))
  if (!samples.length) return null
  const wordsText = hits.map((h) => h.text ?? h.word.text.slice(h.startCol ?? 0, h.endCol ?? h.word.text.length))
  const title = wordsText.join(' ')
  const keying = keyingOf(samples.map((v) => v * 32767), wordsText, { hz: first.message.pitch ?? first.message.telemetry.hz, wpm: first.message.telemetry.wpm })
  const singleWholeWord = hits.length === 1 && !trimFirst && !trimLast ? first.word : null
  const messages = new Set(hits.map((h) => h.message.id))
  return { message: first.message, word: singleWholeWord, words: new Set(hits.map((h) => h.word)), messages, sound: toSound(samples, RATE), title, keying, within, from: firstSample / RATE }
}

export class Session {
  /** Called when anything here has changed. */
  onchange = () => {}
  waterfall = new Waterfall()
  /** That of the recording or the transcript that is played. */
  replay = new Replay()
  /** Is it what is to be seen, when nothing is received? What was played last, and not what was received since. */
  replayed = false
  player = new Player()
  library = new Library()
  settings = { ...DEFAULTS }

  live = false
  /** While it gets the microphone or reads the file. */
  starting = false
  /** While a recording is opened, until all of it is decoded: what was there before, for if that is cancelled. */
  opening = null
  /** performance.now() when it began. */
  started = 0
  /** Of a file that is being decoded, 0 to 1; else null. */
  progress = null
  /** {text, action?, act?} */
  problem = null
  transcript = EMPTY
  telemetry = {}
  signal = false
  level = -100
  /** The pitch that is locked, or null. */
  lock = null
  /** Bookmarked before they are complete: to be bookmarked again, whole, when they are. */
  pending = new Set()
  /** While the transcript is being saved. */
  saving = false
  /** What was chosen for playing: {message, word, sound, title, keying}, of a word in `file` or a saved transcript also {within, from}: where it is there; or it is `file`, or a {transcript, sound, tape}. */
  clip = null
  /** The recording that was opened last: {id, title, sound, tape}. */
  file = null

  inputs = []
  outputs = []
  source = ''

  #run = Date.now()
  #worker
  #receivings = new Map()
  #receiving = null
  #asks = new Map()
  #count = 0
  #saved = 0
  #allowed = new Set()
  #wake = null
  #resume = false
  #monitor = null
  #monitorTurn = 0
  #monitorWarned = false
  #externalAudio = new Set()
  #devices = Promise.resolve()

  constructor() {
    try { Object.assign(this.settings, JSON.parse(localStorage.getItem('settings') ?? '{}')) } catch { /* the defaults */ }
    // as it was saved when that was a third view
    if (this.settings.view === 'off') Object.assign(this.settings, { view: 'tall', minimized: true })
    this.source = this.settings.source
    this.#worker = new Worker(new URL('worker.js', import.meta.url), { type: 'module' })
    this.#worker.onmessage = ({ data }) => this.#on[data.type](data)
    this.#worker.onerror = (e) => { this.#ended(`The decoder does not run in this browser: ${e.message ?? 'it did not load'}`) }
    this.player.onchange = () => { this.#deafen(); this.#duckMonitor(); this.onchange() }
    navigator.mediaDevices?.addEventListener?.('devicechange', () => {
      this.findDevices().then(() => {
        if (this.live && this.#receiving?.sim && this.settings.simSound) this.#syncSimMonitor({ ask: !this.#monitorWarned })
      })
    })
    document.addEventListener('visibilitychange', () => {
      if (document.visibilityState !== 'visible') return
      this.#stayAwake()
      this.#receiving?.context?.resume()
      this.#monitor?.context?.resume?.().catch?.(() => {})
    })
    this.#devices = this.findDevices()
    this.library.open(() => this.#say('The history is there when the other tabs with this page are closed or loaded again: they have an older version of it')).catch((e) => this.#say(`The history cannot be kept: ${e.message}`)).finally(() => this.onchange())
  }

  set(name, value) {
    this.settings[name] = value
    try { localStorage.setItem('settings', JSON.stringify(this.settings)) } catch { /* for this time only */ }
    if (name === 'width') this.#tellLock()
    if (name === 'screenOn') this.#stayAwake()
    if (name === 'deaf') this.#deafen()
    if (name === 'simPreset' && this.live && this.#receiving?.sim) this.#worker.postMessage({ type: 'sim-preset', preset: value })
    if (name === 'simNoise' && this.live && this.#receiving?.sim) this.#worker.postMessage({ type: 'sim-noise', on: Boolean(value) })
    if ((name === 'simSound' || name === 'output') && this.live && this.#receiving?.sim) this.#syncSimMonitor()
    this.onchange()
  }

  #say(text, action = null, act = null) { this.#monitorWarned = false; this.problem = text ? { text, action, act } : null; this.onchange() }
  dismiss() { this.#say(null) }
  /** Something that the user may do. */
  offer(text, action, act) { this.#say(text, action, act) }

  /** Would nothing be lost with the page? The sound of what is not bookmarked would. */
  get untouched() {
    return !this.live && !this.starting && !this.clip && !this.file && this.#externalAudio.size === 0 && !this.transcript.messages.length && !this.library.messages.some((m) => m.run === this.#run)
  }

  // -- where the sound comes from --

  static get canDisplay() {
    // the others have getDisplayMedia, but no sound with it
    return !!navigator.mediaDevices?.getDisplayMedia && 'CaptureController' in globalThis
  }

  findDevices() {
    if (!navigator.mediaDevices?.enumerateDevices) return this.#devices = Promise.resolve()
    const p = (async () => {
      const all = await navigator.mediaDevices.enumerateDevices().catch(() => []) ?? []
      const known = all.filter((d) => d.deviceId && d.deviceId !== 'communications')
      this.inputs = known.filter((d) => d.kind === 'audioinput')
      this.outputs = known.filter((d) => d.kind === 'audiooutput')
      this.onchange()
    })()
    this.#devices = p
    return p
  }

  /** The caller may start again. */
  choose(source) {
    this.stop()
    this.source = source
    if (source !== FILE) this.set('source', source)
    this.onchange()
  }

  // -- receiving --

  async start() {
    if (this.live || this.starting) return
    if (this.source === SIM) return this.#startSim()
    if (!navigator.mediaDevices) return this.#say('The browser gives the microphone only to pages with https')
    this.dismiss()
    this.starting = true
    this.onchange()
    let stream
    const display = this.source === DISPLAY
    try {
      stream = display ? await this.#captureDisplay() : await this.#captureInput()
      const track = stream.getAudioTracks()[0]
      if (!track) throw new Error('No sound came with it: choose a tab, or a screen, and turn on “Also share audio”')
      await this.#listen(stream, track, display)
      this.findDevices()                // now with their names
    } catch (e) {
      stream?.getTracks().forEach((t) => t.stop())
      const said = {
        NotAllowedError: display ? 'Sharing sound needs your consent each time. Only the sound is used, not the picture' : 'The browser has not let this page use the microphone: allow it in the settings of the site',
        NotFoundError: 'No microphone or adapter',
        OverconstrainedError: 'That microphone or adapter is not there',
        NotReadableError: 'The microphone or adapter is in use, or does not work',
      }
      this.#say(said[e.name] ?? e.message)
    } finally {
      this.starting = false
      this.onchange()
    }
  }

  #captureInput() {
    // without the noise reduction and gain control meant for voices
    const audio = { echoCancellation: false, noiseSuppression: false, autoGainControl: false }
    if (this.source) audio.deviceId = { exact: this.source }
    return navigator.mediaDevices.getUserMedia({ audio })
  }

  #captureDisplay() {
    const audio = { echoCancellation: false, noiseSuppression: false, autoGainControl: false, suppressLocalAudioPlayback: false, restrictOwnAudio: true }
    // there is no sound without a picture; make it a small one
    return navigator.mediaDevices.getDisplayMedia({ audio, video: { frameRate: 1, width: 160 }, systemAudio: 'include', selfBrowserSurface: 'exclude' })
  }

  async #listen(stream, track, display) {
    let context = this.#context(RATE)
    let input
    try { input = context.createMediaStreamSource(stream) } catch {
      // Firefox: only at the rate of the device. The worker resamples then
      context.close()
      context = this.#context()
      input = context.createMediaStreamSource(stream)
    }
    try {
      await context.audioWorklet.addModule(new URL('capture.js', import.meta.url))
      await context.resume()
    } catch (e) { context.close(); throw e }
    const node = new AudioWorkletNode(context, 'capture')
    const pipe = new MessageChannel()
    node.port.postMessage(pipe.port1, [pipe.port1])
    input.connect(node).connect(context.destination)        // silence: a node that leads nowhere may not run
    const settings = track.getSettings()
    const hearsPage = display
      ? stream.getVideoTracks()[0]?.getSettings().displaySurface !== 'browser' && settings.restrictOwnAudio !== true
      : !ADAPTER.test(track.label)
    const receiving = this.#begin({ stream, context, hearsPage, group: display ? null : settings.groupId })
    track.onended = () => { if (this.#receiving === receiving) this.stop(display ? 'The sharing of sound has ended' : 'The sound stopped: the microphone or adapter is gone') }
    this.#worker.postMessage({ type: 'open', id: receiving.id, rate: context.sampleRate, port: pipe.port2 }, [pipe.port2])
  }

  #context(rate) {
    const options = { latencyHint: 'playback', ...rate && { sampleRate: rate } }
    // where it can be, without an output: that could be a radio's
    try { return new AudioContext({ ...options, sinkId: { type: 'none' } }) } catch { return new AudioContext(options) }
  }

  #begin(more) {
    const receiving = { id: ++this.#count, epoch: Date.now(), after: this.#lastId(), ...more }
    this.#receivings.set(receiving.id, receiving)
    this.#receiving = receiving
    this.live = true
    this.replayed = !!more.file
    this.started = performance.now()
    this.#tellLock()
    this.#deafen()
    this.#stayAwake()
    this.onchange()
    return receiving
  }

  #lastId() { return Math.max(0, this.library.messages[0]?.id ?? 0, this.transcript.messages.at(-1)?.id ?? 0) }

  /** Decodes a recording. */
  async open(file) {
    this.stop()
    if (this.starting) return
    this.dismiss()
    const opening = this.opening = { id: null, source: this.source, telemetry: this.telemetry }
    const cancelled = () => this.opening !== opening
    this.starting = true
    this.source = FILE
    this.onchange()
    try {
      const context = new OfflineAudioContext(1, 1, RATE)
      const bytes = await file.arrayBuffer()
      if (cancelled()) return
      const sound = await context.decodeAudioData(bytes).catch(() => { throw new Error(`The browser cannot read ${file.name} as sound`) })
      if (cancelled()) return
      const samples = new Float32Array(sound.length)
      for (let c = 0; c < sound.numberOfChannels; c++) {
        const channel = sound.getChannelData(c)
        for (let i = 0; i < samples.length; i++) samples[i] += channel[i] / sound.numberOfChannels
      }
      const whole = soundOf(samples, RATE)
      Object.assign(opening, { file: this.file, clip: this.clip, replayed: this.replayed })
      const receiving = this.#begin({ file: file.name })
      opening.id = receiving.id
      this.player.stop()
      this.file = this.clip = { id: receiving.id, title: file.name, sound: whole, tape: new Tape((from, to) => samplesOf(whole, from, to), null) }
      this.progress = 0
      this.#worker.postMessage({ type: 'open', id: receiving.id, rate: RATE, samples }, [samples.buffer])
    } catch (e) {
      if (cancelled()) return
      this.opening = null
      this.starting = false
      this.#say(e.message)
    } finally {
      // else it may be something else that is starting
      if (!cancelled()) this.starting = false
      this.onchange()
    }
  }

  /** As if the recording had not been opened; but what was bookmarked of it stays. */
  #cancel() {
    const { id, source, telemetry, file, clip, replayed } = this.opening
    this.opening = null
    this.starting = false
    this.source = source
    if (id == null) return this.onchange()              // not read yet
    const { after, before } = this.#receivings.get(id)
    this.#worker.postMessage({ type: 'stop', id })
    this.#receivings.delete(id)
    if (before) this.transcript = before
    const gone = this.library.messages.filter((m) => m.id > after && !this.isBookmarked(m)).map((m) => m.id)
    this.pending.clear()
    if (this.clip === this.file || this.clip?.within === this.file || this.clip?.message?.id > after) { this.player.stop(); this.clip = clip }
    this.file = file
    this.replayed = replayed
    this.telemetry = telemetry
    this.waterfall.clear()
    this.#ended(null)
    if (gone.length) this.#keep(this.library.deleteAll(gone))
  }

  stop(why = null) {
    if (this.opening) return this.#cancel()
    if (this.live) this.#worker.postMessage({ type: 'stop', id: this.#receiving.id })
    this.#ended(why)
  }

  #simSeed() {
    if (globalThis.crypto?.getRandomValues) {
      const buf = new Uint32Array(2)
      globalThis.crypto.getRandomValues(buf)
      return { seedLo: buf[0], seedHi: buf[1] }
    }
    return { seedLo: (Math.random() * 0x1_0000_0000) >>> 0, seedHi: (Date.now() & 0xffff_ffff) >>> 0 }
  }

  async #startSim() {
    this.dismiss()
    const receiving = this.#begin({ sim: true, hearsPage: false })
    const { seedLo, seedHi } = this.#simSeed()
    this.#worker.postMessage({ type: 'start', id: receiving.id, rate: RATE, sim: { preset: this.settings.simPreset, noise: Boolean(this.settings.simNoise), seedLo, seedHi } })
    await this.#syncSimMonitor()
  }

  #muteMonitor(m) {
    m.target = 0
    const now = m.context.currentTime
    m.gain.gain.cancelScheduledValues(now)
    m.gain.gain.setValueAtTime(0, now)
    for (const node of m.nodes) {
      try { node.stop() } catch { /* already ended */ }
    }
    m.nodes.clear()
    m.nextTime = 0
  }

  async #syncSimMonitor({ ask = true } = {}) {
    const turn = ++this.#monitorTurn
    if (!this.live || !this.#receiving?.sim) {
      this.#closeMonitor()
      return
    }
    if (!this.settings.simSound) {
      this.#worker.postMessage({ type: 'sim-sound', on: false })
      this.#closeMonitor()
      if (this.#monitorWarned) this.dismiss()
      return
    }
    // Keep monitor muted and stop chunk transfer until devices and sink routing are verified.
    this.#worker.postMessage({ type: 'sim-sound', on: false })
    if (this.#monitor) {
      this.#monitor.ready = false
      this.#muteMonitor(this.#monitor)
    }
    await this.#devices
    if (turn !== this.#monitorTurn || !this.live || !this.#receiving?.sim || !this.settings.simSound) return

    const { sink, name, risk } = this.#output()
    if (risk && !this.#allowed.has(name)) {
      this.#worker.postMessage({ type: 'sim-sound', on: false })
      this.#closeMonitor()
      if (ask) {
        this.#say(
          `Simulated band audio muted: ${risk}. If that is an adapter to a radio, playing would key it.${Player.canChoose ? ' Another output can be chosen in the settings.' : ''}`,
          'Play anyway',
          () => { this.#allowed.add(name); this.dismiss(); this.#syncSimMonitor() },
        )
        this.#monitorWarned = true
      }
      return
    }
    if (this.#monitorWarned) this.dismiss()
    if (typeof AudioContext === 'undefined') return
    let m = this.#monitor
    if (!m) {
      const context = new AudioContext({ latencyHint: 'playback' })
      const gain = context.createGain()
      const now = context.currentTime
      gain.gain.setValueAtTime(0, now)
      gain.connect(context.destination)
      m = { context, gain, nextTime: 0, nodes: new Set(), target: 0, ready: false }
      this.#monitor = m
    }
    if (Player.canChoose && typeof m.context.setSinkId === 'function' && m.context.sinkId !== sink) {
      m.ready = false
      this.#muteMonitor(m)
      this.#worker.postMessage({ type: 'sim-sound', on: false })
      try {
        await m.context.setSinkId(sink)
      } catch (e) {
        if (turn !== this.#monitorTurn) return
        this.#closeMonitor()
        this.#worker.postMessage({ type: 'sim-sound', on: false })
        this.#say(`Could not play simulated band: ${e.message}`)
        return
      }
      if (turn !== this.#monitorTurn || !this.live || !this.#receiving?.sim || !this.settings.simSound) return
    }
    m.ready = true
    m.context.resume?.().catch?.(() => {})
    this.#duckMonitor()
    this.#worker.postMessage({ type: 'sim-sound', on: true })
  }

  #duckMonitor() {
    const m = this.#monitor
    if (!m) return
    const want = m.ready && this.settings.simSound && !this.player.playing && this.#externalAudio.size === 0 ? 1 : 0
    if (m.target === want) return
    m.target = want
    const now = m.context.currentTime
    m.gain.gain.cancelScheduledValues(now)
    m.gain.gain.setValueAtTime(m.gain.gain.value, now)
    m.gain.gain.linearRampToValueAtTime(want, now + 0.005)
  }

  #closeMonitor() {
    this.#monitorTurn++
    const m = this.#monitor
    this.#monitor = null
    if (!m) return
    const shutdown = () => {
      for (const node of m.nodes) {
        try { node.stop() } catch { /* already ended */ }
      }
      m.nodes.clear()
      m.context.close?.().catch?.(() => {})
    }
    if (m.nodes.size > 0 && m.gain?.gain?.linearRampToValueAtTime) {
      const now = m.context.currentTime
      m.gain.gain.cancelScheduledValues(now)
      m.gain.gain.setValueAtTime(m.gain.gain.value, now)
      m.gain.gain.linearRampToValueAtTime(0, now + 0.005)
      const timer = setTimeout(shutdown, 15)
      timer.unref?.()
    } else {
      shutdown()
    }
  }

  #ended(why) {
    const was = this.#receiving
    this.#receiving = null
    if (this.opening?.id != null) this.opening = null
    was?.stream?.getTracks().forEach((t) => t.stop())
    was?.context?.close()
    this.#closeMonitor()
    this.live = false
    this.signal = false
    this.level = -100
    this.progress = null
    this.#stayAwake()
    if (why) this.#say(why)
    else if (this.#monitorWarned) this.dismiss()
    this.onchange()
  }

  setLock(hz) { this.lock = hz; this.#tellLock(); this.onchange() }
  #tellLock() { this.#worker.postMessage({ type: 'lock', hz: this.lock, width: this.settings.width }) }

  /** Checks radio-adapter output safety and returns { sink } if safe to play, or null if blocked. */
  async prepareOutput(retry = null) {
    await this.#devices
    if (this.player.playing) this.player.pause()
    const { sink, name, risk } = this.#output()
    if (risk && !this.#allowed.has(name)) {
      this.#say(
        `Not played: ${risk}. If that is an adapter to a radio, playing would key it.${Player.canChoose ? ' Another output can be chosen in the settings.' : ''}`,
        'Play anyway',
        () => { this.#allowed.add(name); this.dismiss(); retry?.() },
      )
      return null
    }
    return { sink }
  }

  /** Marks whether an external audio source (such as quiz or send) is active so live microphone capture deafens and simulated band ducks. */
  setExternalAudio(source, active) {
    const on = Boolean(active)
    if (this.#externalAudio.has(source) === on) return
    if (on) this.#externalAudio.add(source)
    else this.#externalAudio.delete(source)
    this.#deafen()
    this.#duckMonitor()
    this.onchange()
  }

  /** Marks whether quiz audio is active so live microphone capture deafens and simulated band ducks. */
  setQuizAudio(active) { this.setExternalAudio('quiz', active) }

  /** Marks whether CW sender audio is active so live microphone capture deafens and simulated band ducks. */
  setSendAudio(active) { this.setExternalAudio('send', active) }

  /** The microphone hears what the page plays: that was received before. */
  #deafen() {
    clearTimeout(this.deafening)
    const on = (this.player.playing || this.#externalAudio.size > 0) && this.settings.deaf && !!this.#receiving?.hearsPage
    if (on) this.#worker.postMessage({ type: 'deaf', on })
    else this.deafening = setTimeout(() => this.#worker.postMessage({ type: 'deaf', on }), 700)       // until it has died away
  }

  async #stayAwake() {
    const want = this.live && this.settings.screenOn && document.visibilityState === 'visible'
    if (!want) { this.#wake?.release(); this.#wake = null; return }
    if (this.#wake && !this.#wake.released) return
    try {
      const wake = await navigator.wakeLock?.request('screen')
      if (this.live && this.settings.screenOn) this.#wake = wake
      else wake?.release()
    } catch { /* low on battery, say */ }
  }

  #on = {
    copy: ({ id, offset, copy, rows }) => {
      const from = this.#receivings.get(id)
      if (!from) return                 // it was cancelled
      from.row ??= this.waterfall.rows
      if (this.file?.id === id) this.file.tape.offset ??= offset
      this.#take(id, offset, copy)
      this.waterfall.add(rows)
      if (this.#receiving?.id === id) {
        this.signal = copy.signal
        this.level = copy.level
        if (copy.telemetry.wpm != null || copy.telemetry.hz != null) this.telemetry = copy.telemetry
      }
      this.onchange()
    },
    progress: ({ id, done }) => { if (this.#receiving?.id === id) this.progress = done; this.onchange() },
    closed: ({ id, offset, copy, finished }) => {
      this.#take(id, offset, copy)
      this.#receivings.delete(id)
      // from now on it is seen where it is played
      if (this.file?.id === id) this.waterfall.clear()
      if (finished && this.#receiving?.id === id) this.#ended(null)
      this.onchange()
    },
    failed: ({ id, why }) => {
      this.#take(id, 0, END)
      this.#receivings.delete(id)
      if (this.#receiving?.id === id) this.#ended(why)
    },
    sound: ({ ask, pcm, from }) => { this.#asks.get(ask)(pcm && { pcm, from }); this.#asks.delete(ask) },
    'sim-audio': ({ id, samples, rate }) => {
      const m = this.#monitor
      if (this.#receiving?.id !== id || !m || !m.ready || !this.settings.simSound || !samples?.length) return
      const { context, gain, nodes } = m
      if (context.state === 'suspended') {
        context.resume?.().catch?.(() => {})
        return
      }
      const buffer = context.createBuffer(1, samples.length, rate)
      buffer.getChannelData(0).set(samples)
      const now = context.currentTime
      let startAt = m.nextTime
      if (startAt === 0) startAt = now + 0.12
      else if (startAt < now) startAt = now + 0.05
      else if (startAt > now + 0.5) startAt = now + 0.12
      const node = context.createBufferSource()
      node.buffer = buffer
      node.connect(gain)
      nodes.add(node)
      node.onended = () => { nodes.delete(node) }
      node.start(startAt)
      m.nextTime = startAt + samples.length / rate
    },
  }

  #take(id, offset, copy) {
    const from = this.#receivings.get(id)
    if (!from) return
    const was = this.transcript
    from.before ??= was
    const now = add(was, copy, { offset, epoch: from.epoch, run: this.#run, after: from.after, file: from.file })
    this.transcript = now
    const row = from.row ?? this.waterfall.rows
    this.waterfall.forget()
    this.waterfall.key(copy.marks ?? [], copy.down ?? null, row)
    this.#annotate(now, copy, offset, row)
    if (!copy.end && copy.guesses?.length) {
      // in the words that it would make
      const guess = { ...copy, tokens: copy.guesses }
      this.#annotate(add(now, guess, { offset, epoch: from.epoch, run: this.#run, after: from.after }), guess, offset, row, true)
    }
    this.waterfall.match()
    // those that were open, or are new, and are not open any more
    const open = now.open ? now.messages.at(-1) : null
    const before = was.messages.at(-1)?.id ?? 0
    for (const m of now.messages) if (m !== open && (m.id > before || was.open && m.id === before)) this.#complete(m)
    if (open && copy.tokens.length && performance.now() - this.#saved > 10_000) {
      this.#saved = performance.now()       // while it is being received, so that it is not lost with the page
      this.#keep(this.library.add(open))
    }
  }

  /** Writes what was copied on the waterfall, in the words and lanes of the transcript. */
  #annotate(transcript, copy, offset, row, maybe = false) {
    for (const token of copy.tokens) {
      if (!token.text.trim()) continue
      const at = offset + token.at
      const m = transcript.messages.findLast((m) => m.words[0].from <= at)
      if (!m) continue
      const word = m.words.findLast((w) => w.from <= at).from
      this.waterfall.write({ text: token.text, word, hz: token.hz ?? m.pitch, lane: m.lane, ...keyed(token, copy.telemetry.wpm ?? m.telemetry.wpm), maybe }, row)
    }
  }

  #complete(message) {
    this.#keep(this.library.add(message))
    if (this.pending.delete(message.id)) this.#bookmark(message)
  }

  async #keep(change) {
    this.onchange()
    try { await change } catch (e) { this.#say(`Could not save: ${e.message}`) }
    this.onchange()
  }

  // -- bookmarks and replay --

  isBookmarked(m) { return this.pending.has(m.id) || !!this.library.get(m.id)?.audio }
  hasSound(m) { return m.run === this.#run || !!this.library.get(m.id)?.audio }

  toggleBookmark(m) {
    if (this.isBookmarked(m)) {
      this.pending.delete(m.id)
      return this.#keep(this.library.unbookmark(m.id))
    }
    if (this.transcript.open && this.transcript.messages.at(-1).id === m.id) this.pending.add(m.id)
    return this.#bookmark(m)
  }

  async #bookmark(m) {
    const from = Math.max(0, m.words[0].from - MARGIN)
    const pcm = m.run === this.#run ? (await this.#read(from, m.words.at(-1).to + MARGIN))?.pcm : null
    if (!pcm) { this.pending.delete(m.id); return this.#say(GONE) }
    // what was asked for when it was still open is not to undo what came after
    const now = this.library.get(m.id)
    if (now && now.words.length > m.words.length) return
    return this.#keep(this.library.bookmark(m, pcm, from))
  }

  delete(m) {
    if (!this.clip?.within?.transcript && (this.clip?.message?.id === m.id || this.clip?.messages?.has(m.id))) this.closeClip()
    this.pending.delete(m.id)
    return this.#keep(this.library.delete(m.id))
  }

  // -- transcripts --

  /** The transcript that was saved of what is on the screen, or of the first part of it. */
  get #savedOfThis() {
    const first = this.transcript.messages[0]?.id
    return this.library.transcripts.find((t) => t.messages[0].id === first)
  }

  /** Is all that is on the screen in a saved transcript? */
  get isSaved() {
    const { messages } = this.transcript
    const saved = this.#savedOfThis?.messages
    return !!saved && saved.length === messages.length && textOf(saved.at(-1)) === textOf(messages.at(-1))
  }

  /** Saves all that is on the screen, with the sound from its beginning to its end. What was saved of it before is replaced. */
  async saveTranscript() {
    const { messages } = this.transcript
    if (this.saving || !messages.length) return
    this.saving = true
    this.onchange()
    try {
      const from = Math.max(0, messages[0].words[0].from - MARGIN)
      const now = await this.#soundOfAll(messages, from, messages.at(-1).words.at(-1).to + MARGIN)
      if (!now) return this.#say(GONE)
      let sound = now
      let { id } = messages[0]
      const was = this.#savedOfThis
      if (was && now.from > was.audioFrom) {
        // the recording has not all of it any more, but what was saved may
        const pcm = await this.library.transcriptSound(was.id)
        const both = pcm && joined({ pcm, from: was.audioFrom }, now)
        if (both) { sound = both; id = was.id } else id = Date.now()
      } else if (was) id = was.id
      await this.library.saveTranscript({ id, messages, audioFrom: sound.from, seconds: sound.pcm.length / RATE }, sound.pcm)
      const lost = Math.ceil((sound.from - from) / 60)
      if (sound.from - from > 1) this.#say(`The transcript is saved, but the sound of its first ${lost === 1 ? 'minute' : `${lost} minutes`} is gone: only the last hour is kept`)
    } catch (e) { this.#say(`Could not save the transcript: ${e.message}`) } finally {
      this.saving = false
      this.onchange()
    }
  }

  /** {pcm, from}, or null. Of a file there is all of it, however long it is. */
  #soundOfAll(messages, from, to) {
    const { file } = this
    if (!file || !messages.every((m) => this.#inFile(m))) return this.#read(from, to)
    const { offset } = file.tape
    const first = Math.max(0, Math.round((from - offset) * RATE))
    return { pcm: toPcm(samplesOf(file.sound, first, Math.round((to - offset) * RATE))), from: offset + first / RATE }
  }

  /** From its beginning, or only this word. */
  async replayTranscript(transcript, message = null, word = null) {
    let container = this.clip?.within?.transcript === transcript ? this.clip.within
      : this.clip?.transcript === transcript ? this.clip : null
    if (!container) {
      const pcm = await this.library.transcriptSound(transcript.id).catch(() => null)
      if (!pcm) return this.#say('The sound of this transcript is gone')
      const sound = soundOf(pcm, RATE, 1 / 32768)
      container = { transcript, sound, tape: new Tape((from, to) => samplesOf(sound, from, to), transcript.audioFrom) }
    }
    if (!word) {
      if (this.clip !== container) { this.player.stop(); this.clip = container; this.onchange() }
      return this.#play()
    }
    const clip = wordClipOf(container, message, word)
    if (!clip) return
    this.player.stop()
    this.clip = clip
    this.onchange()
    return this.#play()
  }

  deleteTranscript(t) {
    if ((this.clip?.within ?? this.clip)?.transcript?.id === t.id) this.#dropClip()
    return this.#keep(this.library.deleteAll([], [t.id]))
  }

  /** All that was received before; the bookmarks and the transcripts only if they are to go too. */
  clearHistory(bookmarksToo, transcriptsToo) {
    const gone = this.library.messages.filter((m) => bookmarksToo || !this.isBookmarked(m)).map((m) => m.id)
    if (!this.clip?.within?.transcript && (gone.includes(this.clip?.message?.id) || gone.some((id) => this.clip?.messages?.has(id)))) this.closeClip()
    for (const id of gone) this.pending.delete(id)
    if (transcriptsToo && (this.clip?.within ?? this.clip)?.transcript) this.#dropClip()
    return this.#keep(this.library.deleteAll(gone, transcriptsToo ? this.library.transcripts.map((t) => t.id) : []))
  }

  clearCopy() {
    const t = this.transcript
    this.transcript = t.open ? { ...t, messages: t.messages.slice(-1) } : EMPTY
    this.onchange()
  }

  /** {pcm, from}: as much of it as there is, and when that begins; or null. */
  #read(from, to) {
    const ask = ++this.#count
    return new Promise((yes) => { this.#asks.set(ask, yes); this.#worker.postMessage({ type: 'read', ask, from, to }) })
  }

  /** Of a message, all of it if there is no word; or null. */
  async sound(message, word = null) {
    const from = beganAt(word ?? message.words[0], message.telemetry.wpm) - BEFORE
    const to = (word ?? message.words.at(-1)).to + BEFORE
    const m = this.library.get(message.id)
    const own = await this.library.sound(message.id).catch(() => null)
    if (own) {
      const at = (t) => Math.max(0, Math.min(own.length, Math.trunc((t - m.audioFrom) * RATE)))
      if (at(to) > at(from)) return own.slice(at(from), at(to))
    }
    return message.run === this.#run ? (await this.#read(from, to))?.pcm ?? null : null
  }

  /** In the recording that was opened, a whole message is played there; a word gets a clip of its own. */
  async replayMessage(message, word = null) {
    const { file } = this
    if (file && this.#inFile(message)) {
      if (word) {
        const clip = wordClipOf(file, message, word)
        if (!clip) return
        this.player.stop()
        this.clip = clip
        this.onchange()
        return this.#play()
      }
      const at = (t) => Math.max(0, Math.min(file.sound.seconds, t - file.tape.offset))
      if (this.clip !== file) { this.player.stop(); this.clip = file }
      return this.#play(at(beganAt(message.words[0], message.telemetry.wpm) - BEFORE), at(message.words.at(-1).to + BEFORE))
    }
    const pcm = await this.sound(message, word)
    if (!pcm) return this.#say(GONE)
    this.player.stop()
    const words = word ? [word.text] : message.words.map((w) => w.text)
    const keying = keyingOf(pcm, words, { hz: message.pitch ?? message.telemetry.hz, wpm: message.telemetry.wpm })
    this.clip = { message, word, sound: soundOf(pcm, RATE, 1 / 32768), title: word?.text ?? textOf(message), keying }
    this.onchange()
    await this.#play()
  }

  /** Whether the selected word hits have contiguous playable audio. */
  canPlaySelection(hits) {
    if (!hits?.length) return false
    const { transcript } = hits[0]
    if (transcript) return hits.every((h) => h.transcript === transcript) && hits.at(-1).word.to > transcript.audioFrom
    if (hits.some((h) => h.transcript)) return false
    if (hits.every((h) => h.message.id === hits[0].message.id)) return this.hasSound(hits[0].message)
    const messages = []
    for (const { message } of hits) if (messages.at(-1)?.id !== message.id) messages.push(message)
    for (let i = 1; i < messages.length; i++) if (messages[i].words[0].from < messages[i - 1].words[0].from) return false
    return (!!this.file && messages.every((m) => this.#inFile(m))) || messages.every((m) => m.run === this.#run)
  }

  /** Slices and plays just the selected words (or sub-word characters) in the player. */
  async replaySelection(hits) {
    if (!this.canPlaySelection(hits)) return
    const first = hits[0]
    const last = hits.at(-1)
    if (first.transcript) {
      const { transcript } = first
      let container = this.clip?.within?.transcript === transcript ? this.clip.within
        : this.clip?.transcript === transcript ? this.clip : null
      if (!container) {
        const pcm = await this.library.transcriptSound(transcript.id).catch(() => null)
        if (!pcm) return this.#say('The sound of this transcript is gone')
        const sound = soundOf(pcm, RATE, 1 / 32768)
        container = { transcript, sound, tape: new Tape((from, to) => samplesOf(sound, from, to), transcript.audioFrom) }
      }
      const clip = selectionClipOf(container, hits)
      if (!clip) return this.#say('The sound of this transcript is gone')
      this.player.stop()
      this.clip = clip
      this.onchange()
      return this.#play()
    }
    const messages = []
    for (const { message } of hits) if (messages.at(-1)?.id !== message.id) messages.push(message)
    if (this.file && messages.every((m) => this.#inFile(m))) {
      const clip = selectionClipOf(this.file, hits)
      if (!clip) return
      this.player.stop()
      this.clip = clip
      this.onchange()
      return this.#play()
    }
    let from = beganAt(first.word, first.message.telemetry.wpm) - BEFORE
    let to = last.word.to + BEFORE
    let raw = null
    if (messages.length === 1) {
      const m = this.library.get(first.message.id)
      const own = await this.library.sound(first.message.id).catch(() => null)
      if (own && m) {
        const at = (t) => Math.max(0, Math.min(own.length, Math.trunc((t - m.audioFrom) * RATE)))
        const s0 = at(from), s1 = at(to)
        if (s1 > s0) raw = { pcm: own.slice(s0, s1), from: m.audioFrom + s0 / RATE }
      }
    }
    if (!raw && messages.every((m) => m.run === this.#run)) raw = await this.#read(from, to)
    if (!raw?.pcm?.length) return this.#say(GONE)

    const sliceRaw = (f, t) => {
      const s0 = Math.max(0, Math.min(raw.pcm.length, Math.round((f - raw.from) * RATE)))
      const s1 = Math.max(s0, Math.min(raw.pcm.length, Math.round((t - raw.from) * RATE)))
      return s1 > s0 ? { pcm: raw.pcm.subarray(s0, s1), from: raw.from + s0 / RATE } : null
    }
    const firstStart = first.startCol ?? 0
    const firstEnd = first.endCol ?? first.word.text.length
    const lastStart = last.startCol ?? 0
    const lastEnd = last.endCol ?? last.word.text.length
    const trimFirst = firstStart > 0
    const trimLast = lastEnd < last.word.text.length
    if (first === last && (trimFirst || trimLast)) {
      ({ from, to } = trimWordBounds(raw.pcm, raw.from, first.word, { startCol: firstStart, endCol: firstEnd }, { hz: first.message.pitch ?? first.message.telemetry.hz, wpm: first.message.telemetry.wpm }, trimFirst, trimLast))
    } else {
      if (trimFirst) {
        const w = sliceRaw(beganAt(first.word, first.message.telemetry.wpm) - BEFORE, first.word.to + BEFORE)
        if (w) from = trimWordBounds(w.pcm, w.from, first.word, { startCol: firstStart, endCol: firstEnd }, { hz: first.message.pitch ?? first.message.telemetry.hz, wpm: first.message.telemetry.wpm }, true, false).from
      }
      if (trimLast) {
        const w = sliceRaw(beganAt(last.word, last.message.telemetry.wpm) - BEFORE, last.word.to + BEFORE)
        if (w) to = trimWordBounds(w.pcm, w.from, last.word, { startCol: lastStart, endCol: lastEnd }, { hz: last.message.pitch ?? last.message.telemetry.hz, wpm: last.message.telemetry.wpm }, false, true).to
      }
    }
    const trimmed = (trimFirst || trimLast) ? sliceRaw(from, to) : raw
    const pcm = trimmed?.pcm?.length ? trimmed.pcm : raw.pcm
    this.player.stop()
    const wordsText = hits.map((h) => h.text ?? h.word.text.slice(h.startCol ?? 0, h.endCol ?? h.word.text.length))
    const title = wordsText.join(' ')
    const keying = keyingOf(pcm, wordsText, { hz: first.message.pitch ?? first.message.telemetry.hz, wpm: first.message.telemetry.wpm })
    const singleWholeWord = hits.length === 1 && !trimFirst && !trimLast ? first.word : null
    this.clip = { message: first.message, word: singleWholeWord, words: new Set(hits.map((h) => h.word)), messages: new Set(messages.map((m) => m.id)), sound: soundOf(pcm, RATE, 1 / 32768), title, keying }
    this.onchange()
    await this.#play()
  }

  /** What `word` of a letter on the waterfall says: that word. */
  replayWord(from) {
    const transcript = this.isReplayed ? (this.clip.within ?? this.clip).transcript : null
    const messages = this.isReplayed ? this.#copied : this.transcript.messages
    const message = messages.findLast((m) => m.words.some((w) => w.from === from))
    const word = message?.words.find((w) => w.from === from)
    if (word) return transcript ? this.replayTranscript(transcript, message, word) : this.replayMessage(message, word)
  }

  get isReplayed() { return !this.live && this.replayed && !!(this.clip?.within ?? this.clip)?.tape }

  /** The waterfall that is to be seen, with at least so many seconds of it: of what is received, or of what is played, where it is played. */
  look(seconds) {
    if (!this.isReplayed) return this.waterfall
    // a word of the recording is seen where it is in that
    const { within = this.clip, from: begins = 0 } = this.clip
    const { sound, tape } = within
    const at = begins + this.player.at
    this.replay.open(sound, (from, to) => samplesOf(sound, from, to))
    // and a little of what comes: a word is to have its color from its beginning
    this.replay.show(at, tape.parts(this.#copied, at - seconds, at + 1))
    return this.replay
  }

  /** Goes on where it is, or pauses. */
  async playClip() {
    if (this.player.playing) return this.player.pause()
    if (this.clip) return this.#play(this.player.at < this.clip.sound.seconds - 0.02 ? this.player.at : 0)
  }

  async #play(from = 0, to = this.clip.sound.seconds) {
    const { clip } = this
    if (!this.live && (clip.within ?? clip).tape) this.replayed = true
    const { sink, name, risk } = this.#output()
    if (risk && !this.#allowed.has(name)) {
      this.player.move(from)
      return this.#say(`Not played: ${risk}. If that is an adapter to a radio, playing would key it.${Player.canChoose ? ' Another output can be chosen in the settings.' : ''}`,
        'Play anyway', () => { this.#allowed.add(name); this.dismiss(); if (this.clip === clip) this.#play(from, to) })
    }
    try { await this.player.play(clip.sound, sink, from, to) } catch (e) { this.#say(`Could not play it: ${e.message}`) }
  }

  /** To there; silent until it is let go, and then it plays if it did before. */
  scrub(at) {
    if (!this.clip) return
    this.#resume ||= this.player.playing
    if (!this.live && (this.clip.within ?? this.clip).tape) this.replayed = true
    this.player.move(Math.max(0, Math.min(this.clip.sound.seconds, at)))
  }
  letGo() {
    if (this.#resume && this.player.at < this.clip?.sound.seconds - 0.02) this.playClip()
    this.#resume = false
  }

  /** After a word, what it came from is there again; after anything else, the recording that is open. */
  closeClip() {
    this.player.stop()
    this.#resume = false
    this.clip = !this.clip || this.clip === this.file ? null : this.clip.within ?? this.file
    this.onchange()
  }

  #dropClip() {
    this.player.stop()
    this.#resume = false
    this.clip = this.file
    this.onchange()
  }

  #inFile(m) {
    const { offset } = this.file?.tape ?? {}
    return offset != null && m.run === this.#run && m.words[0].from >= offset && m.words[0].from < offset + this.file.sound.seconds
  }

  /** What was copied of the transcript or the recording that is played, of this one also what is not on the screen any more. */
  get #copied() {
    const transcript = (this.clip?.within ?? this.clip)?.transcript
    if (transcript) return transcript.messages
    const { messages } = this.transcript
    const shown = new Set(messages.map((m) => m.id))
    return [...messages, ...this.library.messages.filter((m) => !shown.has(m.id))].filter((m) => this.#inFile(m))
  }

  /** The dits and dahs of the clip between these seconds of it: see Tape. */
  parts(from, to) {
    const { clip } = this
    return clip.tape ? clip.tape.parts(this.#copied, from, to) : [{ at: 0, lane: clip.message.lane ?? 0, keying: clip.keying }]
  }

  /** How long a dit of the clip is, about, in seconds. */
  get dit() {
    const { clip } = this
    if (!clip.tape) return clip.keying.dit
    return clip.dit ??= (({ telemetry } = {}) => telemetry && 1.2 / telemetry.wpm)(this.#copied.find((m) => m.telemetry.wpm)) ?? null
  }

  /** What is played, or was chosen for it: {message, word}, or null. In a recording or a transcript, that which is heard now. */
  get played() {
    const { clip, player } = this
    if (!clip?.tape) return clip
    if (!player.playing && !player.at) return null
    const t = player.at + clip.tape.offset
    const message = this.#copied.find((m) => beganAt(m.words[0], m.telemetry.wpm) <= t && m.words.at(-1).to >= t)
    return message ? { message, word: message.words.findLast((w) => beganAt(w, message.telemetry.wpm) <= t) } : null
  }

  /**
   * Where a replay would go. An adapter to a radio, such as a Digirig, transmits what is played to it. The Android app
   * can keep off it; a page can only look at what the browser tells, and ask.
   */
  #output() {
    const chosen = Player.canChoose ? this.settings.output : ''
    const there = chosen && this.outputs.find((d) => d.deviceId === chosen)
    const sink = there ? chosen : ''
    const out = there || this.outputs.find((d) => d.deviceId === 'default')
    if (out?.label) {
      const same = out.groupId && out.groupId === this.#receiving?.group
      const risk = same ? `the sound would go to “${out.label}”, which is also what it listens to` : ADAPTER.test(out.label) ? `the sound would go to “${out.label}”` : null
      return { sink, name: out.label, risk }
    }
    const adapter = [...this.outputs, ...this.inputs].find((d) => ADAPTER.test(d.label))
    return { sink, name: '', risk: adapter ? `“${adapter.label}” is plugged in, and the browser does not tell where the sound would go` : null }
  }
}
