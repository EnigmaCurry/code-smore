// What was received, as messages and words. The same as Transcript.kt of the Android app.

const CALL = /^(?:[A-Z0-9]{1,3}\/)?(?:[A-Z]{1,2}|[0-9][A-Z]|[A-Z][0-9])[0-9]{1,2}[A-Z]{1,4}(?:\/[A-Z0-9]{1,4})?$/
export const isCall = (text) => CALL.test(text)

const MAX = 200
const APART = 30        // Hz; one station wanders by less than ten
/** Words of their own, though they are often keyed close to the next. */
const SIGNS = new Set(['<BK>', '<KN>', '<SK>', '<AS>', '+', '=', 'R~'])
const SLOW = 13         // when the speed is not known: rather too much sound than too little
const USUAL = 20        // the same, for where a character is on the waterfall

const CODE = {
  A: '.-', B: '-...', C: '-.-.', D: '-..', E: '.', F: '..-.', G: '--.', H: '....', I: '..', J: '.---', K: '-.-', L: '.-..', M: '--',
  N: '-.', O: '---', P: '.--.', Q: '--.-', R: '.-.', S: '...', T: '-', U: '..-', V: '...-', W: '.--', X: '-..-', Y: '-.--', Z: '--..',
  1: '.----', 2: '..---', 3: '...--', 4: '....-', 5: '.....', 6: '-....', 7: '--...', 8: '---..', 9: '----.', 0: '-----',
}

/** Of the prosigns and the signs, which are timed as before. */
const MORE = {
  '<BK>': '-...-.-', '<KN>': '-.--.', '<SK>': '...-.-', '<AS>': '.-...', '+': '.-.-.', '=': '-...-',
  '.': '.-.-.-', ',': '--..--', '?': '..--..', '/': '-..-.', '-': '-....-',
}
/** Its dits and dahs, or null if they are not known. */
export const codeOf = (token) => CODE[token] ?? MORE[token] ?? null

/** How long this character or prosign takes to key, about. */
export function keyingSeconds(token, wpm) {
  if (token === 'R~') return 3          // the dah of a proper Roger is as long as the operator likes
  let units = 0
  for (const c of token.replace(/^[<>]+|[<>]+$/g, '')) for (const e of CODE[c] ?? '--..--') units += e === '-' ? 4 : 2
  return units * 1.2 / Math.max(wpm, 5)
}

/**
 * When this character or prosign was on the air, about, in the seconds of its token's time: {from, to}. The decoder hears
 * a character only as its first element ends, and says that time; of a prosign, and only of that, it says the beginning.
 */
export function keyed({ text, at }, wpm) {
  wpm ??= USUAL
  const unit = 1.2 / Math.max(wpm, 5)
  const dit = CODE[text] ? CODE[text][0] === '.' : '.?+'.includes(text)
  const from = text.startsWith('<') || text === 'R~' ? at : at - (dit ? 0.75 : 2.8) * unit
  return { from, to: from + keyingSeconds(text, wpm) - unit }
}

/** When the keying of a word began, about: its `from` is what the decoder says of its first character. */
export const beganAt = ({ text, from }, wpm) => keyed({ text: text.match(/^(?:<[^>]*>|R~|.)/u)?.[0] ?? '', at: from }, wpm).from

/** Expands a character range in a word so any partially-selected multi-character token (`<SK>`, `R~`) is whole. */
export function expandTokenSpan(text, startCol, endCol) {
  let start = Math.max(0, Math.min(text.length, startCol))
  let end = Math.max(start, Math.min(text.length, endCol))
  if (start >= end) return { startCol: start, endCol: end, text: '' }
  for (const { 0: tok, index } of text.matchAll(/<[^>]*>|R~/gu)) {
    const tokEnd = index + tok.length
    if (start < tokEnd && end > index) {
      start = Math.min(start, index)
      end = Math.max(end, tokEnd)
    }
  }
  return { startCol: start, endCol: end, text: text.slice(start, end) }
}

/** What the decoder says, for the screen: tokens are {text, at, hz}. */
export function parseCopy(json) {
  const c = JSON.parse(json)
  const round = (v, by = 1) => v == null ? null : Math.round(v * by)
  return {
    tokens: c.tokens.map(([text, at, hz]) => ({ text, at, hz })),
    guess: c.guess, guesses: (c.guesses ?? []).map(([text, at, hz]) => ({ text, at, hz })), marks: c.marks ?? [], down: c.down ?? null, pitch: c.pitch, end: c.end, signal: c.signal, level: c.level,
    telemetry: { wpm: c.wpm, snr: round(c.snr), hz: round(c.hz), rst: c.rst, confidence: round(c.confidence, 100) },
  }
}

const apart = (a, b) => a != null && b != null && Math.abs(a - b) > APART

/** That of the last station with this pitch; of a new one, not that of the station before it. */
function laneOf(messages, hz) {
  const last = messages.at(-1)
  if (!last) return 0
  return apart(hz, last.pitch) ? 1 - last.lane : last.lane
}

export const textOf = (message) => message.words.map((w) => w.text).join(' ')

/**
 * Never changed, only replaced: the last message is open while more of it may come, and guess is what may come next.
 * A message is {id, run, words: [{text, from, to}], telemetry, pitch, lane}. Its id is when it began, in milliseconds
 * since 1970; run says in which run of the app; the times of its words, in seconds, are those of the recording.
 */
export const EMPTY = Object.freeze({ messages: [], open: false, spaced: false, guess: '', guessLane: 0 })

/** Is the guess of the last message? Else it is of the other station, or there is no open message. */
export const guessGoesOn = (t) => t.open && t.guessLane === t.messages.at(-1).lane

/** Only what stays as it is, without the guess. */
export const certain = (t) => ({ ...t, guess: '', guessLane: t.messages.at(-1)?.lane ?? 0 })

/**
 * offset: where in the recording the decoder's time begins, in seconds; epoch: when that was; after: ids up to this one are taken.
 * A new message begins where the pitch changes: then the other station is sending.
 */
export function add(transcript, copy, { offset, epoch, run, after = 0, file = null }) {
  let { messages, open, spaced } = transcript
  copy.tokens.forEach((token, i) => {
    if (token.text.trim() === '') { spaced = true; return }
    const from = offset + token.at
    const to = from + keyingSeconds(token.text, copy.telemetry.wpm ?? SLOW)
    const hz = token.hz ?? null
    const last = messages.at(-1)
    let other = false
    if (open && apart(hz, last.pitch)) {
      // a single character of another pitch, with the old one after it, is a crackle and not a station
      const next = copy.tokens.slice(i + 1).find((t) => t.hz != null)
      other = !next || apart(next.hz, last.pitch)
    }
    const word = { text: token.text, from, to }
    if (!open || other) {
      const id = Math.max(epoch + Math.trunc(token.at * 1000), (last?.id ?? 0) + 1, after + 1)
      const message = { id, run, words: [word], telemetry: {}, pitch: hz, lane: laneOf(messages, hz) }
      if (file) Object.assign(message, { file, fileAt: Math.max(0, token.at) })
      messages = [...messages, message].slice(-MAX)
      open = true
    } else {
      const end = last.words.at(-1)
      const words = spaced || SIGNS.has(token.text) || SIGNS.has(end.text)
        ? [...last.words, word]
        : [...last.words.slice(0, -1), { ...end, text: end.text + token.text, to }]
      const pitch = last.pitch == null || hz == null || apart(hz, last.pitch) ? last.pitch ?? hz : last.pitch * 0.9 + hz * 0.1
      messages = [...messages.slice(0, -1), { ...last, words, pitch }]
    }
    spaced = false
  })
  const known = Object.entries(copy.telemetry).filter(([, v]) => v != null)
  if (open && known.length) {
    const last = messages.at(-1)
    if (known.some(([k, v]) => last.telemetry[k] !== v)) {
      messages = [...messages.slice(0, -1), { ...last, telemetry: { ...last.telemetry, ...Object.fromEntries(known) } }]
    }
  }
  return { messages, open: open && !copy.end, spaced: spaced && !copy.end, guess: copy.end ? '' : copy.guess, guessLane: laneOf(messages, copy.pitch) }
}
