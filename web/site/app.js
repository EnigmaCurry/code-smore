// The page: draws what session has, and hands on what the user does.
import { COLUMNS, HIGH, LOW } from './decoder.js'
import { Picker } from './picker.js'
import { Player, waveformOf } from './player.js'
import { FecrQuiz, MORSE_MAP, wpmToDotMs } from './quiz.js'
import { wav } from './recording.js'
import { CwSender } from './send.js'
import { DISPLAY, FILE, Session, SIM } from './session.js'
import { adaptTheme, isTheme, normalizeTheme, random, scheme, USUAL_DARK, USUAL_LIGHT } from './theme.js'
import { certain, expandTokenSpan, guessGoesOn, isCall, textOf } from './transcript.js'
import { HEIGHT, KEPT, ROW } from './waterfall.js'

const $ = (id) => document.getElementById(id)
const LINES = {
  mic: 'M12,3a3,3 0,0 1,3 3v5a3,3 0,0 1,-6 0v-5a3,3 0,0 1,3 -3zM5.5,11a6.5,6.5 0,0 0,13 0M12,17.5V21M9,21h6',
  speaker: 'M4,9.5v5h3.5l5,4.5V5l-5,4.5zM16,9a4.2,4.2 0,0 1,0 6M18.6,6.4a8,8 0,0 1,0 11.2',
  muted: 'M4,9.5v5h3.5l5,4.5V5l-5,4.5zM16,9.5l5,5M21,9.5l-5,5',
  noise: 'M3,12h2l2,-5l2.5,10l2.5,-11.5l2.5,13l2.5,-9.5l2,3h2',
  noNoise: 'M3,12h2l2,-5l2.5,10l2.5,-11.5l2.5,13l2.5,-9.5l2,3h2M4,4L20,20',
  copy: 'M9,3h10a2,2 0,0 1,2 2v10a2,2 0,0 1,-2 2h-10a2,2 0,0 1,-2 -2v-10a2,2 0,0 1,2 -2zM7,7H5a2,2 0,0 0,-2 2v10a2,2 0,0 0,2 2h10a2,2 0,0 0,2 -2v-2',
  bookmark: 'M6,3h12v18l-6,-5l-6,5z',
  transcript: 'M6,3h8l5,5v13h-13zM14,3v5h5M9,12h7M9,16h7',
  close: 'M6,6L18,18M18,6L6,18',
  clock: 'M12,3a9,9 0,1 1,-0.01 0zM12,7v5l3.5,2',
  delete: 'M4,7h16M9,7V4h6v3M6,7l1,14h10l1,-14M10,11v6M14,11v6',
  save: 'M12,3v12M7,10.5l5,5l5,-5M4,20h16',
  file: 'M6,3h8l5,5v13h-13zM14,3v5h5',
  receive: 'M8.5,21L12,11L15.5,21M9.8,17.5h4.4M12,11a1.6,1.6 0,1 0,-0.01 0M8.5,12.5a4.8,4.8 0,0 1,0 -6.5M15.5,6a4.8,4.8 0,0 1,0 6.5M5.8,15a8.5,8.5 0,0 1,0 -11.5M18.2,3.5a8.5,8.5 0,0 1,0 11.5',
  wide: 'M3,7.5h18v9H3zM9,7.5v9',
  tall: 'M7.5,3h9v18h-9zM7.5,9h9',
  minimize: 'M5,18h14',
  send: 'M21,3L10,14M21,3l-7,18l-4,-7l-7,-4z',
  quiz: 'M13,2L4,14h7l-1,8l9,-12h-7z',
  info: 'M12,3a9,9 0,1 1,-0.01 0zM12,11v5M12,7.5h.01',
  back: 'M15,6l-6,6l6,6',
  settings: 'M12,8.8a3.2,3.2 0,1 1,-0.01 0zM10.3,2.8h3.4l0.6,2.6l1.9,1.1l2.6,-0.8l1.7,3l-2,1.8v2.2l2,1.8l-1.7,3l-2.6,-0.8l-1.9,1.1l-0.6,2.6h-3.4l-0.6,-2.6l-1.9,-1.1l-2.6,0.8l-1.7,-3l2,-1.8v-2.2l-2,-1.8l1.7,-3l2.6,0.8l1.9,-1.1z',
}
const SOLID = { bookmarked: LINES.bookmark, play: 'M8,5v14l11,-7z', pause: 'M7,5h3.5v14h-3.5zM13.5,5h3.5v14h-3.5z' }

function icon(name) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg')
  const path = document.createElementNS(svg.namespaceURI, 'path')
  svg.setAttribute('viewBox', '0 0 24 24')
  svg.setAttribute('aria-hidden', 'true')
  path.setAttribute('d', SOLID[name] ?? LINES[name])
  const how = SOLID[name] ? { fill: 'currentColor' } : { fill: 'none', stroke: 'currentColor', 'stroke-width': 1.7, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }
  for (const [k, v] of Object.entries(how)) path.setAttribute(k, v)
  svg.append(path)
  return svg
}

/** An element; what is falsy among the children is left out. */
function el(tag, props = {}, ...children) {
  const { label, ...rest } = props
  const e = Object.assign(document.createElement(tag), rest)
  if (label) { e.setAttribute('aria-label', label); e.title = label }
  e.append(...children.flat().filter(Boolean))
  return e
}

/** Only when it is another than last time. */
const shown = new WeakMap()
function put(element, key, draw) {
  if (shown.get(element) === key) return
  shown.set(element, key)
  draw(element)
}
const say = (id, text) => put($(id), text, (e) => { e.textContent = text })
const setIcon = (e, name) => put(e, name, () => e.replaceChildren(icon(name)))

for (const e of document.querySelectorAll('[data-icon]')) setIcon(e, e.dataset.icon)

const session = new Session()
const two = (n) => String(Math.floor(n)).padStart(2, '0')
const length = (s) => `${two(s / 3600)}:${two(s / 60 % 60)}:${two(s % 60)}`
const CLOCK = new Intl.DateTimeFormat('en-GB', { timeStyle: 'medium' })
const DAY = new Intl.DateTimeFormat('en-GB', { weekday: 'short', day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit', second: '2-digit' })
/** In a file, where in it. */
const when = (m, format = CLOCK) => m.file ? length(m.fileAt) : format.format(m.id)
const place = (hz) => `${(hz - LOW) / (HIGH - LOW) * 100}%`

// -- receiving --

function toggle() {
  if (session.live || session.opening) session.stop()
  else if (session.source === FILE) $('file').click()
  else session.start()
}
$('toggle').onclick = toggle
$('begin').onclick = toggle
$('open-file').onclick = () => $('file').click()

$('source').onchange = () => {
  const source = $('source').value
  if (source === FILE) { $('file').click(); draw(); return }
  const again = session.live && session.source !== FILE
  session.choose(source)
  if (again) session.start()
}
$('sim-preset').onchange = () => session.set('simPreset', $('sim-preset').value)
$('sim-sound').onclick = () => session.set('simSound', !session.settings.simSound)
$('sim-noise').onclick = () => session.set('simNoise', !session.settings.simNoise)
$('file').onchange = () => {
  const [file] = $('file').files
  $('file').value = ''
  if (file) session.open(file)
}
addEventListener('dragover', (e) => { e.preventDefault(); document.body.classList.add('drop') })
addEventListener('dragleave', (e) => { if (!e.relatedTarget) document.body.classList.remove('drop') })
addEventListener('drop', (e) => {
  e.preventDefault()
  document.body.classList.remove('drop')
  if (e.dataTransfer.files[0]) {
    if (tab === 'quiz' || tab === 'send') setTab('receive')
    session.open(e.dataTransfer.files[0])
  }
})

function drawSource() {
  const special = [DISPLAY, FILE, SIM].includes(session.source)
  const names = session.inputs.map((d, i) => [d.deviceId, d.label || `Microphone ${i + 1}`])
  // without permission yet, they have no names
  if (!names.length) names.push([special ? '' : session.source, 'Microphone'])
  // one that is not plugged in now
  else if (!special && !names.some(([id]) => id === session.source)) names.unshift([session.source, session.source ? 'Not plugged in' : 'Usual microphone'])
  if (Session.canDisplay) names.push([DISPLAY, 'Sound of a tab or the system'])
  names.push([FILE, 'A recording…'])
  names.push([SIM, 'Simulated band'])
  put($('source'), JSON.stringify(names), (e) => e.replaceChildren(...names.map(([value, text]) => el('option', { value, textContent: text }))))
  $('source').value = session.source
  setIcon($('source-icon'), { [DISPLAY]: 'speaker', [FILE]: 'file', [SIM]: 'receive' }[session.source] ?? 'mic')
  const sim = session.source === SIM
  $('sim-preset').hidden = !sim
  $('sim-sound').hidden = !sim
  $('sim-noise').hidden = !sim
  if (sim) {
    $('sim-preset').value = session.settings.simPreset
    const sound = !!session.settings.simSound
    const label = sound ? 'Mute the simulated band' : 'Hear the simulated band'
    $('sim-sound').setAttribute('aria-pressed', sound)
    $('sim-sound').classList.toggle('muted', !sound)
    $('sim-sound').setAttribute('aria-label', label)
    $('sim-sound').title = label
    setIcon($('sim-sound'), sound ? 'speaker' : 'muted')
    const noise = !!session.settings.simNoise
    const noiseLabel = noise ? 'Disable the noise floor' : 'Enable the noise floor'
    $('sim-noise').setAttribute('aria-pressed', noise)
    $('sim-noise').classList.toggle('muted', !noise)
    $('sim-noise').setAttribute('aria-label', noiseLabel)
    $('sim-noise').title = noiseLabel
    setIcon($('sim-noise'), noise ? 'noise' : 'noNoise')
  }
  put($('toggle'), `${session.live}${session.starting}${!!session.opening}`, (e) => {
    const { opening } = session
    e.classList.toggle('on', session.live && !opening)
    e.replaceChildren(...opening ? [icon('close'), 'CANCEL'] : session.live ? [el('i'), 'LIVE'] : [icon('play'), 'START'])
    e.setAttribute('aria-label', opening ? 'Cancel opening the recording' : session.live ? 'Live: stop receiving' : 'Start receiving')
    e.disabled = session.starting && !opening
    $('begin').disabled = $('open-file').disabled = session.starting
  })
  $('live').hidden = !session.live
  $('level').style.width = `${Math.max(0, Math.min(1, (session.level + 70) / 70)) * 100}%`
  $('level').classList.toggle('loud', session.level > -6)
  if (session.live) say('time', session.progress == null ? length((performance.now() - session.started) / 1000) : `${Math.round(session.progress * 100)}%`)
}
setInterval(() => { if (session.live) changed() }, 500)

// -- the waterfall --

const picture = $('picture')
picture.width = COLUMNS
picture.height = HEIGHT
const paint = picture.getContext('2d')
const image = paint.createImageData(COLUMNS, HEIGHT)
const pointer = el('b')
let seen = session.waterfall    // or that of what is played
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim()
const MONO = css('--mono')
const COLOR = {}                // for what is drawn on a canvas

const modeOf = () => session.settings.mode === 'light' ? 'light' : 'dark'
let activeRole = 1
let colors = USUAL_DARK
const picker = new Picker($('color-picker'))

/** The colors that are chosen, or else those of style.css. */
function drawTheme() {
  const mode = modeOf()
  const theme = isTheme(session.settings.theme) ? normalizeTheme(session.settings.theme, mode) : null
  put(document.documentElement, `${mode}|${theme}`, (root) => {
    root.dataset.mode = mode
    const chosen = theme ?? (mode === 'light' ? USUAL_LIGHT : null)
    const { css: its, stops } = chosen ? scheme(chosen, mode) : {}
    root.removeAttribute('style')
    for (const [name, color] of Object.entries(its ?? {})) root.style.setProperty(name, color)
    for (const w of [session.waterfall, session.replay]) w.recolor(stops)
    Object.assign(COLOR, { call: css('--call'), lanes: [css('--copy'), css('--other')], deep: css('--deep'), dim: css('--dim') })
    document.querySelector('meta[name=theme-color]').content = css('--back')
  })
  colors = theme ?? (mode === 'light' ? USUAL_LIGHT : USUAL_DARK)
  for (const e of document.querySelectorAll('button[data-mode]')) e.setAttribute('aria-pressed', e.dataset.mode === mode)
  for (const e of document.querySelectorAll('.swatch')) {
    const role = Number(e.dataset.role)
    e.setAttribute('aria-pressed', role === activeRole)
    e.querySelector('i').style.backgroundColor = colors[role]
  }
  picker.show(colors[activeRole])
  $('theme-reset').disabled = !theme
}
for (const e of document.querySelectorAll('button[data-mode]')) e.onclick = () => {
  const mode = modeOf()
  const next = e.dataset.mode
  if (next === mode) return
  if (isTheme(session.settings.theme)) session.set('theme', adaptTheme(normalizeTheme(session.settings.theme, mode), next))
  session.set('mode', next)
}
for (const e of document.querySelectorAll('.swatch')) e.onclick = () => { activeRole = Number(e.dataset.role); drawTheme() }
picker.onpick = (color) => session.set('theme', colors.with(activeRole, color))
$('theme-random').onclick = () => session.set('theme', random(modeOf()))
$('theme-reset').onclick = () => session.set('theme', null)

const BESIDE = 25               // Hz from the pitch of a signal to the edge of what is seen of it
for (let hz = LOW; hz <= HIGH; hz += 100) {
  const label = el('span', { textContent: hz === HIGH ? 'Hz' : hz })
  label.style.left = place(hz)
  $('scale').append(label)
}
for (let hz = LOW; hz <= HIGH; hz += 100) {
  const tick = el('i')
  tick.style.left = place(hz)
  $('scale').append(tick)
}
$('scale').append(pointer)

const DRAG_THRESHOLD_PX = 4
const hzAt = (surface, clientX) => {
  const box = surface.getBoundingClientRect()
  if (!(box.width > 0)) return 600
  return Math.max(LOW, Math.min(HIGH, LOW + (clientX - box.left) / box.width * (HIGH - LOW)))
}

function bindWaterfallLock(surface) {
  let active = false
  surface.onpointerdown = (e) => {
    if (active || e.button) return
    if (e.target === $('unlock') || e.target?.closest?.('#unlock')) return
    active = true
    const pointerId = e.pointerId
    const startX = e.clientX
    const wasLocked = session.lock != null
    let dragged = false
    let cancelled = false

    const finish = () => {
      if (!active) return
      active = false
      surface.onpointermove = surface.onpointerup = surface.onpointercancel = surface.onlostpointercapture = null
      $('waterfall').classList.remove('dragging')
      $('scale').classList.remove('dragging')
      if (surface.hasPointerCapture?.(pointerId)) {
        try { surface.releasePointerCapture?.(pointerId) } catch { /* already released */ }
      }
    }

    try { surface.setPointerCapture?.(pointerId) } catch { /* synthetic or ended */ }
    surface.onpointermove = (p) => {
      if (p.pointerId !== pointerId) return
      if (!dragged && Math.abs(p.clientX - startX) >= DRAG_THRESHOLD_PX) {
        dragged = true
        if (wasLocked) {
          $('waterfall').classList.add('dragging')
          $('scale').classList.add('dragging')
        }
      }
      if (dragged && wasLocked) session.setLock(hzAt(surface, p.clientX))
    }
    surface.onpointerup = (p) => {
      if (p.pointerId !== pointerId) return
      finish()
      if (!cancelled && !dragged) {
        session.setLock(wasLocked ? null : seen.nearest(hzAt(surface, p.clientX)))
      }
      if (!cancelled) $('waterfall').focus?.({ preventScroll: true })
    }
    surface.onpointercancel = (p) => {
      if (p.pointerId !== pointerId) return
      cancelled = true
      finish()
    }
    surface.onlostpointercapture = (p) => {
      if (p.pointerId !== pointerId) return
      finish()
    }
  }
}
bindWaterfallLock($('waterfall'))
bindWaterfallLock($('scale'))
$('unlock').onclick = (e) => { e.stopPropagation(); session.setLock(null) }
$('waterfall').onkeydown = (e) => {
  const step = { ArrowLeft: -10, ArrowRight: 10 }[e.key]
  if (step) session.setLock(Math.max(LOW, Math.min(HIGH, (session.lock ?? session.telemetry.hz ?? 600) + step)))
  else if (e.key === 'Escape') session.setLock(null)
  else return
  e.preventDefault()
}

const VIEWS = {
  tall: { icon: 'tall', text: 'Tall', label: 'Waterfall: vertical — switch to horizontal' },
  wide: { icon: 'wide', text: 'Wide', label: 'Waterfall: horizontal — hide waterfall' },
  off: { icon: 'minimize', text: 'Off', label: 'Waterfall: hidden — show vertical waterfall' },
}
$('waterfall-view').onclick = () => {
  const { settings } = session
  const cur = settings.minimized ? 'off' : settings.view === 'wide' ? 'wide' : 'tall'
  if (cur === 'tall') {
    session.set('minimized', false)
    session.set('view', 'wide')
  } else if (cur === 'wide') {
    session.set('minimized', true)
  } else {
    session.set('view', 'tall')
    session.set('minimized', false)
  }
  drawView()
}

function drawView() {
  const { settings } = session
  if (settings.view !== 'wide' && settings.view !== 'tall') settings.view = 'tall'
  const view = settings.minimized ? 'off' : settings.view
  const meta = VIEWS[view]
  $('scale').hidden = $('waterfall').hidden = view !== 'wide'
  $('tall').hidden = view !== 'tall'
  document.body.dataset.view = view
  document.body.classList.toggle('rising', settings.rising)
  const btn = $('waterfall-view')
  btn.hidden = false
  btn.classList.toggle('off', view === 'off')
  btn.setAttribute('aria-label', meta.label)
  btn.title = meta.label
  setIcon($('waterfall-icon'), meta.icon)
  say('waterfall-label', meta.text)
  if (view === 'wide') drawWaterfall()
  if (view === 'tall') drawTall()
}

function drawWaterfall() {
  seen = session.look(HEIGHT * ROW)
  seen.whole(new Uint32Array(image.data.buffer))
  paint.putImageData(image, 0, 0)
  drawLetters()
  const { lock } = session
  const hz = lock ?? (session.isReplayed ? seen.marks.findLast((m) => m.from <= seen.rows && m.to > seen.rows - 1 / ROW)?.hz : session.signal ? session.telemetry.hz : null)
  pointer.hidden = hz == null
  if (hz != null) pointer.style.left = place(hz)
  $('scale').classList.toggle('locked', lock != null)
  $('waterfall').classList.toggle('locked', lock != null)
  $('hint').hidden = lock != null || !session.live
  $('band').hidden = $('unlock').hidden = lock == null
  $('waterfall').setAttribute('aria-valuenow', Math.round(hz ?? 600))
  $('waterfall').setAttribute('aria-valuetext', lock == null ? 'not locked' : `${Math.round(lock)} hertz`)
  if (lock == null) return
  const { width } = session.settings
  $('band').style.left = place(lock - width / 2)
  $('band').style.width = `${width / (HIGH - LOW) * 100}%`
  say('unlock', `${Math.round(lock)} Hz  ×`)
  const right = lock < (LOW + HIGH) / 2
  $('unlock').style.left = right ? `calc(${place(lock + width / 2)} + 6px)` : ''
  $('unlock').style.right = right ? '' : `calc(${100 - (lock - width / 2 - LOW) / (HIGH - LOW) * 100}% + 6px)`
}

/** How far down this is, which is so far from the newest. */
const upright = (y, high) => session.settings.rising ? high - y : y

/** By their key, the words that these letters make. */
function wordsOf(letters) {
  const words = new Map()
  for (const l of letters) words.set(l.word, (words.get(l.word) ?? '') + l.text)
  return words
}
const colorOf = (l, words) => l.call ?? isCall(words.get(l.word)) ? COLOR.call : COLOR.lanes[l.lane]

/** Each character level with its keying, one step further to the side than the one before it, so that a word can be read. */
function drawLetters() {
  const c = $('letters')
  c.hidden = !session.settings.letters
  $('waterfall').classList.toggle('lettered', !c.hidden)
  if (c.hidden) return
  const [wide, high] = [c.clientWidth, c.clientHeight]
  const [w, h] = [wide, high].map((v) => Math.round(v * devicePixelRatio))
  if (c.width !== w || c.height !== h) { c.width = w; c.height = h }
  const g = c.getContext('2d')
  g.setTransform(devicePixelRatio, 0, 0, devicePixelRatio, 0, 0)
  g.clearRect(0, 0, wide, high)
  g.font = `bold 13px ${MONO}`
  g.textBaseline = 'middle'
  g.lineJoin = 'round'
  const step = g.measureText('0').width + 1
  const waterfall = seen
  const words = wordsOf(waterfall.letters)
  const places = []
  const panels = new Map()      // of each word, dark, so that its letters can be read over a strong signal
  for (const l of waterfall.letters) {
    if (waterfall.y(l.to) > HEIGHT) continue
    const word = words.get(l.word)
    const left = l.hz > LOW + (HIGH - LOW) * 0.75         // no room to the right of it
    const side = left ? -1 : 1
    const x = (l.hz - LOW + side * BESIDE) / (HIGH - LOW) * wide + side * 4
    const [top, bottom] = [l.to, l.from].map((row) => upright(waterfall.y(row) / HEIGHT * high, high)).sort((a, b) => a - b)
    const y = (top + bottom) / 2
    const at = left ? x - 6 - (word.length - l.column) * step : x + 6 + l.column * step
    places.push({ l, x, at, y, top, bottom })
    const across = word.length * step + 12
    const p = panels.get(l.word) ?? { x: left ? x - across : x, across, top: Infinity, bottom: -Infinity }
    panels.set(l.word, { ...p, top: Math.min(p.top, top, y - 9), bottom: Math.max(p.bottom, bottom, y + 9) })
  }
  g.globalAlpha = 0.65
  g.fillStyle = COLOR.deep
  for (const p of panels.values()) g.fillRect(p.x, p.top, p.across, p.bottom - p.top)
  for (const { l, x, at, y, top, bottom } of places) {
    g.globalAlpha = l.maybe ? 0.55 : 1
    g.fillStyle = colorOf(l, words)
    g.fillRect(x - 1, top, 2, Math.max(2, bottom - top))
    g.strokeStyle = `${COLOR.deep}d9`
    g.lineWidth = 4
    g.strokeText(l.text, at, y)
    g.fillText(l.text, at, y)
  }
}

// -- the tall one: only the signal that is copied, with its dits and dahs --

const SPEED = 48                // px a second: a dit at 20 WPM is 3; with the zoom, up to twice that
const strip = document.createElement('canvas')
const calm = matchMedia('(prefers-reduced-motion: reduce)')
let shownRow = 0                // what is on top; it goes evenly, though the rows come a few at a time
let shownAt = 0
let tallLetters = []            // {y, word}, for a tap

const heardHz = () => session.lock ?? seen.down?.hz ?? seen.marks.findLast((m) => m.from <= seen.rows + 2)?.hz ?? session.telemetry.hz ?? null

$('pitch').onclick = () => session.setLock(session.lock == null ? heardHz() : null)
$('keying').onclick = (e) => {
  const at = tallLetters.reduce((best, l) => Math.abs(l.y - e.offsetY) < Math.abs((best?.y ?? Infinity) - e.offsetY) ? l : best, null)
  if (at && Math.abs(at.y - e.offsetY) < 20) session.replayWord(at.word)
}

/** As wide as it may be is up to the page: what it is then is the zoom. */
const usualWidth = () => parseFloat(getComputedStyle($('tall')).getPropertyValue('--base'))
const zoomOf = () => Math.max(1, Math.min(2, $('tall').offsetWidth / usualWidth()))
function setZoom(zoom, keep = true) {
  session.settings.zoom = Math.max(1, Math.min(2, zoom))
  $('tall').style.setProperty('--zoom', session.settings.zoom)
  if (keep) session.set('zoom', zoomOf()); else changed()
}
$('widen').onpointerdown = (e) => {
  if (e.button) return
  e.preventDefault()
  const handle = $('widen')
  const [from, was, usual] = [e.clientX, $('tall').offsetWidth, usualWidth()]
  // on a narrow page it is at the right edge, and its left side is dragged
  const way = matchMedia('(min-width: 1000px)').matches ? 1 : -1
  let moved = false
  handle.setPointerCapture(e.pointerId)
  handle.classList.add('on')
  handle.onpointermove = (m) => { moved = true; setZoom((was + way * (m.clientX - from)) / usual, false) }
  handle.onlostpointercapture = () => {
    handle.onpointermove = handle.onlostpointercapture = null
    handle.classList.remove('on')
    if (moved) setZoom(session.settings.zoom)
  }
}
$('widen').ondblclick = () => setZoom(1)
$('widen').onkeydown = (e) => {
  const zoom = { ArrowLeft: zoomOf() - 0.1, ArrowRight: zoomOf() + 0.1, Home: 1, End: 2 }[e.key]
  if (zoom == null) return
  setZoom(zoom)
  e.preventDefault()
}

function drawTall() {
  const { lock, settings } = session
  $('tall').style.setProperty('--zoom', settings.zoom)
  const zoom = zoomOf()
  $('widen').setAttribute('aria-valuenow', Math.round(zoom * 100))
  const c = $('keying')
  const [wide, high] = [c.clientWidth, c.clientHeight]
  const px = SPEED * zoom * ROW   // to a row
  const waterfall = seen = session.look(Math.min(KEPT, high / px + 6) * ROW)
  const hz = heardHz()
  $('pitch').disabled = hz == null
  $('pitch').classList.toggle('on', lock != null)
  say('pitch', lock != null ? `${Math.round(lock)} Hz ×` : hz != null ? `Lock ${Math.round(hz)}` : '– Hz')
  $('pitch').title = lock != null ? 'Let go of this pitch' : 'Lock on to this pitch'

  if (!wide || !high) return
  const [w, h] = [wide, high].map((v) => Math.round(v * devicePixelRatio))
  if (c.width !== w || c.height !== h) { c.width = w; c.height = h }

  const now = performance.now()
  const moving = session.live && session.progress == null && !calm.matches
  const { rows } = waterfall
  const passed = (now - shownAt) / 1000 / ROW
  shownAt = now
  if (session.isReplayed) shownRow = calm.matches ? rows : waterfall.position
  else shownRow = moving ? Math.max(rows - 5, Math.min(rows, shownRow + passed * (1 + (rows - 2 - shownRow) * 0.1))) : rows
  const yOf = (row) => upright((shownRow + 0.5 - row) * px, high)
  /** From top to bottom, whichever of them is newer. */
  const span = ({ from, to }) => [yOf(from), yOf(to)].sort((a, b) => a - b)

  // each row is around the pitch of the mark that is nearest: two stations are both in the middle
  const marks = waterfall.down ? [...waterfall.marks, waterfall.down] : waterfall.marks
  let i = marks.length - 1
  const hzOf = (row) => {
    if (lock != null && !session.isReplayed) return lock
    while (i > 0 && row < (marks[i].from + marks[i - 1].to) / 2) i--
    return marks[i]?.hz ?? hz ?? 600
  }
  const across = Math.round(settings.width / ((HIGH - LOW) / (COLUMNS - 1)) / 2) * 2 + 1
  const count = Math.min(KEPT, Math.ceil(high / px) + 6)
  if (strip.width !== across || strip.height !== count) { strip.width = across; strip.height = count }
  const s = strip.getContext('2d')
  const picture = s.createImageData(across, count)
  waterfall.around(new Uint32Array(picture.data.buffer), across, hzOf)
  s.putImageData(picture, 0, 0)

  const g = c.getContext('2d')
  g.setTransform(devicePixelRatio, 0, 0, devicePixelRatio, 0, 0)
  g.globalAlpha = 1
  g.clearRect(0, 0, wide, high)
  const lane = Math.min(72 * zoom, wide * 0.42)          // of the signal; the letters are beside it
  g.globalAlpha = 0.5
  g.save()
  g.translate(0, yOf(rows + 0.5))
  if (settings.rising) g.scale(1, -1)
  g.drawImage(strip, 0, 0, lane, count * px)
  g.restore()

  // darker behind the marks, so that the gaps between them are seen
  g.globalAlpha = 0.7
  g.fillStyle = COLOR.deep
  const thick = 18 * zoom
  g.fillRect((lane - thick) / 2, 0, thick, high)

  const words = wordsOf(waterfall.letters)
  for (const m of marks) {
    const [top, bottom] = span(m)
    if (top > high || bottom < 0) continue
    g.globalAlpha = (m.letter ? m.letter.maybe ? 0.6 : 1 : 0.65) * (0.45 + 0.55 * m.strength)
    g.fillStyle = m.letter ? colorOf(m.letter, words) : COLOR.dim
    g.fillRect((lane - thick) / 2, top, thick, Math.max(1.5, bottom - top))
  }

  tallLetters = []
  if (settings.letters) {
    g.font = `bold ${Math.round(10 + 5 * zoom)}px ${MONO}`
    g.textBaseline = 'middle'
    const step = g.measureText('0').width
    const room = Math.max(1, Math.floor((wide - lane - 12) / step))
    for (const l of waterfall.letters) {
      const [top, bottom] = span(l)
      const y = (top + bottom) / 2
      if (y > high + 10 || y < -10) continue
      g.globalAlpha = l.maybe ? 0.55 : 1
      g.fillStyle = colorOf(l, words)
      g.fillRect(lane + 3, top, 2, Math.max(2, bottom - top))
      g.fillText(l.text, lane + 9 + l.column % room * step, y)
      tallLetters.push({ y, word: l.word })
    }
  }
  if (moving) changed()
}

function drawTelemetry() {
  const { wpm, snr, rst, confidence } = session.telemetry
  $('telemetry').classList.toggle('quiet', !session.signal)
  say('wpm', wpm == null ? '–' : `${wpm} WPM`)
  say('snr', snr == null ? '–' : `${snr < 0 ? '−' : '+'}${Math.abs(snr)} dB`)
  say('rst', rst ?? '–')
  say('confidence', confidence == null ? '–' : `${confidence}%`)
}

// -- the copy --

const wordInfo = new WeakMap()  // span.word -> {message, word, transcript}

/** Tap one to hear it: play does that, if there is sound. guess: what may come next, dim, if this message is still being received. */
function words(m, { guess = null, spaced = false, cursor = false, sound = session.hasSound(m), play = (w) => session.replayMessage(m, w), transcript = null } = {}) {
  // the guess may go on with the last word, or begin a new one
  const joined = guess == null || spaced || guess.startsWith(' ') ? '' : guess.split(' ', 1)[0]
  const rest = guess?.slice(joined.length).trim() ?? ''
  const interactive = (w) => ({
    tabIndex: 0,
    onclick: (e) => {
      if ((e.detail > 0 && Math.hypot(e.clientX - downX, e.clientY - downY) > 5) || globalThis.getSelection?.()?.isCollapsed === false) return
      play(w)
    },
    onkeydown: (e) => {
      if (!e.ctrlKey && !e.metaKey && !e.altKey && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); play(w) }
    },
  })
  return el('div', { className: 'words' },
    m.words.flatMap((w, i) => {
      const last = i === m.words.length - 1
      const e = el('span', { className: 'word', ...(sound ? interactive(w) : {}) }, w.text, last && joined && el('span', { className: 'maybe', textContent: joined }))
      if (sound) e.setAttribute('role', 'button')
      e.classList.toggle('call', isCall(w.text))
      e.classList.toggle('chosen', hasPlayedWord(m, w))
      e.classList.toggle('cursor', cursor && last && !rest)
      wordInfo.set(e, { message: m, word: w, transcript })
      return i ? [' ', e] : [e]
    }),
    m.words.length && rest && ' ',
    rest && el('span', { className: `word${cursor ? ' cursor' : ''}` }, el('span', { className: 'maybe', textContent: rest })))
}

const drawn = new Map()         // id: {e, key}

/** Makes the children of `list` those of `items`, and draws only those with another key. make gets what it made before, and may change that. */
function drawList(list, items, before, key, make) {
  const ids = new Set(items.map((m) => m.id))
  for (const [id, d] of before) if (!ids.has(id)) { d.e.remove(); before.delete(id) }
  let next = list.firstElementChild
  for (const m of items) {
    const k = key(m)
    const was = before.get(m.id)
    if (was?.message === m && was.key === k) { if (was.e === next) next = next.nextElementSibling; else list.insertBefore(was.e, next); continue }
    const e = make(m, was?.e)
    if (was?.e === e) { if (e === next) next = next.nextElementSibling; else list.insertBefore(e, next) } else if (was) { if (was.e === next) next = next.nextElementSibling; was.e.replaceWith(e) } else list.insertBefore(e, next)
    before.set(m.id, { e, message: m, key: k })
  }
}
let played = null               // as session has it, for this drawing
const hasPlayedWord = (m, w) => played?.words
  ? played.words.has(w) || (played.messages?.has(m.id) && [...played.words].some((pw) => pw.from === w.from && pw.text === w.text))
  : played?.message.id === m.id && played.word?.from === w.from
const chosenIn = (m) => played?.words
  ? (played.messages && !played.messages.has(m.id) ? '' : m.words.filter((w) => hasPlayedWord(m, w)).map((w) => w.from).join(','))
  : played?.message.id === m.id ? played.word?.from ?? 'all' : ''

let follow = true
$('transcript').onscroll = () => { const e = $('transcript'); follow = e.scrollHeight - e.scrollTop - e.clientHeight < 40 }

const hzOf = (m) => m.pitch == null ? '' : `${Math.round(m.pitch)} Hz`
const message = (m, text, button = null) => el('div', { className: `message lane${m.lane}` },
  el('div', { className: 'when' }, el('span', { textContent: when(m) }), el('span', { className: 'hz', textContent: hzOf(m) }), button), text)

function drawCopy() {
  const t = session.settings.guess ? session.transcript : certain(session.transcript)
  const { messages } = t
  const last = messages.at(-1)
  const goesOn = guessGoesOn(t)
  const guess = !goesOn && t.guess.trim()
  const lanes = messages.some((m) => m.lane) || !!guess && t.guessLane !== 0
  $('transcript').classList.toggle('lanes', lanes)
  $('transcript').style.setProperty('--size', `${session.settings.size}px`)
  drawList($('messages'), messages, drawn,
    (m) => `${chosenIn(m)}|${session.isBookmarked(m)}|${t.open && m === last ? `${goesOn}${t.spaced}${t.guess}` : ''}`,
    (m, was) => {
      const text = words(m, t.open && m === last ? { guess: goesOn ? t.guess : '', spaced: t.spaced, cursor: goesOn } : {})
      const e = was ?? message(m, text, el('button', { className: 'icon mark' }))
      // the button stays the same one: a click on it is not lost when more of the message comes in meanwhile
      if (was) e.lastElementChild.replaceWith(text)
      e.querySelector('.hz').textContent = hzOf(m)
      const mark = e.querySelector('.mark')
      const on = session.isBookmarked(m)
      mark.onclick = () => session.toggleBookmark(m)
      mark.classList.toggle('on', on)
      mark.setAttribute('aria-pressed', on)
      mark.setAttribute('aria-label', 'Bookmark')
      mark.title = on ? 'Remove the bookmark' : 'Bookmark this transmission, with its sound'
      setIcon(mark, on ? 'bookmarked' : 'bookmark')
      return e
    })
  $('guess').hidden = !guess
  put($('guess'), `${guess}${t.guessLane}`, (e) => {
    e.className = `cursor lane${t.guessLane}`
    e.replaceChildren(el('span', { className: 'maybe', textContent: guess }))
  })
  $('empty').hidden = !!last || !!guess
  $('begin').hidden = session.live
  $('open-file').hidden = session.live || session.source === FILE        // the other one does it then
  const display = session.source === DISPLAY
  say('advice', session.starting ? 'One moment…'
    : session.live ? (display && session.level < -95 ? 'No sound yet. Play something there.' : 'Listening…')
      : display ? 'Copy what another tab plays, such as a web receiver, or the whole computer. The browser asks what to share: turn on “Also share audio”. Only the sound is used.'
        : session.source === FILE ? 'Choose a recording of morse code, or drop one here.'
          : session.source === SIM ? 'Press START to simulate a live CW band on your device.'
            : 'Hold the device near a radio, or plug in a sound adapter. Or drop a recording here.')
  $('begin').textContent = session.source === FILE ? 'Choose a recording' : 'Start receiving'
  $('clear').hidden = !last
  $('clear').disabled = !!session.opening
  $('copy').disabled = !last
  const saved = session.isSaved
  $('save-transcript').disabled = !last || session.saving
  $('save-transcript').classList.toggle('on', saved)
  $('save-transcript').title = session.saving ? 'Saving the transcript…' : saved ? 'The transcript is saved: see the history' : 'Save the whole transcript, with its sound'
  $('save-transcript').setAttribute('aria-label', $('save-transcript').title)
  if (session.player.playing && session.file && (session.clip?.within ?? session.clip) === session.file) {
    // along with what is heard
    if (played) put($('transcript'), chosenIn(played.message), (e) => e.querySelector('.chosen')?.scrollIntoView({ block: 'nearest' }))
  } else if (follow) $('transcript').scrollTop = $('transcript').scrollHeight
}

$('clear').onclick = () => session.clearCopy()
$('save-transcript').onclick = () => { if (!session.isSaved) session.saveTranscript() }
$('copy').onclick = () => copyText(session.transcript.messages)

function copyText(messages) {
  const lanes = messages.some((m) => m.lane)
  navigator.clipboard?.writeText(messages.map((m) => `${when(m)}${lanes && m.pitch != null ? `  ${Math.round(m.pitch)} Hz` : ''}  ${textOf(m)}`).join('\n'))
}

// -- what is played --

const minutes = (s) => length(s).replace(/^00:/, '')

function drawPlayer() {
  const { clip, player } = session
  $('player').hidden = !clip || (tab === 'quiz' && quiz.active) || (tab === 'send' && sender.active)
  if (!clip) return
  const { at, playing } = player
  const { seconds } = clip.sound
  setIcon($('play'), playing ? 'pause' : 'play')
  $('play').setAttribute('aria-label', playing ? 'Pause' : 'Play')
  say('title', clip.transcript ? nameOf(clip.transcript) : clip.title)
  say('seconds', seconds < 60 ? `${at.toFixed(1)} / ${seconds.toFixed(1)} s` : `${minutes(at)} / ${minutes(seconds)}`)
  const seek = $('seek')
  seek.max = seconds
  if (Math.abs(seek.value - at) > 0.01) seek.value = at
  seek.style.setProperty('--done', `${at / seconds * 100}%`)
  seek.setAttribute('aria-valuetext', `${Math.round(at)} of ${Math.round(seconds)} seconds`)
  drawCode()
}

const DIT = 6                   // px, at least: a clip that is then too long for its place goes by
const WIDEST = 14               // px, at most
let tape = { px: 1, left: 0, still: true }      // as it was drawn

/** Its dits and dahs with their letters, or its full-clip waveform; what is played now is lit. Gray: not copied. */
function drawCode() {
  const { playing, at } = session.player
  const c = $('code')
  const [wide, high] = [c.clientWidth, c.clientHeight]
  const { seconds } = session.clip.sound
  if (!wide || !high || !(seconds > 0)) return
  const [w, h] = [wide, high].map((v) => Math.round(v * devicePixelRatio))
  if (c.width !== w || c.height !== h) { c.width = w; c.height = h }
  const g = c.getContext('2d')
  g.setTransform(devicePixelRatio, 0, 0, devicePixelRatio, 0, 0)
  g.globalAlpha = 1
  g.clearRect(0, 0, wide, high)
  const fresh = !playing && !at
  if (!session.settings.dits) {
    drawWaveform(g, wide, high, seconds, at, fresh)
    if (playing) changed()
    return
  }
  const dit = session.dit ?? 0.06
  const px = Math.min(WIDEST / dit, Math.max(DIT / dit, wide / seconds))       // to a second
  // if it is too long, the middle is what is played now; or it goes page by page, if things are not to move
  const goes = seconds * px > wide
  const left = !goes ? 0 : calm.matches ? Math.floor(at * px / wide) * wide : at * px - wide / 2
  tape = { px, left, still: !goes || calm.matches }
  const x = (t) => t * px - left
  const color = (letter, lane) => !letter ? COLOR.dim : letter.call ? COLOR.call : COLOR.lanes[lane]
  const bar = (from, to, top, tall) => { g.beginPath(); g.roundRect(from, top, Math.max(2, to - from), tall, Math.min(3, Math.max(2, to - from) / 2)); g.fill() }

  g.font = `bold 13px ${MONO}`
  g.textAlign = 'center'
  g.textBaseline = 'alphabetic'
  // where there is sound
  g.globalAlpha = 1
  g.fillStyle = css('--line')
  g.fillRect(Math.max(0, x(0)), 11.5, Math.min(wide, x(seconds)) - Math.max(0, x(0)), 1)
  for (const { at: begins, lane, keying } of session.parts(left / px, (left + wide) / px)) {
    const here = at - begins
    const on = (t) => x(begins + t)
    for (const m of keying.marks) {
      const [from, to] = [on(m.from), on(m.to)]
      if (to < 0 || from > wide) continue
      g.fillStyle = color(m.letter, lane)
      g.globalAlpha = fresh || m.to <= here ? 1 : 0.35
      bar(from, to, 5, 14)
      // lit as far as it was heard
      if (!fresh && m.from <= here && here < m.to) { g.globalAlpha = 1; bar(from, x(at), 2, 20) }
    }
    for (const l of keying.letters) {
      const middle = (on(l.from) + on(l.to)) / 2
      if (middle < -30 || middle > wide + 30) continue
      const now = !fresh && l.from <= here && here < l.to
      g.globalAlpha = fresh || l.from <= here ? 1 : 0.35
      g.fillStyle = now ? css('--text') : color(l, lane)
      g.fillText(l.text, middle, 37)
    }
  }
  if (!fresh || goes) {
    g.globalAlpha = 0.8
    g.fillStyle = css('--text')
    g.fillRect(x(at) - 0.5, 0, 1, 24)
  }
  if (playing) changed()
}

/** Symmetric amplitude waveform fitted edge-to-edge across the whole clip. */
function drawWaveform(g, wide, high, seconds, at, fresh) {
  const px = wide / seconds
  tape = { px, left: 0, still: true }
  const mid = high / 2
  const maxHalf = Math.max(1, mid - 2)
  const bars = Math.max(1, Math.floor(wide / 3))
  const step = wide / bars
  const barWidth = Math.max(1, step - 1)
  const pad = (step - barWidth) / 2
  const atX = at * px

  g.globalAlpha = 1
  g.fillStyle = css('--line')
  g.fillRect(0, mid - 0.5, wide, 1)

  const peaks = waveformOf(session.clip.sound, bars)
  g.fillStyle = COLOR.lanes[session.clip.message?.lane ?? 0] ?? COLOR.lanes[0]
  for (let i = 0; i < peaks.length; i++) {
    const half = peaks[i] * maxHalf
    if (half < 0.5) continue
    g.globalAlpha = fresh || (i + 0.5) * step <= atX ? 1 : 0.35
    g.fillRect(i * step + pad, mid - half, barWidth, half * 2)
  }
  if (!fresh) {
    g.globalAlpha = 0.8
    g.fillStyle = css('--text')
    g.fillRect(atX - 0.5, 0, 1, high)
  }
}
$('play').onclick = () => {
  if (!session.player.playing) {
    quiz.stop({ showResults: true })
    sender.stop()
  }
  session.playClip()
}
$('seek').oninput = () => session.scrub(Number($('seek').value))
$('seek').onkeydown = (e) => {
  const { seconds } = session.clip.sound
  const step = Math.min(1, seconds / 20)
  const by = { ArrowLeft: -step, ArrowDown: -step, ArrowRight: step, ArrowUp: step, PageDown: -10 * step, PageUp: 10 * step }[e.key]
  if (!by) return
  e.preventDefault()
  session.scrub(session.player.at + by)
  session.letGo()
}
// not each of them comes in every browser
for (const e of ['change', 'pointerup', 'pointercancel']) $('seek').addEventListener(e, () => session.letGo())
// a tap goes there; a tape that goes by is pulled, a still one is followed
$('code').onpointerdown = (e) => {
  if (e.button) return
  e.preventDefault()
  const c = $('code')
  const { px, left, still } = tape
  const was = session.player.at
  const there = (p) => (left + p.clientX - c.getBoundingClientRect().left) / px
  let moved = still
  c.setPointerCapture(e.pointerId)
  if (still) session.scrub(there(e))
  c.onpointermove = (p) => {
    moved ||= Math.abs(p.clientX - e.clientX) > 3
    if (moved) session.scrub(still ? there(p) : was - (p.clientX - e.clientX) / px)
  }
  c.onpointerup = (p) => { if (!moved) session.scrub(there(p)) }
  c.onlostpointercapture = () => { c.onpointermove = c.onpointerup = c.onlostpointercapture = null; session.letGo() }
}
$('close-clip').onclick = () => session.closeClip()

// -- history --

let kind = 'bookmarks'
const KINDS = ['bookmarks', 'transcripts', 'all']
for (const id of KINDS) $(id).onclick = () => { kind = id; draw() }
const iconButton = (name, label, onclick, more = '') => el('button', { className: `icon ${more}`, label, onclick }, icon(name))
/** Asks first. */
function askToDelete(text, act) {
  deleting = act
  $('delete-text').textContent = text
  $('delete').showModal()
}
const past = new Map()
const nothing = el('p')
let deleting = null

function drawHistory() {
  for (const id of KINDS) $(id).setAttribute('aria-pressed', kind === id)
  $('clear-history').disabled = !session.library.messages.length && !session.library.transcripts.length
  $('past').hidden = kind === 'transcripts'
  $('saved').hidden = kind !== 'transcripts'
  if (kind === 'transcripts') return drawTranscripts()
  const onlyBookmarks = kind === 'bookmarks'
  const messages = onlyBookmarks ? session.library.messages.filter((m) => m.audio) : session.library.messages
  nothing.textContent = messages.length ? '' : onlyBookmarks ? 'No bookmarks yet. A bookmark keeps the sound of a transmission, to practice with.' : 'Nothing received yet.'
  drawList($('past'), messages, past, chosenIn, (m) => {
    const t = m.telemetry
    const hz = m.pitch ?? t.hz
    const about = [hz != null && `${Math.round(hz)} Hz`, t.wpm != null && `${t.wpm} WPM`, t.rst && `RST ${t.rst}`].filter(Boolean).join('  ')
    return el('article', { className: `old${m.lane ? ' second' : ''}` },
      el('div', {},
        el('div', { className: 'about dim' }, el('p', { textContent: m.file ? `${m.file}, ${when(m)}` : when(m, DAY) }), el('p', { textContent: about })),
        session.hasSound(m) && [
          iconButton('play', 'Play all of it', () => session.replayMessage(m), 'play'),
          m.audio && iconButton('save', 'Save the sound as a file', async () => save('cw', m.id, await session.library.sound(m.id))),
          iconButton(m.audio ? 'bookmarked' : 'bookmark', m.audio ? 'Remove the bookmark' : 'Bookmark', () => session.toggleBookmark(m), m.audio ? 'on' : ''),
        ],
        iconButton('delete', 'Delete', () => askToDelete(textOf(m).slice(0, 200) + (m.audio ? '\n\nIts recording is deleted too.' : ''), () => session.delete(m)))),
      words(m))
  })
  if (messages.length) nothing.remove(); else $('past').append(nothing)
}
$('delete-yes').onclick = () => { deleting?.(); $('delete').close() }

const count = (n, what) => `${n} ${what}${n === 1 ? '' : 's'}`

const kept = new Map()
const inside = new WeakMap()    // of the element of a transcript, what is drawn in it
const noTranscripts = el('p', { textContent: 'No transcripts yet. The button above the live copy saves all of it, with the sound from its beginning to its end.' })

/** The file it is of, or when it began. */
function nameOf({ messages }) {
  const { file } = messages[0]
  return file && messages.every((m) => m.file === file) ? file : DAY.format(messages[0].id)
}

function drawTranscripts() {
  const { transcripts } = session.library
  drawList($('saved'), transcripts, kept, () => '', (t, was) => {
    const { messages } = t
    const details = el('details', { open: !!was?.querySelector('details').open, ontoggle: changed },
      el('summary', { textContent: textOf(messages[0]) }),
      el('div', { className: messages.some((m) => m.lane) ? 'lanes' : '' }))
    const e = el('article', { className: 'old' },
      el('div', {},
        el('div', { className: 'about dim' }, el('p', { textContent: nameOf(t) }), el('p', { textContent: `${count(messages.length, 'transmission')}  ${minutes(t.seconds)}` })),
        iconButton('play', 'Play all of it', () => session.replayTranscript(t), 'play'),
        iconButton('copy', 'Copy the text', () => copyText(messages)),
        iconButton('save', 'Save the sound as a file', async () => save('cw-transcript', t.id, await session.library.transcriptSound(t.id))),
        iconButton('delete', 'Delete', () => askToDelete(`The transcript of ${nameOf(t)}, with ${count(messages.length, 'transmission')}.\n\nIts recording is deleted too.`, () => session.deleteTranscript(t)))),
      details)
    inside.set(e, new Map())
    return e
  })
  for (const t of transcripts) {
    const { e } = kept.get(t.id)
    const [details, list] = [e.querySelector('details'), e.querySelector('details > div')]
    if (!details.open) continue
    drawList(list, t.messages, inside.get(e), chosenIn, (m) => message(m, words(m, { sound: m.words.at(-1).to > t.audioFrom, play: (w) => session.replayTranscript(t, m, w), transcript: t })))
    // along with what is heard
    if (session.player.playing && (session.clip?.within ?? session.clip)?.transcript === t && played) put(list, chosenIn(played.message), () => list.querySelector('.chosen')?.scrollIntoView({ block: 'nearest' }))
  }
  if (transcripts.length) noTranscripts.remove(); else $('saved').append(noTranscripts)
}

$('clear-history').onclick = () => {
  const { messages, transcripts } = session.library
  const marked = messages.filter((m) => session.isBookmarked(m)).length
  const others = messages.length - marked
  $('clear-text').textContent = others ? `This deletes ${count(others, 'transmission')} from this browser, for good.` : `There are only ${[marked && 'bookmarks', transcripts.length && 'transcripts'].filter(Boolean).join(' and ')}.`
  $('clear-marked-row').hidden = !marked
  $('clear-marked-text').textContent = `Also delete ${count(marked, 'bookmark')}, with the sound`
  $('clear-transcripts-row').hidden = !transcripts.length
  $('clear-transcripts-text').textContent = `Also delete ${count(transcripts.length, 'transcript')}, with the sound`
  const boxes = [$('clear-marked'), $('clear-transcripts')]
  const look = () => { $('clear-yes').disabled = !others && !boxes.some((b) => b.checked) }
  for (const b of boxes) { b.checked = false; b.onchange = look }       // never by accident
  look()
  $('clear-all').showModal()
}
$('clear-yes').onclick = () => { session.clearHistory($('clear-marked').checked, $('clear-transcripts').checked); $('clear-all').close() }

function save(name, id, pcm) {
  if (!pcm) return
  const href = URL.createObjectURL(wav(pcm))
  el('a', { href, download: `${name}-${new Date(id).toISOString().slice(0, 19).replaceAll(':', '')}.wav` }).click()
  setTimeout(() => URL.revokeObjectURL(href), 60_000)
}

// -- selection toolbar --

let selectionState = null
let selecting = false

function hideSelectionBar() {
  selectionState = null
  $('selection-bar').hidden = true
}

function selectionHits(range, scope) {
  const hits = []
  const sub = document.createRange()
  for (const span of scope.querySelectorAll('.word')) {
    if (span.closest('details:not([open])')) continue
    const info = wordInfo.get(span)
    const node = info && span.firstChild
    if (!node || node.nodeType !== 3) continue
    sub.selectNodeContents(node)
    if (range.compareBoundaryPoints(Range.START_TO_END, sub) <= 0) continue
    if (range.compareBoundaryPoints(Range.END_TO_START, sub) >= 0) continue
    if (range.compareBoundaryPoints(Range.START_TO_START, sub) > 0) sub.setStart(range.startContainer, range.startOffset)
    if (range.compareBoundaryPoints(Range.END_TO_END, sub) < 0) sub.setEnd(range.endContainer, range.endOffset)
    if (sub.startOffset >= sub.endOffset) continue
    const { startCol, endCol, text } = expandTokenSpan(info.word.text, sub.startOffset, sub.endOffset)
    if (text) hits.push({ ...info, startCol, endCol, text })
  }
  return hits
}

function updateSelectionBar() {
  if (selecting) return
  const sel = globalThis.getSelection?.()
  if (!sel || sel.isCollapsed || !sel.rangeCount) return hideSelectionBar()
  const text = sel.toString()
  if (!text.trim()) return hideSelectionBar()
  const range = sel.getRangeAt(0)
  const ancestor = range.commonAncestorContainer
  const elNode = ancestor.nodeType === 1 ? ancestor : ancestor.parentElement
  const scope = elNode?.closest('#messages, #past, #saved')
    ?? (elNode === $('transcript') && $('messages').childElementCount && range.intersectsNode($('messages')) ? $('messages') : null)
  if (!scope) return hideSelectionBar()
  const scroller = scope.closest('#transcript, #past, #saved')
  const box = scroller.getBoundingClientRect()
  const rect = range.getBoundingClientRect()
  if (!(box.width > 0 && box.height > 0) || !(rect.width > 0 || rect.height > 0)) return hideSelectionBar()
  const visTop = Math.max(rect.top, box.top, 0)
  const visBottom = Math.min(rect.bottom, box.bottom, innerHeight)
  const visLeft = Math.max(rect.left, box.left, 0)
  const visRight = Math.min(rect.right, box.right, innerWidth)
  if (visBottom <= visTop || visRight <= visLeft) return hideSelectionBar()

  const hits = selectionHits(range, scope)
  const playable = session.canPlaySelection(hits)
  selectionState = { text, hits, playable }
  const bar = $('selection-bar')
  $('play-selection').disabled = !playable
  bar.hidden = false
  const { width, height } = bar.getBoundingClientRect()
  const left = Math.max(8, Math.min(innerWidth - width - 8, (visLeft + visRight) / 2 - width / 2))
  const top = visTop >= height + 16 ? visTop - height - 8 : Math.min(innerHeight - height - 8, visBottom + 8)
  bar.style.left = `${Math.round(left)}px`
  bar.style.top = `${Math.round(Math.max(8, top))}px`
}

$('selection-bar').onpointerdown = (e) => e.preventDefault()
$('selection-bar').onmousedown = (e) => e.preventDefault()
$('copy-selection').onclick = () => {
  if (!selectionState) return
  navigator.clipboard?.writeText(selectionState.text)?.catch?.(() => {})
  globalThis.getSelection?.()?.removeAllRanges()
  hideSelectionBar()
}
$('play-selection').onclick = () => {
  if (!selectionState?.playable) return
  const { hits } = selectionState
  globalThis.getSelection?.()?.removeAllRanges()
  hideSelectionBar()
  session.replaySelection(hits)
}

// -- settings, tabs and what went wrong --

for (const e of document.querySelectorAll('[data-close]')) e.onclick = () => e.closest('dialog').close()
// beside it, and not where something that was dragged in it is let go
let pressed = null
let downX = 0, downY = 0
addEventListener('pointerdown', (e) => {
  pressed = e.target; downX = e.clientX; downY = e.clientY
  if ((e.button === 0 || e.pointerType !== 'mouse') && !$('selection-bar').contains(e.target)) { selecting = true; hideSelectionBar() }
}, true)
addEventListener('pointerup', () => { if (selecting) { selecting = false; updateSelectionBar() } }, true)
addEventListener('pointercancel', () => { if (selecting) { selecting = false; updateSelectionBar() } }, true)
addEventListener('contextmenu', () => { selecting = false }, true)
addEventListener('blur', () => { selecting = false })
document.addEventListener('selectionchange', () => { if (!selecting) updateSelectionBar() })
addEventListener('keyup', () => updateSelectionBar())
for (const id of ['transcript', 'past', 'saved']) $(id).addEventListener('scroll', updateSelectionBar, { passive: true })
addEventListener('resize', updateSelectionBar)
for (const e of document.querySelectorAll('dialog')) e.addEventListener('click', (c) => { if (c.target === e && pressed === e) e.close() })
$('open-settings').onclick = () => $('settings').showModal()
$('send-settings').onclick = () => $('settings').showModal()
$('quiz-settings').onclick = () => $('settings').showModal()
for (const e of document.querySelectorAll('fieldset[data-setting] .chip')) e.onclick = () => session.set(e.closest('fieldset').dataset.setting, Number(e.value))
for (const e of document.querySelectorAll('input[data-setting]')) e.onchange = () => session.set(e.dataset.setting, e.checked)
$('output').onchange = () => {
  quiz.stop({ showResults: false })
  sender.stop()
  session.set('output', $('output').value)
}

function drawSettings() {
  for (const e of document.querySelectorAll('fieldset[data-setting] .chip')) e.setAttribute('aria-pressed', session.settings[e.closest('fieldset').dataset.setting] === Number(e.value))
  for (const e of document.querySelectorAll('input[data-setting]')) e.checked = session.settings[e.dataset.setting]
  $('output-row').hidden = !Player.canChoose
  const names = [['', 'The usual output'], ...session.outputs.filter((d) => d.deviceId !== 'default').map((d) => [d.deviceId, d.label || 'An output'])]
  put($('output'), JSON.stringify(names), (e) => e.replaceChildren(...names.map(([value, text]) => el('option', { value, textContent: text }))))
  $('output').value = session.settings.output
  if ($('output').selectedIndex < 0) $('output').value = ''
}

// -- FECR quiz --

const quiz = new FecrQuiz({
  prepareOutput: (retry) => session.prepareOutput(() => { if (tab === 'quiz') retry?.() }),
  onAudioActive: (active) => session.setQuizAudio(active),
})
quiz.onchange = () => changed()

for (const e of document.querySelectorAll('[data-quiz-preset]')) {
  e.onclick = () => {
    quiz.setPreset(e.dataset.quizPreset)
    $('quiz-chars').value = quiz.settings.characters
  }
}
$('quiz-chars').oninput = () => quiz.set('characters', $('quiz-chars').value)
$('quiz-chars').onchange = () => {
  quiz.set('characters', $('quiz-chars').value)
  $('quiz-chars').value = quiz.settings.characters
}

function bindQuizNumber(id, setting, min, max) {
  const input = $(id)
  input.oninput = () => {
    if (!input.value.trim()) return
    const n = Number(input.value)
    if (Number.isFinite(n) && n >= min && n <= max) quiz.set(setting, n)
  }
  input.onchange = () => {
    quiz.set(setting, input.value)
    input.value = String(quiz.settings[setting])
  }
}
bindQuizNumber('quiz-wpm', 'wpm', 5, 60)
bindQuizNumber('quiz-tone', 'toneHz', 300, 1200)
bindQuizNumber('quiz-trials', 'trials', 1, 200)
bindQuizNumber('quiz-baseline', 'baselineMs', 0, 2000)

$('quiz-randomize').onchange = () => quiz.set('randomize', $('quiz-randomize').checked)
$('quiz-show-text').onchange = () => quiz.set('showText', $('quiz-show-text').checked)

const openQuizInfo = () => {
  const dlg = $('quiz-info')
  dlg.showModal()
  dlg.scrollTop = 0
}
$('open-quiz-info').onclick = openQuizInfo
$('quiz-help').onclick = openQuizInfo

$('quiz-start').onclick = () => {
  document.activeElement?.blur?.()
  quiz.start({ calibration: false })
}
$('quiz-calibrate').onclick = () => {
  document.activeElement?.blur?.()
  quiz.start({ calibration: true })
}
$('quiz-stop').onclick = () => quiz.stop({ showResults: true })
$('quiz-again').onclick = () => quiz.start({ calibration: quiz.calibration })
$('quiz-change-settings').onclick = () => quiz.reset()
$('quiz-save-baseline').onclick = () => {
  if (quiz.results?.calibratedBaselineMs == null) return
  quiz.set('baselineMs', quiz.results.calibratedBaselineMs)
  quiz.reset()
}
$('quiz-use-baseline').onclick = () => {
  if (quiz.results?.calibratedBaselineMs == null) return
  quiz.set('baselineMs', quiz.results.calibratedBaselineMs)
  quiz.start({ calibration: false })
}
$('quiz-practice-missed').onclick = () => {
  const missed = quiz.results?.missedCharacters?.join('') ?? ''
  if (!missed) return
  quiz.set('characters', missed)
  quiz.start({ calibration: false, characters: missed })
}

addEventListener('keydown', (e) => {
  if (tab !== 'quiz' || !quiz.active) return
  if (e.repeat || e.ctrlKey || e.metaKey || e.altKey) return
  if (document.querySelector('dialog[open]')) return
  if (e.key === 'Escape') {
    e.preventDefault()
    quiz.stop({ showResults: true })
    return
  }
  if (e.key.length === 1 && Object.prototype.hasOwnProperty.call(MORSE_MAP, e.key.toUpperCase())) {
    e.preventDefault()
    quiz.submitAnswer(e.key)
  }
})

const formatMs = (ms) => ms == null ? '—' : `${Math.round(ms)} ms`

function drawQuiz() {
  const { settings, phase, calibration, results } = quiz
  const active = quiz.active
  $('quiz-setup').hidden = active || phase === 'results'
  $('quiz-active').hidden = !active
  $('quiz-results').hidden = phase !== 'results'

  // Setup controls
  const err = quiz.error
  $('quiz-error').hidden = !err
  say('quiz-error', err ?? '')
  for (const e of document.querySelectorAll('[data-quiz-preset]')) {
    e.setAttribute('aria-pressed', settings.preset === e.dataset.quizPreset)
  }
  if (document.activeElement !== $('quiz-chars')) $('quiz-chars').value = settings.characters
  say('quiz-char-count', `${settings.characters.length} character${settings.characters.length === 1 ? '' : 's'}`)
  if (document.activeElement !== $('quiz-wpm')) $('quiz-wpm').value = String(settings.wpm)
  const ditMs = wpmToDotMs(settings.wpm)
  say('quiz-dot-ms', `(${ditMs} ms dit)`)
  say('quiz-info-live-dit', `At your current ${settings.wpm} WPM setting, 1 dit is ${ditMs} ms (Excellent ≤ ${ditMs} ms, Good ≤ ${ditMs * 2} ms). At 30 WPM, 1 dit tightens to 40 ms; at 15 WPM, it relaxes to 80 ms.`)
  if (document.activeElement !== $('quiz-tone')) $('quiz-tone').value = String(settings.toneHz)
  if (document.activeElement !== $('quiz-trials')) $('quiz-trials').value = String(settings.trials)
  if (document.activeElement !== $('quiz-baseline')) $('quiz-baseline').value = String(settings.baselineMs)
  $('quiz-randomize').checked = settings.randomize
  $('quiz-show-text').checked = settings.showText

  // Active drill
  if (active) {
    const total = quiz.prompts.length
    const shownTrial = Math.min(total, quiz.trialIndex + 1)
    const badge = $('quiz-mode-badge')
    badge.classList.toggle('cal', calibration)
    say('quiz-mode-badge', calibration ? 'Baseline calibration' : 'Quiz')
    say('quiz-progress', phase === 'warmup' ? 'Warm-up' : `Trial ${shownTrial} of ${total}`)
    $('quiz-bar-fill').style.width = `${total > 0 ? (quiz.trialIndex / total) * 100 : 0}%`

    const promptEl = $('quiz-prompt')
    if (phase === 'warmup') {
      promptEl.hidden = false
      promptEl.className = 'quiz-prompt status'
      say('quiz-prompt', 'Initializing audio (VVV)')
      say('quiz-stage-hint', 'Listening check before the first trial.')
    } else if (calibration || settings.showText) {
      const showGlyph = Boolean(quiz.currentPrompt) && (calibration ? phase === 'awaiting' : (phase === 'awaiting' && quiz.hintVisible))
      promptEl.hidden = false
      promptEl.className = 'quiz-prompt'
      say('quiz-prompt', showGlyph ? quiz.currentPrompt : '')
      say('quiz-stage-hint', calibration
        ? 'Type the displayed character with your physical keyboard as fast as you can for the best reaction time (or tap below).'
        : 'Type the character you hear with your physical keyboard for the best reaction time (or tap below).')
    } else {
      promptEl.hidden = true
      promptEl.className = 'quiz-prompt'
      say('quiz-prompt', '')
      say('quiz-stage-hint', 'Listen, then type with your physical keyboard for the best reaction time (or tap below).')
    }

    const keys = [...quiz.charSet]
    put($('quiz-keypad'), quiz.charSet, (e) => {
      e.replaceChildren(...keys.map((ch) => el('button', {
        type: 'button',
        className: 'quiz-key',
        textContent: ch,
        label: `Answer ${ch}`,
        onclick: () => quiz.submitAnswer(ch),
      })))
    })
  }

  // Results
  if (phase === 'results' && results) {
    put($('quiz-results'), results, () => {
      const cal = results.calibration
      const gradeClass = cal ? 'quiz-grade cal' : (results.grade === 'D' || results.grade === 'F') ? 'quiz-grade low' : 'quiz-grade'
      $('quiz-callout').replaceChildren(
        el('div', { className: gradeClass, textContent: cal ? `${results.calibratedBaselineMs} ms` : results.grade }),
        el('div', { className: 'quiz-callout-text' },
          el('h2', { textContent: cal ? 'Baseline calibration complete' : 'Quiz complete' }),
          !cal && el('p', { className: 'quiz-speed', textContent: `Speed rating: ${results.speedScore}` }),
          el('p', { className: 'dim', textContent: cal
            ? `Your average typing/tap reaction latency was ${results.calibratedBaselineMs} ms across ${results.total} trial${results.total === 1 ? '' : 's'}.`
            : results.message }),
        ),
      )

      const metricItems = [
        ['Score', `${results.correct} / ${results.total} (${results.percentageCorrect.toFixed(0)}%)`],
        ['Avg reaction', formatMs(results.avgMs)],
        ['Std dev', formatMs(results.stdDevMs)],
        ['Avg correct', results.correct > 0 ? formatMs(results.avgCorrectMs) : '—'],
        ['Avg incorrect', results.incorrect > 0 ? formatMs(results.avgIncorrectMs) : '—'],
        cal ? ['Dit length', `${results.dotMs} ms`] : ['Baseline', `${results.baselineMs} ms`],
      ]
      $('quiz-metrics').replaceChildren(...metricItems.map(([k, v]) => el('div', {}, el('dt', { textContent: k }), el('dd', { textContent: v }))))

      const scaleEl = $('quiz-scale')
      scaleEl.hidden = cal
      if (!cal) {
        const dit = results.dotMs
        const item = (badge, desc, cls = '') => el('span', { className: 'quiz-scale-item' },
          el('strong', { className: cls, textContent: badge }),
          ` ${desc}`,
        )
        scaleEl.replaceChildren(
          el('div', { className: 'quiz-scale-row' },
            el('div', { className: 'quiz-scale-head' },
              el('span', { className: 'quiz-scale-label', textContent: 'Grading scale' }),
              el('button', { type: 'button', id: 'quiz-scale-info', className: 'text quiz-info-link', textContent: 'How scoring works', onclick: openQuizInfo }),
            ),
            el('div', { className: 'quiz-scale-items' },
              item('A+', '100% + Excellent speed', 'grade'),
              item('A', '90–100%', 'grade'),
              item('B', '80–89%', 'grade'),
              item('C', '70–79%', 'grade'),
              item('D', '60–69%', 'grade'),
              item('F', '< 60%', 'grade low'),
            ),
          ),
          el('div', { className: 'quiz-scale-row' },
            el('span', { className: 'quiz-scale-label' },
              'Speed ratings ',
              el('em', { className: 'dim', textContent: '(avg correct reaction minus baseline)' }),
            ),
            el('div', { className: 'quiz-scale-items' },
              item('Excellent', `≤ 1 dit (≤ ${dit} ms)`, 'speed'),
              item('Good', `≤ 2 dits (≤ ${dit * 2} ms)`, 'speed'),
              item('Needs Improvement', `> 2 dits (> ${dit * 2} ms)`, 'speed'),
            ),
          ),
        )
      }

      $('quiz-use-baseline').hidden = !cal
      $('quiz-save-baseline').hidden = !cal
      if (cal) {
        $('quiz-use-baseline').textContent = `Use ${results.calibratedBaselineMs} ms as baseline & start quiz`
      }
      const missedCount = results.missedCharacters.length
      $('quiz-practice-missed').hidden = cal || missedCount === 0
      if (missedCount > 0) {
        $('quiz-practice-missed').textContent = `Practice missed (${missedCount})`
      }
      $('quiz-again').className = cal ? 'pill' : 'main'
      $('quiz-again').textContent = cal ? 'Calibrate again' : 'Run again'

      $('quiz-tbody').replaceChildren(...results.rows.map((r) => {
        const charBtn = el('button', {
          type: 'button',
          className: 'quiz-char-btn',
          label: `Play ${r.character}`,
          onclick: () => quiz.playCharacter(r.character),
        }, icon('speaker'), el('span', { className: 'mono', textContent: r.character }))
        charBtn.dataset.char = r.character
        return el('tr', { className: r.timesIncorrect > 0 ? 'missed' : '' },
          el('td', { className: 'char-cell' }, charBtn),
          el('td', { className: 'mono', textContent: String(r.count) }),
          el('td', { className: 'mono', textContent: String(r.timesCorrect) }),
          el('td', { className: 'mono miss-count', textContent: String(r.timesIncorrect) }),
          el('td', { className: 'mono', textContent: formatMs(r.avgCorrectMs) }),
          el('td', { className: 'mono', textContent: formatMs(r.avgIncorrectMs) }),
        )
      }))
    })
    for (const btn of $('quiz-tbody').querySelectorAll('.quiz-char-btn')) {
      const playing = quiz.playingChar === btn.dataset.char
      btn.classList.toggle('playing', playing)
      btn.setAttribute('aria-pressed', String(playing))
    }
  }
}

function tabFromLocation(loc) {
  const hash = String(loc?.hash ?? '').replace(/^#/, '').trim().toLowerCase()
  if (hash === 'send' || hash === 'cw-send') return 'send'
  if (hash === 'quiz' || hash === 'fecr-quiz') return 'quiz'
  if (hash === 'history') return 'history'
  const params = new URLSearchParams(loc?.search ?? '')
  let queryTab = ''
  for (const [rawKey, rawVal] of params.entries()) {
    const key = rawKey.toLowerCase()
    const val = rawVal.trim().toLowerCase()
    if (key === 'send' || key === 'cw-send') {
      if (val !== '0' && val !== 'false') return 'send'
    }
    if (key === 'quiz' || key === 'fecr-quiz') {
      if (val !== '0' && val !== 'false') return 'quiz'
    }
    if (key === 'tab') queryTab = val
  }
  if (queryTab === 'send' || queryTab === 'cw-send') return 'send'
  if (queryTab === 'quiz' || queryTab === 'fecr-quiz') return 'quiz'
  if (queryTab === 'history') return 'history'
  return 'receive'
}

function urlForTab(loc, next) {
  const pathname = loc?.pathname ?? ''
  const params = new URLSearchParams(loc?.search ?? '')
  for (const key of [...params.keys()]) {
    const lower = key.toLowerCase()
    if (lower === 'send' || lower === 'cw-send' || lower === 'quiz' || lower === 'fecr-quiz' || lower === 'tab') params.delete(key)
  }
  const qs = params.toString()
  const search = qs ? `?${qs}` : ''
  const hash = next === 'send' ? '#send' : next === 'quiz' ? '#quiz' : next === 'history' ? '#history' : ''
  return `${pathname}${search}${hash}`
}

// -- CW Sender --

const sender = new CwSender({
  prepareOutput: (retry) => session.prepareOutput(() => { if (tab === 'send') retry?.() }),
  onAudioActive: (active) => session.setSendAudio(active),
})
sender.onchange = () => changed()

$('send-input').oninput = () => sender.set('text', $('send-input').value)
$('send-input').onkeydown = (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === 'Enter' && !sender.settings.liveKeyer) {
    e.preventDefault()
    if (sender.phase === 'playing') sender.pause()
    else sender.play()
  } else if (e.key === 'Escape' && sender.active) {
    e.preventDefault()
    sender.stop()
  }
}

for (const e of document.querySelectorAll('[data-send-insert]')) {
  e.onclick = () => {
    const input = $('send-input')
    const insert = e.dataset.sendInsert ?? ''
    const cur = input.value ?? ''
    const hasSel = typeof input.selectionStart === 'number' && typeof input.selectionEnd === 'number'
    const start = hasSel ? input.selectionStart : cur.length
    const end = hasSel ? input.selectionEnd : cur.length
    const before = cur.slice(0, start)
    const after = cur.slice(end)
    const prefix = before.length > 0 && !/\s$/.test(before) ? ' ' : ''
    const suffix = after.length > 0 && !/^\s/.test(after) && !/\s$/.test(insert) ? ' ' : ''
    const next = `${before}${prefix}${insert}${suffix}${after}`
    input.value = next
    const caret = before.length + prefix.length + insert.length + suffix.length
    input.setSelectionRange?.(caret, caret)
    sender.set('text', next)
    input.focus?.()
  }
}

$('send-clear').onclick = () => {
  sender.clearBuffer()
  $('send-input').value = ''
  $('send-input').focus?.()
}

function bindSendNumber(id, setting, min, maxFn) {
  const input = $(id)
  input.oninput = () => {
    if (!input.value.trim()) return
    const n = Number(input.value)
    const max = typeof maxFn === 'function' ? maxFn() : maxFn
    if (Number.isFinite(n) && n >= min && n <= max) sender.set(setting, n)
  }
  input.onchange = () => {
    sender.set(setting, input.value)
    input.value = String(sender.settings[setting])
  }
}
bindSendNumber('send-wpm', 'wpm', 5, 60)
bindSendNumber('send-farnsworth', 'farnsworthWpm', 5, () => sender.settings.wpm)
bindSendNumber('send-tone', 'toneHz', 300, 1200)

$('send-live').onchange = () => sender.set('liveKeyer', $('send-live').checked)
$('send-morse-input').onchange = () => sender.set('morseInput', $('send-morse-input').checked)
$('send-show-text').onchange = () => sender.set('showText', $('send-show-text').checked)

$('send-play').onclick = () => {
  if (sender.settings.liveKeyer) {
    if (sender.liveArmed) sender.stopLive()
    else sender.startLive().then((ok) => { if (ok) $('send-input').focus?.() })
  } else if (sender.phase === 'playing') {
    sender.pause()
  } else {
    sender.play()
  }
}
$('send-stop').onclick = () => {
  if (sender.settings.liveKeyer) {
    sender.clearBuffer()
    $('send-input').value = ''
  } else {
    sender.stop()
  }
}
$('send-copy-output').onclick = () => {
  const plan = sender.plan ?? sender.currentPlan()
  const outText = sender.settings.morseInput ? plan.decodedText : plan.morseText
  if (outText) navigator.clipboard?.writeText?.(outText)?.catch?.(() => {})
}
$('send-download').onclick = () => {
  const built = sender.buildWav()
  if (!built) return
  const href = URL.createObjectURL(built.blob)
  const stamp = new Date().toISOString().slice(0, 19).replaceAll(':', '')
  el('a', { href, download: `cw-send-${stamp}.wav` }).click()
  setTimeout(() => URL.revokeObjectURL(href), 60_000)
}
$('send-loopback').onclick = () => {
  const built = sender.buildWav()
  if (!built) return
  const filename = `cw-send-${sender.settings.wpm}wpm-${sender.settings.toneHz}hz.wav`
  const file = typeof File !== 'undefined'
    ? new File([built.blob], filename, { type: 'audio/wav' })
    : Object.assign(built.blob, { name: filename })
  sender.stop()
  setTab('receive')
  session.open(file)
}

addEventListener('keydown', (e) => {
  if (tab !== 'send' || !sender.active) return
  if (e.repeat || e.ctrlKey || e.metaKey || e.altKey) return
  if (document.querySelector('dialog[open]')) return
  if (e.key === 'Escape') {
    e.preventDefault()
    sender.stop()
  }
})

function drawSend() {
  const { settings, phase, liveArmed } = sender
  const plan = sender.plan ?? sender.currentPlan()
  const err = sender.error
  $('send-error').hidden = !err
  say('send-error', err ?? '')

  say('send-input-label', settings.morseInput ? 'Morse input' : liveArmed ? 'Live keyer buffer' : 'Message')
  $('send-input').placeholder = settings.morseInput
    ? 'Type Morse code (e.g. -.-. --.- / -.. . / .-- .---- .- .--)'
    : liveArmed
      ? 'Type to transmit live CW (prosigns: <AR>, <BT>, <BK>, <KN>, <SK>)…'
      : 'Type text to send as CW (e.g. CQ CQ DE W1AW K <BK>)…'
  if (document.activeElement !== $('send-input')) $('send-input').value = settings.text

  const tokCount = plan.tokens.length
  say('send-stats', tokCount ? `${tokCount} character${tokCount === 1 ? '' : 's'} · ${(plan.totalMs / 1000).toFixed(1)} s` : '0 characters')
  $('send-chips').hidden = settings.morseInput
  $('send-clear').disabled = !settings.text && !sender.liveTokens.length

  if (document.activeElement !== $('send-wpm')) $('send-wpm').value = String(settings.wpm)
  say('send-dot-ms', `(${wpmToDotMs(settings.wpm)} ms dit)`)
  if (document.activeElement !== $('send-farnsworth')) $('send-farnsworth').value = String(settings.farnsworthWpm)
  $('send-farnsworth').max = String(settings.wpm)
  say('send-spacing-mode', settings.farnsworthWpm < settings.wpm ? '(Farnsworth)' : '(standard)')
  if (document.activeElement !== $('send-tone')) $('send-tone').value = String(settings.toneHz)

  $('send-live').checked = settings.liveKeyer
  $('send-morse-input').checked = settings.morseInput
  $('send-show-text').checked = settings.showText

  const showMonitor = phase === 'playing' || phase === 'paused' || liveArmed
  $('send-monitor').hidden = !showMonitor
  if (showMonitor) {
    const badge = $('send-status-badge')
    if (liveArmed) {
      const busy = sender.activeTokenIndex >= 0 || sender.queuedCount > 0
      badge.className = busy ? 'quiz-badge' : 'quiz-badge cal'
      say('send-status-badge', busy ? 'Keying live' : 'Live ready')
      const liveTotal = sender.liveTokens.length
      const pending = sender.queuedCount + (sender.activeTokenIndex >= 0 ? 1 : 0)
      say('send-progress-text', liveTotal ? `${sender.sentCount} sent · ${pending} queued` : 'Type above to transmit CW')
      $('send-bar-fill').style.width = `${liveTotal > 0 ? Math.min(100, (sender.sentCount / liveTotal) * 100) : 0}%`
      const key = `live|${liveTotal}|${sender.sentCount}|${sender.activeTokenIndex}`
      put($('send-tokens'), key, (e) => {
        e.replaceChildren(...sender.liveTokens.map((t, i) => {
          const state = i < sender.sentCount ? 'sent' : i === sender.activeTokenIndex ? 'active' : 'queued'
          const cls = `send-tok ${state}${t.wordBreakBefore ? ' word-start' : ''}`
          return el('span', { className: cls, textContent: t.display })
        }))
      })
    } else {
      badge.className = phase === 'paused' ? 'quiz-badge cal' : 'quiz-badge'
      say('send-status-badge', phase === 'paused' ? 'Paused' : 'Sending')
      say('send-progress-text', `${(sender.atMs / 1000).toFixed(1)} / ${(plan.totalMs / 1000).toFixed(1)} s · ${sender.sentCount} / ${tokCount}`)
      $('send-bar-fill').style.width = `${plan.totalMs > 0 ? Math.min(100, (sender.atMs / plan.totalMs) * 100) : 0}%`
      const key = `compose|${plan.decodedText}|${sender.sentCount}|${sender.activeTokenIndex}`
      put($('send-tokens'), key, (e) => {
        e.replaceChildren(...plan.tokens.map((t, i) => {
          const state = i < sender.sentCount ? 'sent' : i === sender.activeTokenIndex ? 'active' : 'queued'
          const cls = `send-tok ${state}${t.wordBreakBefore ? ' word-start' : ''}`
          return el('span', { className: cls, textContent: t.display })
        }))
      })
    }
  } else {
    put($('send-tokens'), '', (e) => e.replaceChildren())
  }

  $('send-translation').hidden = !settings.showText
  if (settings.showText) {
    const outText = settings.morseInput ? plan.decodedText : plan.morseText
    say('send-translation-label', settings.morseInput ? 'Decoded text' : 'Morse code')
    say('send-output', outText || '—')
    $('send-copy-output').disabled = !outText
  } else {
    say('send-output', '')
  }

  if (settings.liveKeyer) {
    $('send-play').className = liveArmed ? 'pill on' : 'main'
    say('send-play', liveArmed ? 'Stop live keyer' : 'Start live keyer')
    say('send-stop', 'Clear buffer')
    $('send-stop').disabled = !settings.text && !sender.liveTokens.length
  } else {
    $('send-play').className = 'main'
    say('send-play', phase === 'playing' ? 'Pause' : phase === 'paused' ? 'Resume' : 'Send')
    say('send-stop', 'Stop')
    $('send-stop').disabled = phase !== 'playing' && phase !== 'paused'
  }
  $('send-download').disabled = tokCount === 0
  $('send-loopback').disabled = tokCount === 0
}

let tab = tabFromLocation(globalThis.location)
function setTab(next, { updateUrl = true } = {}) {
  if (tab === 'quiz' && next !== 'quiz') quiz.stop({ showResults: false })
  if (tab === 'send' && next !== 'send') sender.stop()
  if (next !== tab) hideSelectionBar()
  tab = next
  if (updateUrl && globalThis.location && globalThis.history?.pushState) {
    const loc = globalThis.location
    const current = `${loc?.pathname ?? ''}${loc?.search ?? ''}${loc?.hash ?? ''}`
    const targetUrl = urlForTab(loc, next)
    if (targetUrl !== current) {
      try { globalThis.history.pushState(null, '', targetUrl) } catch { /* restricted origin */ }
    }
  }
  draw()
}
for (const e of document.querySelectorAll('nav button')) e.onclick = () => setTab(e.dataset.tab)
$('open-send').onclick = () => setTab('send')
$('close-send').onclick = () => setTab('receive')
$('send-open-quiz').onclick = () => setTab('quiz')
$('open-quiz').onclick = () => setTab('quiz')
$('quiz-open-send').onclick = () => setTab('send')
$('close-quiz').onclick = () => setTab('receive')
const syncTabFromLocation = () => setTab(tabFromLocation(globalThis.location), { updateUrl: false })
addEventListener('popstate', syncTabFromLocation)
addEventListener('hashchange', syncTabFromLocation)

function drawFrame() {
  document.body.dataset.tab = tab
  for (const e of document.querySelectorAll('nav button')) e.toggleAttribute('aria-current', e.dataset.tab === tab)
  const { problem } = session
  $('problem').hidden = !problem
  $('problem').firstElementChild.textContent = problem?.text ?? ''
  $('act').hidden = !problem?.action
  $('act').textContent = problem?.action ?? ''
}
$('act').onclick = () => session.problem?.act?.()
$('dismiss').onclick = () => session.dismiss()

function draw() {
  played = session.played
  drawTheme(); drawFrame(); drawSource(); drawView(); drawTelemetry(); drawCopy(); drawPlayer(); drawHistory(); drawSettings(); drawQuiz(); drawSend()
  if (!$('selection-bar').hidden) updateSelectionBar()
}
let due = false
/** Draws with the next frame, and not at all while the page is hidden. */
function changed() {
  if (due) return
  due = true
  requestAnimationFrame(() => { due = false; draw() })
}
let wasPlayerPlaying = false
session.onchange = () => {
  const nowPlaying = session.player.playing
  if (nowPlaying && !wasPlayerPlaying) {
    quiz.stop({ showResults: true })
    sender.stop()
  }
  wasPlayerPlaying = nowPlaying
  changed()
}
addEventListener('resize', changed)
draw()

// -- a new version of the page --

const { serviceWorker } = navigator
// not the first one: that is of this version
let had = !!serviceWorker?.controller
serviceWorker?.addEventListener('controllerchange', async () => {
  if (!had) { had = true; return }
  // this page may be of the new one already
  const page = await fetch('./').then((r) => r.text()).catch(() => '')
  const version = page.match(/data-version="([^"]*)"/)?.[1]
  if (!version || version === document.documentElement.dataset.version) return
  if (session.untouched && quiz.phase === 'idle' && !sender.active && !document.querySelector('dialog[open]')) location.reload()
  else session.offer('There is a new version of this page. Loading it clears the copy, and only bookmarks and saved transcripts keep their sound.', 'Load it', () => location.reload())
})
serviceWorker?.register('sw.js', { updateViaCache: 'none' }).then((registration) => {
  const look = () => { if (document.visibilityState === 'visible') registration.update().catch(() => {}) }
  document.addEventListener('visibilitychange', look)
  setInterval(look, 30 * 60_000)
}).catch(() => {})
