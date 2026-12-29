// Chooses a color, the same in every browser: a square of the shades of one hue, a bar of the hues, and the code of it.

const within = (v, most = 1) => Math.max(0, Math.min(most, v))

/** #rrggbb of h, 0 to 360, and s and v, 0 to 1. */
export function fromHsv({ h, s, v }) {
  const part = (n) => { const k = (n + h / 60) % 6; return v - v * s * within(Math.min(k, 4 - k)) }
  return '#' + [5, 3, 1].map((n) => Math.round(part(n) * 255).toString(16).padStart(2, '0')).join('')
}

export function toHsv(color) {
  const [r, g, b] = [1, 3, 5].map((i) => parseInt(color.slice(i, i + 2), 16) / 255)
  const v = Math.max(r, g, b)
  const d = v - Math.min(r, g, b)
  const h = !d ? 0 : v === r ? (g - b) / d + 6 : v === g ? (b - r) / d + 2 : (r - g) / d + 4
  return { h: h * 60 % 360, s: v && d / v, v }
}

/** What was typed, as #rrggbb, or null: also without the #, and #rgb. */
export function typed(text) {
  const code = text.trim().replace(/^#/, '').toLowerCase()
  if (/^[0-9a-f]{6}$/.test(code)) return `#${code}`
  return /^[0-9a-f]{3}$/.test(code) ? '#' + [...code].map((c) => c + c).join('') : null
}

/** In an element with .shades and .hues, each with an <i> for where it is, and an input. */
export class Picker {
  /** Called with the color, whenever the user changes it. */
  onpick = () => {}
  #hsv = { h: 0, s: 0, v: 0 }
  #color = ''
  #shades
  #hues
  #code

  constructor(element) {
    this.#shades = element.querySelector('.shades')
    this.#hues = element.querySelector('.hues')
    this.#code = element.querySelector('input')
    this.#slide(this.#shades, (x, y) => ({ s: x, v: 1 - y }), (x, y) => ({ s: within(this.#hsv.s + x / 100), v: within(this.#hsv.v + y / 100) }))
    this.#slide(this.#hues, (x) => ({ h: x * 359.9 }), (x, y) => ({ h: within(this.#hsv.h + (x + y) * 2, 359.9) }))
    this.#code.oninput = () => { const color = typed(this.#code.value); if (color) this.#take(toHsv(color), color) }
    this.#code.onblur = () => { this.#code.value = this.#color }
  }

  /** Another color, not from here. The one it has already keeps its hue, which a gray does not tell. */
  show(color) {
    if (color === this.#color) return
    this.#hsv = toHsv(color)
    this.#color = color
    this.#draw()
  }

  #take(change, color = null) {
    Object.assign(this.#hsv, change)
    this.#color = color ?? fromHsv(this.#hsv)
    this.#draw()
    this.onpick(this.#color)
  }

  /** at: what it is at x and y, 0 to 1; by: what it is after so many steps to the right and up. */
  #slide(e, at, by) {
    const to = (p) => {
      const box = e.getBoundingClientRect()
      this.#take(at(within((p.clientX - box.left) / box.width), within((p.clientY - box.top) / box.height)))
    }
    e.onpointerdown = (p) => {
      if (p.button) return
      p.preventDefault()
      e.focus({ focusVisible: false })
      e.setPointerCapture(p.pointerId)
      to(p)
    }
    e.onpointermove = (p) => { if (e.hasPointerCapture(p.pointerId)) to(p) }
    e.onkeydown = (k) => {
      const step = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[k.key]
      if (!step) return
      k.preventDefault()
      this.#take(by(...step.map((n) => n * (k.shiftKey ? 10 : 1))))
    }
  }

  #draw() {
    const { h, s, v } = this.#hsv
    const hue = fromHsv({ h, s: 1, v: 1 })
    this.#shades.style.backgroundColor = hue
    const [shade, bar] = [this.#shades.firstElementChild, this.#hues.firstElementChild]
    Object.assign(shade.style, { left: `${s * 100}%`, top: `${(1 - v) * 100}%`, backgroundColor: this.#color })
    Object.assign(bar.style, { left: `${h / 3.6}%`, backgroundColor: hue })
    this.#shades.setAttribute('aria-valuenow', Math.round(s * 100))
    this.#shades.setAttribute('aria-valuetext', `saturation ${Math.round(s * 100)}%, brightness ${Math.round(v * 100)}%`)
    this.#hues.setAttribute('aria-valuenow', Math.round(h))
    if (document.activeElement !== this.#code) this.#code.value = this.#color
  }
}
