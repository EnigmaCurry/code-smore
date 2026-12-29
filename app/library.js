// What was received before, newest first: the text of the last `keep` messages, and all bookmarked ones with
// their sound; and the transcripts that were saved, with theirs. In the browser's database (IndexedDB), on this device only.

const done = (request) => new Promise((yes, no) => {
  request.onsuccess = () => yes(request.result)
  request.onerror = () => no(request.error)
})

/** Where the sound of a transcript is, among those of the messages. */
const soundKey = (id) => `transcript ${id}`

export class Library {
  /** A bookmarked one has {audio: true, audioFrom}: where on the clock of its words its sound begins. */
  messages = []
  /** Newest first: {id, messages, audioFrom, seconds}, with the messages as they were on the screen. */
  transcripts = []
  #db

  constructor(keep = 500) { this.keep = keep }

  /** blocked: called if another tab has an older version of the page open, which has to be closed first. */
  async open(blocked = () => {}) {
    const request = indexedDB.open('code-smore', 2)
    request.onblocked = blocked
    request.onupgradeneeded = ({ oldVersion }) => {
      if (oldVersion < 1) {
        request.result.createObjectStore('messages', { keyPath: 'id' })
        request.result.createObjectStore('sounds')
      }
      request.result.createObjectStore('transcripts', { keyPath: 'id' })
    }
    this.#db = await done(request)
    this.transcripts = (await done(this.#db.transaction('transcripts').objectStore('transcripts').getAll())).reverse()
    const before = await done(this.#db.transaction('messages').objectStore('messages').getAll())
    // some may have been added while it was read
    this.messages = [...this.messages, ...before.filter((m) => !this.get(m.id))].sort((a, b) => b.id - a.id)
    await Promise.all(this.messages.filter((m) => !before.some((b) => b.id === m.id)).map((m) => this.#write((messages) => messages.put(m))))
  }

  async #write(what) {
    if (!this.#db) return               // not open yet, or not to be had: then for as long as the page is open
    const t = this.#db.transaction(['messages', 'sounds', 'transcripts'], 'readwrite')
    what(t.objectStore('messages'), t.objectStore('sounds'), t.objectStore('transcripts'))
    await new Promise((yes, no) => { t.oncomplete = yes; t.onabort = () => no(t.error) })
  }

  get(id) { return this.messages.find((m) => m.id === id) }

  /** With the sound of an earlier bookmark, if it has one. */
  add(message) {
    const was = this.get(message.id)
    return this.#put({ ...message, audio: was?.audio ?? false, audioFrom: was?.audioFrom ?? 0 })
  }

  #put(message, pcm = null) {
    const all = [message, ...this.messages.filter((m) => m.id !== message.id)].sort((a, b) => b.id - a.id)
    const old = new Set(all.filter((m) => !m.audio).slice(this.keep))
    this.messages = all.filter((m) => !old.has(m))
    return this.#write((messages, sounds) => {
      if (!old.has(message)) messages.put(message)
      if (pcm) sounds.put(pcm, message.id)
      for (const m of old) messages.delete(m.id)
    })
  }

  async bookmark(message, pcm, from) {
    if (!this.#db) throw new Error('this browser does not let the page keep anything')
    navigator.storage?.persist?.()      // rather not to be cleared when space runs short
    await this.#put({ ...message, audio: true, audioFrom: from }, pcm)
  }

  unbookmark(id) {
    const m = this.get(id)
    if (!m) return
    const sound = this.#write((_, sounds) => sounds.delete(id))
    return Promise.all([sound, this.#put({ ...m, audio: false })])
  }

  delete(id) {
    this.messages = this.messages.filter((m) => m.id !== id)
    return this.#write((messages, sounds) => { messages.delete(id); sounds.delete(id) })
  }

  /** Deletes these, and their sound. */
  deleteAll(ids, transcriptIds = []) {
    const gone = new Set(ids)
    const goneToo = new Set(transcriptIds)
    this.messages = this.messages.filter((m) => !gone.has(m.id))
    this.transcripts = this.transcripts.filter((t) => !goneToo.has(t.id))
    return this.#write((messages, sounds, transcripts) => {
      for (const id of gone) { messages.delete(id); sounds.delete(id) }
      for (const id of goneToo) { transcripts.delete(id); sounds.delete(soundKey(id)) }
    })
  }

  /** In the place of one with the same id. */
  async saveTranscript(transcript, pcm) {
    if (!this.#db) throw new Error('this browser does not let the page keep anything')
    navigator.storage?.persist?.()
    await this.#write((_, sounds, transcripts) => { transcripts.put(transcript); sounds.put(pcm, soundKey(transcript.id)) })
    this.transcripts = [transcript, ...this.transcripts.filter((t) => t.id !== transcript.id)].sort((a, b) => b.id - a.id)
  }

  /** All of the sound of a transcript, or null. */
  async transcriptSound(id) {
    if (!this.#db) return null
    return await done(this.#db.transaction('sounds').objectStore('sounds').get(soundKey(id))) ?? null
  }

  /** All of its own sound, or null. */
  async sound(id) {
    if (!this.#db || !this.get(id)?.audio) return null
    return await done(this.#db.transaction('sounds').objectStore('sounds').get(id)) ?? null
  }
}
