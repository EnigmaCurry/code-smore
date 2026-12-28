package com.enigmacurry.code_smore

import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.IOException

/** What was received before, newest first: the text of the last [keep] messages, and all bookmarked ones with their sound. */
class Library(private val folder: File, private val keep: Int = 500) {
    private val index = File(folder, "history.json")
    var messages: List<Message> = load(); private set

    private fun load(): List<Message> = try {
        JSONArray(index.readText()).let { a -> List(a.length()) { Message.parse(a.getJSONObject(it)) } }
    } catch (_: IOException) {
        emptyList()
    } catch (_: org.json.JSONException) {
        index.renameTo(File(folder, "history.damaged.json"))      // rather than write over it
        emptyList()
    }

    private fun save(changed: List<Message>) {
        val (old, new) = changed.sortedByDescending { it.id }.let { all ->
            val recent = all.filter { it.audio == null }.take(keep).toSet()
            all.partition { it.audio == null && it !in recent }
        }
        check(old.all { it.audio == null })
        messages = new
        folder.mkdirs()
        val temp = File(folder, "history.new")
        temp.writeText(JSONArray(new.map(Message::toJson)).toString())
        temp.renameTo(index)
    }

    fun get(id: Long) = messages.firstOrNull { it.id == id }

    fun add(message: Message) = save(messages.filter { it.id != message.id } + message)

    /** Keep it with its sound, which begins at [from] on the clock of its words. */
    fun bookmark(message: Message, pcm: ShortArray, from: Double) {
        folder.mkdirs()
        val name = "${message.id}.wav"
        Wav.write(File(folder, name), pcm)
        add(message.copy(audio = name, audioFrom = from))
    }

    fun unbookmark(id: Long) {
        val m = get(id) ?: return
        save(messages.map { if (it.id == id) it.copy(audio = null) else it })
        m.audio?.let { File(folder, it).delete() }
    }

    fun delete(id: Long) {
        val m = get(id) ?: return
        save(messages - m)
        m.audio?.let { File(folder, it).delete() }
    }

    /** Its own sound between two times on the clock of its words. */
    fun sound(message: Message, from: Double, to: Double): ShortArray? = try {
        message.audio?.let { Wav.read(File(folder, it), from - message.audioFrom, to - message.audioFrom) }
    } catch (_: IOException) { null }
}
