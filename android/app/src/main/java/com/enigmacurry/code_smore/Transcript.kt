package com.enigmacurry.code_smore

import org.json.JSONArray
import org.json.JSONObject
import kotlin.math.abs

/** A received word, and where it is in the recording, in seconds. */
data class Word(val text: String, val from: Double, val to: Double) {
    val isCall get() = CALL.matches(text)

    private companion object {
        val CALL = Regex("(?:[A-Z0-9]{1,3}/)?(?:[A-Z]{1,2}|[0-9][A-Z]|[A-Z][0-9])[0-9]{1,2}[A-Z]{1,4}(?:/[A-Z0-9]{1,4})?")
    }
}

/**
 * One transmission. [id] is when it began, in milliseconds since 1970. [run] says in which run of the app:
 * the recording lasts no longer. [pitch] is that of the station, and [lane], 0 or 1, sets the two stations of a contact apart. A bookmarked one has a recording of its own, [audio], that begins at [audioFrom].
 */
data class Message(
    val id: Long, val words: List<Word>, val run: Long, val telemetry: Telemetry = Telemetry(),
    val audio: String? = null, val audioFrom: Double = 0.0, val pitch: Float? = null, val lane: Int = 0,
) {
    val text get() = words.joinToString(" ") { it.text }

    fun toJson(): JSONObject = JSONObject()
        .put("id", id).put("run", run).put("audio", audio ?: JSONObject.NULL).put("audioFrom", audioFrom)
        .put("words", JSONArray(words.map { JSONArray(listOf(it.text, it.from, it.to)) }))
        .put("wpm", telemetry.wpm ?: JSONObject.NULL).put("snr", telemetry.snr ?: JSONObject.NULL).put("hz", telemetry.hz ?: JSONObject.NULL)
        .put("rst", telemetry.rst ?: JSONObject.NULL).put("confidence", telemetry.confidence ?: JSONObject.NULL)
        .put("pitch", pitch?.toDouble() ?: JSONObject.NULL).put("lane", lane)

    companion object {
        fun parse(o: JSONObject): Message {
            fun int(name: String) = if (o.isNull(name)) null else o.getInt(name)
            fun string(name: String) = if (o.isNull(name)) null else o.getString(name)
            val w = o.getJSONArray("words")
            return Message(
                o.getLong("id"), List(w.length()) { i -> w.getJSONArray(i).let { Word(it.getString(0), it.getDouble(1), it.getDouble(2)) } },
                o.getLong("run"), Telemetry(int("wpm"), int("snr"), int("hz"), string("rst"), int("confidence")), string("audio"), o.getDouble("audioFrom"),
                if (o.isNull("pitch")) null else o.getDouble("pitch").toFloat(), o.optInt("lane"),
            )
        }
    }
}

/** What has been received. The last message is [open] while more of it may come, and [guess] is what may come next. */
data class Transcript(val messages: List<Message> = emptyList(), val open: Boolean = false, val spaced: Boolean = false, val guess: String = "", val guessLane: Int = 0) {

    /** With the last message; else it is of the other station, or there is no open message. */
    val guessGoesOn get() = open && guessLane == messages.last().lane

    /**
     * [offset]: where in the recording the decoder's time begins, in seconds; [epoch]: when that was.
     * A new message begins where the pitch changes: then the other station is sending.
     */
    fun add(copy: Copy, offset: Double, epoch: Long, run: Long): Transcript {
        var messages = messages
        var open = open
        var spaced = spaced
        for ((i, token) in copy.tokens.withIndex()) {
            if (token.text.isBlank()) { spaced = true; continue }
            val from = offset + token.at
            val to = from + Morse.seconds(token.text, copy.telemetry.wpm ?: SLOW)
            val hz = token.hz
            // a single character of another pitch, with the old one after it, is a crackle and not a station
            val other = open && apart(hz, messages.last().pitch) &&
                copy.tokens.drop(i + 1).firstOrNull { it.hz != null }.let { it == null || apart(it.hz, messages.last().pitch) }
            if (!open || other) {
                val id = maxOf(epoch + (token.at * 1000).toLong(), (messages.lastOrNull()?.id ?: 0) + 1)
                messages = (messages + Message(id, listOf(Word(token.text, from, to)), run, pitch = hz, lane = lane(messages, hz))).takeLast(MAX)
                open = true
            } else {
                val m = messages.last()
                val apart = spaced || token.text in SIGNS || m.words.last().text in SIGNS
                val words = if (apart) m.words + Word(token.text, from, to)
                else m.words.dropLast(1) + m.words.last().let { it.copy(text = it.text + token.text, to = to) }
                messages = messages.dropLast(1) + m.copy(words = words, pitch = if (m.pitch == null || hz == null || apart(hz, m.pitch)) m.pitch ?: hz else m.pitch * .9f + hz * .1f)
            }
            spaced = false
        }
        if (open && copy.telemetry != Telemetry()) {
            val t = copy.telemetry
            messages = messages.dropLast(1) + messages.last().let {
                it.copy(telemetry = Telemetry(t.wpm ?: it.telemetry.wpm, t.snr ?: it.telemetry.snr, t.hz ?: it.telemetry.hz, t.rst ?: it.telemetry.rst, t.confidence ?: it.telemetry.confidence))
            }
        }
        return Transcript(messages, open && !copy.end, spaced && !copy.end, if (copy.end) "" else copy.guess, lane(messages, copy.pitch))
    }

    /** That of the last station with this pitch; of a new one, not that of the station before it. */
    private fun lane(messages: List<Message>, hz: Float?): Int {
        val last = messages.lastOrNull() ?: return 0
        if (hz == null || last.pitch == null || !apart(hz, last.pitch)) return last.lane
        return 1 - last.lane
    }

    private fun apart(a: Float?, b: Float?) = a != null && b != null && abs(a - b) > APART

    private companion object {
        const val MAX = 200
        const val APART = 30f       // Hz; one station wanders by less than ten
        /** Words of their own, though they are often keyed close to the next. */
        val SIGNS = setOf("<BK>", "<KN>", "<SK>", "<AS>", "+", "=", "R~")
        const val SLOW = 13     // when the speed is not known: rather too much sound than too little
    }
}

object Morse {
    private val CODE = mapOf(
        'A' to ".-", 'B' to "-...", 'C' to "-.-.", 'D' to "-..", 'E' to ".", 'F' to "..-.", 'G' to "--.", 'H' to "....", 'I' to "..",
        'J' to ".---", 'K' to "-.-", 'L' to ".-..", 'M' to "--", 'N' to "-.", 'O' to "---", 'P' to ".--.", 'Q' to "--.-", 'R' to ".-.",
        'S' to "...", 'T' to "-", 'U' to "..-", 'V' to "...-", 'W' to ".--", 'X' to "-..-", 'Y' to "-.--", 'Z' to "--..",
        '1' to ".----", '2' to "..---", '3' to "...--", '4' to "....-", '5' to ".....", '6' to "-....", '7' to "--...", '8' to "---..", '9' to "----.", '0' to "-----",
    )

    /** How long this character or prosign takes to key, about. */
    fun seconds(token: String, wpm: Int): Double {
        if (token == "R~") return 3.0       // the dah of a proper Roger is as long as the operator likes
        val units = token.trim('<', '>').sumOf { c -> (CODE[c] ?: "--..--").sumOf { if (it == '-') 4L else 2L } }
        return units * 1.2 / wpm.coerceAtLeast(5)
    }
}
