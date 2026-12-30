package com.enigmacurry.code_smore

import org.json.JSONObject

/** The receiver in native/. Use a handle from one thread at a time. */
object Decoder {
    init { System.loadLibrary("code_smore_android") }

    /** Columns of the waterfall, and the pitch of the first and the last. */
    const val COLUMNS = 145
    const val LOW = 300f
    const val HIGH = 1200f

    @JvmStatic external fun open(rate: Int): Long
    @JvmStatic external fun push(handle: Long, pcm: ShortArray, count: Int): String
    /** The waterfall's new rows, oldest first, [COLUMNS] bytes each. */
    @JvmStatic external fun waterfall(handle: Long): ByteArray
    /** Copy only the signal at this pitch; 0: any. */
    @JvmStatic external fun lock(handle: Long, hz: Float, width: Float)
    /** Returns the last of the copy. */
    @JvmStatic external fun close(handle: Long): String

    /** Built-in CW band simulator. Handles are thread-safe between [simNext], [simSetPreset], and [simSetNoise]. */
    @JvmStatic external fun simOpen(rate: Int, preset: Int, seed: Long): Long
    @JvmStatic external fun simNext(handle: Long, out: ShortArray, count: Int)
    @JvmStatic external fun simSetPreset(handle: Long, preset: Int)
    @JvmStatic external fun simSetNoise(handle: Long, enabled: Boolean)
    @JvmStatic external fun simClose(handle: Long)
}

/** A character, or a space, and when it was keyed: seconds since the decoder was opened; and its pitch, if known. */
data class Token(val text: String, val at: Double, val hz: Float? = null)

/** What the signal is like, as far as known. */
data class Telemetry(val wpm: Int? = null, val snr: Int? = null, val hz: Int? = null, val rst: String? = null, val confidence: Int? = null)

/** What one piece of sound brought. */
data class Copy(val tokens: List<Token>, val guess: String, val end: Boolean, val signal: Boolean, val level: Float, val telemetry: Telemetry,
    /** Of the [guess]. */
    val pitch: Float? = null,
) {
    companion object {
        fun parse(json: String): Copy = JSONObject(json).run {
            fun number(name: String) = if (isNull(name)) null else getDouble(name)
            val t = getJSONArray("tokens")
            Copy(
                List(t.length()) { i -> t.getJSONArray(i).let { Token(it.getString(0), it.getDouble(1), if (it.isNull(2)) null else it.getDouble(2).toFloat()) } },
                getString("guess"), getBoolean("end"), getBoolean("signal"), getDouble("level").toFloat(),
                Telemetry(
                    number("wpm")?.toInt(), number("snr")?.let { Math.round(it).toInt() }, number("hz")?.let { Math.round(it).toInt() },
                    if (isNull("rst")) null else getString("rst"), number("confidence")?.let { Math.round(it * 100).toInt() },
                ),
                number("pitch")?.toFloat(),
            )
        }
    }
}
