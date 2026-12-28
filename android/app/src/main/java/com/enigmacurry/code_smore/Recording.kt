package com.enigmacurry.code_smore

import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder

const val RATE = 16000

private fun ShortArray.bytes(count: Int = size): ByteArray =
    ByteBuffer.allocate(count * 2).order(ByteOrder.LITTLE_ENDIAN).also { it.asShortBuffer().put(this, 0, count) }.array()

private fun ByteArray.shorts(): ShortArray =
    ShortArray(size / 2).also { ByteBuffer.wrap(this).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer().get(it) }

/** The sound that was received, the last [capacity] samples of it, in a file that is written round and round. */
class Recording(file: File, private val capacity: Long = 3600L * RATE) {
    private val file = RandomAccessFile(file, "rw").also { it.setLength(0) }
    /** Samples written in all. */
    var length = 0L; private set

    val seconds get() = length.toDouble() / RATE

    @Synchronized fun write(pcm: ShortArray, count: Int = pcm.size) {
        val bytes = pcm.bytes(count)
        across(length, count) { at, from, n -> file.seek(at * 2); file.write(bytes, from * 2, n * 2) }
        length += count
    }

    /** The sound between these times, or as much of it as there is; null if it is gone. */
    @Synchronized fun read(from: Double, to: Double): ShortArray? {
        val first = maxOf((from * RATE).toLong(), length - capacity, 0)
        val count = (minOf((to * RATE).toLong(), length) - first).toInt()
        if (count <= 0) return null
        val bytes = ByteArray(count * 2)
        across(first, count) { at, start, n -> file.seek(at * 2); file.readFully(bytes, start * 2, n * 2) }
        return bytes.shorts()
    }

    /** In one piece, or in two where it goes past the end of the file. */
    private fun across(first: Long, count: Int, part: (at: Long, from: Int, n: Int) -> Unit) {
        var done = 0
        while (done < count) {
            val at = (first + done) % capacity
            val n = minOf(capacity - at, (count - done).toLong()).toInt()
            part(at, done, n)
            done += n
        }
    }
}

/** WAV files: one channel, 16 bits, [RATE]. */
object Wav {
    private const val HEAD = 44

    fun write(file: File, pcm: ShortArray) {
        val data = pcm.bytes()
        val head = ByteBuffer.allocate(HEAD).order(ByteOrder.LITTLE_ENDIAN)
            .put("RIFF".toByteArray()).putInt(36 + data.size).put("WAVEfmt ".toByteArray()).putInt(16).putShort(1).putShort(1)
            .putInt(RATE).putInt(RATE * 2).putShort(2).putShort(16).put("data".toByteArray()).putInt(data.size)
        file.writeBytes(head.array() + data)
    }

    /** Between these times of one that [write] made, in seconds. */
    fun read(file: File, from: Double, to: Double): ShortArray? {
        val pcm = file.readBytes().let { it.copyOfRange(HEAD.coerceAtMost(it.size), it.size) }.shorts()
        val first = (from * RATE).toInt().coerceIn(0, pcm.size)
        val last = (to * RATE).toInt().coerceIn(first, pcm.size)
        return if (last > first) pcm.copyOfRange(first, last) else null
    }
}
