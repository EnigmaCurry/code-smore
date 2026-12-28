package com.enigmacurry.code_smore

import android.content.Context
import android.media.AudioAttributes
import android.media.AudioDeviceInfo
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioTrack
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import kotlin.concurrent.thread
import kotlin.math.abs

/**
 * Plays what was received, on headphones or the phone's speaker and NEVER on a USB device: that can be
 * an adapter to a radio, which would transmit it. State is for the UI thread.
 */
class Player(context: Context, private val onProblem: (String) -> Unit) {
    var playing by mutableStateOf(false); private set
    /** 0 to 1. */
    var progress by mutableFloatStateOf(0f); private set
    /** Until when (elapsed real time) the phone's own microphone hears it. */
    @Volatile var audibleUntil = 0L; private set

    private val audio = context.getSystemService(AudioManager::class.java)
    private val ui = Handler(Looper.getMainLooper())
    @Volatile private var current: Any? = null

    fun stop() { current = null; playing = false; progress = 0f }

    fun play(pcm: ShortArray) {
        val outputs = audio.getDevices(AudioManager.GET_DEVICES_OUTPUTS)
        val out = PRIVATE.firstNotNullOfOrNull { type -> outputs.firstOrNull { it.type == type } }
            ?: outputs.firstOrNull { it.type == AudioDeviceInfo.TYPE_BUILTIN_SPEAKER }
        if (out == null) return onProblem("No speaker to play it on")
        val me = Any()
        current = me
        playing = true
        progress = 0f
        thread(name = "play") {
            val problem = try { run(me, pcm, out) } catch (e: Exception) { "Could not play it: ${e.message}" }
            ui.post { if (current === me) stop(); problem?.let(onProblem) }
        }
    }

    private fun run(me: Any, pcm: ShortArray, out: AudioDeviceInfo): String? {
        val peak = pcm.maxOf { abs(it.toInt()) }.coerceAtLeast(300)
        val gain = 22000f / peak
        val fade = RATE / 200
        val loud = ShortArray(pcm.size) { i ->
            (pcm[i] * gain * minOf(1f, i / fade.toFloat(), (pcm.size - 1 - i) / fade.toFloat())).toInt().toShort()
        }
        val format = AudioFormat.Builder().setSampleRate(RATE).setEncoding(AudioFormat.ENCODING_PCM_16BIT).setChannelMask(AudioFormat.CHANNEL_OUT_MONO).build()
        val track = AudioTrack.Builder()
            .setAudioAttributes(AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_MEDIA).setContentType(AudioAttributes.CONTENT_TYPE_MUSIC).build())
            .setAudioFormat(format)
            .setBufferSizeInBytes(maxOf(AudioTrack.getMinBufferSize(RATE, AudioFormat.CHANNEL_OUT_MONO, AudioFormat.ENCODING_PCM_16BIT), RATE / 2))
            .build()
        try {
            if (!track.setPreferredDevice(out)) return REFUSED
            // Silence first, until Android says where it goes.
            track.play()
            val silence = ShortArray(RATE / 20)
            var lead = 0
            while (track.routedDevice == null || lead < 3) {
                if (lead++ > 40) return REFUSED
                track.write(silence, 0, silence.size)
            }
            var at = 0
            while (at < loud.size && current === me) {
                if (track.routedDevice?.id != out.id) return REFUSED
                if (out.type == AudioDeviceInfo.TYPE_BUILTIN_SPEAKER) audibleUntil = SystemClock.elapsedRealtime() + 900
                val n = minOf(silence.size, loud.size - at)
                if (track.write(loud, at, n) < 0) return "Could not play it"
                at += n
                ui.post { if (current === me) progress = at.toFloat() / loud.size }
            }
            val total = lead * silence.size + at
            while (current === me && track.playbackHeadPosition < total) {
                if (track.routedDevice?.id != out.id) return REFUSED
                track.write(silence, 0, silence.size)        // or the end of a short one is never played
            }
            return null
        } finally {
            track.pause()
            track.flush()
            track.release()
        }
    }

    private companion object {
        const val REFUSED = "Not played: Android would not keep it off the USB adapter"
        val PRIVATE = listOf(AudioDeviceInfo.TYPE_WIRED_HEADPHONES, AudioDeviceInfo.TYPE_WIRED_HEADSET, AudioDeviceInfo.TYPE_BLUETOOTH_A2DP)
    }
}
