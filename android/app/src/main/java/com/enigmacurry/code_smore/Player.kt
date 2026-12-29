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
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import kotlin.concurrent.thread
import kotlin.math.abs

/**
 * Safe non-USB output device types in priority order: private listening devices first, then the
 * phone's built-in speaker. USB devices are NEVER eligible because a USB sound adapter (such as a
 * Digirig or SignaLink) can key a connected radio transmitter whenever audio is played to it.
 */
internal val SAFE_PRIVATE_OUTPUT_TYPES = listOf(
    AudioDeviceInfo.TYPE_WIRED_HEADPHONES,
    AudioDeviceInfo.TYPE_WIRED_HEADSET,
    AudioDeviceInfo.TYPE_BLUETOOTH_A2DP,
)

internal const val SAFE_SPEAKER_OUTPUT_TYPE = AudioDeviceInfo.TYPE_BUILTIN_SPEAKER

/**
 * Picks the safest non-USB output from [outputs], preferring headphones/headset/Bluetooth A2DP
 * over the built-in speaker and rejecting every USB and unrecognized device.
 */
internal fun <T> pickSafeOutput(outputs: Iterable<T>, typeOf: (T) -> Int): T? =
    SAFE_PRIVATE_OUTPUT_TYPES.firstNotNullOfOrNull { type -> outputs.firstOrNull { typeOf(it) == type } }
        ?: outputs.firstOrNull { typeOf(it) == SAFE_SPEAKER_OUTPUT_TYPE }

internal fun pickSafeAudioOutput(audio: AudioManager): AudioDeviceInfo? =
    pickSafeOutput(audio.getDevices(AudioManager.GET_DEVICES_OUTPUTS).asIterable()) { it.type }

/**
 * An [AudioTrack] bound to a verified non-USB [device] via [AudioTrack.setPreferredDevice] and
 * probed with silence until Android confirms [AudioTrack.getRoutedDevice] matches [device].
 * Every write re-checks routing so audio can never escape to a USB radio adapter.
 */
internal class SafeAudioTrack private constructor(
    val track: AudioTrack,
    val device: AudioDeviceInfo,
    val leadSamples: Int,
) {
    /** True while Android still routes this track to the verified non-USB [device]. */
    val isRoutedSafely: Boolean get() = track.routedDevice?.id == device.id

    /** Writes [count] samples starting at [offset] only if routing is still verified on [device]. */
    fun writeVerified(pcm: ShortArray, offset: Int = 0, count: Int = pcm.size): String? {
        if (!isRoutedSafely) return REFUSED
        if (track.write(pcm, offset, count) < 0) return "Could not play it"
        return null
    }

    fun close() = releaseQuietly(track)

    companion object {
        const val REFUSED = "Not played: Android would not keep it off the USB adapter"
        const val NO_SPEAKER = "No speaker to play it on"

        private fun releaseQuietly(track: AudioTrack) {
            try { track.pause() } catch (_: IllegalStateException) {}
            try { track.flush() } catch (_: IllegalStateException) {}
            track.release()
        }

        /**
         * Opens a mono 16-bit [RATE] Hz [AudioTrack] locked to [out], writing 50 ms silence probe
         * frames until Android reports a non-null routed device (at least 3 frames, max 40) that
         * matches [out]. Returns either the verified track or an error message.
         */
        fun open(out: AudioDeviceInfo, bufferBytes: Int): Pair<SafeAudioTrack?, String?> {
            var track: AudioTrack? = null
            try {
                val format = AudioFormat.Builder()
                    .setSampleRate(RATE)
                    .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                    .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                    .build()
                val minBuf = AudioTrack.getMinBufferSize(RATE, AudioFormat.CHANNEL_OUT_MONO, AudioFormat.ENCODING_PCM_16BIT)
                val created = AudioTrack.Builder()
                    .setAudioAttributes(
                        AudioAttributes.Builder()
                            .setUsage(AudioAttributes.USAGE_MEDIA)
                            .setContentType(AudioAttributes.CONTENT_TYPE_MUSIC)
                            .build(),
                    )
                    .setAudioFormat(format)
                    .setBufferSizeInBytes(maxOf(minBuf, bufferBytes))
                    .build()
                track = created
                if (!created.setPreferredDevice(out)) {
                    track = null
                    created.release()
                    return null to REFUSED
                }
                // Silence first, until Android says where it goes.
                created.play()
                val silence = ShortArray(RATE / 20)
                var lead = 0
                while (created.routedDevice == null || lead < 3) {
                    if (lead++ > 40) {
                        track = null
                        releaseQuietly(created)
                        return null to REFUSED
                    }
                    if (created.write(silence, 0, silence.size) < 0) {
                        track = null
                        releaseQuietly(created)
                        return null to "Could not play it"
                    }
                }
                if (created.routedDevice?.id != out.id) {
                    track = null
                    releaseQuietly(created)
                    return null to REFUSED
                }
                return SafeAudioTrack(created, out, lead * silence.size) to null
            } catch (e: Exception) {
                track?.let(::releaseQuietly)
                return null to "Could not play it: ${e.message}"
            }
        }
    }
}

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
    /** Thread-safe check for whether a clip replay is currently active. */
    val isActive: Boolean get() = current != null

    private val audio = context.getSystemService(AudioManager::class.java)
    private val ui = Handler(Looper.getMainLooper())
    @Volatile private var current: Any? = null

    fun stop() { current = null; playing = false; progress = 0f }

    fun play(pcm: ShortArray) {
        val out = pickSafeAudioOutput(audio) ?: return onProblem(SafeAudioTrack.NO_SPEAKER)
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
        val (safe, openErr) = SafeAudioTrack.open(out, RATE / 2)
        if (safe == null) return openErr ?: SafeAudioTrack.REFUSED
        try {
            val silence = ShortArray(RATE / 20)
            var at = 0
            while (at < loud.size && current === me) {
                if (!safe.isRoutedSafely) return SafeAudioTrack.REFUSED
                if (out.type == AudioDeviceInfo.TYPE_BUILTIN_SPEAKER) audibleUntil = SystemClock.elapsedRealtime() + 900
                val n = minOf(silence.size, loud.size - at)
                safe.writeVerified(loud, at, n)?.let { return it }
                at += n
                ui.post { if (current === me) progress = at.toFloat() / loud.size }
            }
            val total = safe.leadSamples + at
            while (current === me && safe.track.playbackHeadPosition < total) {
                safe.writeVerified(silence)?.let { return it }        // or the end of a short one is never played
            }
            return null
        } finally {
            safe.close()
        }
    }
}

/**
 * Streams live simulated band audio to a verified non-USB [SafeAudioTrack] (headphones or phone
 * speaker ONLY — never a USB adapter). Automatically writes silence while touch-to-replay is active
 * so replay and live band audio never overlap, and silently continues decoding if no safe output
 * is available or Android refuses safe routing.
 */
internal class LiveMonitor(
    private val audio: AudioManager,
    initiallyEnabled: Boolean,
    private val isReplayActive: () -> Boolean,
    private val onProblem: (String) -> Unit,
) {
    @Volatile private var enabled = initiallyEnabled
    @Volatile private var stopping = false
    @Volatile private var outputGeneration = 0
    @Volatile private var retryToken = 0
    private val queue = LinkedBlockingQueue<ShortArray>()

    fun start() {
        thread(name = "sim-monitor") { loop() }
    }

    fun offer(pcm: ShortArray) {
        if (stopping) return
        while (queue.size >= 4) queue.poll()
        queue.offer(pcm)
    }

    fun setEnabled(on: Boolean) {
        val was = enabled
        enabled = on
        if (on && !was) retryToken++
    }

    fun onDevicesChanged() {
        outputGeneration++
    }

    fun stop() {
        stopping = true
        queue.clear()
    }

    private fun loop() {
        var safe: SafeAudioTrack? = null
        var openedGen = -1
        var failedKey: Pair<Int, Int>? = null
        var wasAudible = false
        val silence = ShortArray(RATE / 10)
        val scratch = ShortArray(RATE / 10)
        val fadeSamples = RATE / 200
        try {
            while (!stopping) {
                val pcm = queue.poll(100, TimeUnit.MILLISECONDS)
                if (stopping) break
                if (!enabled) {
                    safe?.close(); safe = null; wasAudible = false
                    continue
                }
                if (pcm == null) continue

                val replay = isReplayActive()
                val gen = outputGeneration
                val key = gen to retryToken

                if (safe != null && gen != openedGen) {
                    val preferred = pickSafeAudioOutput(audio)
                    if (preferred == null || preferred.id != safe.device.id) {
                        safe.close(); safe = null; wasAudible = false
                    } else {
                        openedGen = gen
                    }
                }

                if (replay) {
                    val active = safe
                    if (active != null) {
                        val count = minOf(pcm.size, scratch.size)
                        val outPcm = if (wasAudible) {
                            val ramp = minOf(fadeSamples, count)
                            for (i in 0 until ramp) {
                                scratch[i] = (pcm[i] * (ramp - i) / ramp.toFloat()).toInt().toShort()
                            }
                            scratch.fill(0, ramp, count)
                            wasAudible = false
                            scratch
                        } else {
                            silence
                        }
                        val err = active.writeVerified(outPcm, 0, count)
                        if (err != null) {
                            active.close(); safe = null; wasAudible = false
                            failedKey = key
                            onProblem(err)
                        }
                    }
                    continue
                }

                if (safe == null) {
                    if (failedKey == key) continue
                    val out = pickSafeAudioOutput(audio)
                    if (out == null) {
                        failedKey = key
                        onProblem(SafeAudioTrack.NO_SPEAKER)
                        continue
                    }
                    val (opened, err) = SafeAudioTrack.open(out, RATE)
                    if (opened == null) {
                        failedKey = key
                        onProblem(err ?: SafeAudioTrack.REFUSED)
                        continue
                    }
                    if (stopping || !enabled) {
                        opened.close()
                        continue
                    }
                    safe = opened
                    openedGen = gen
                    wasAudible = false
                    queue.clear()
                    if (isReplayActive()) continue
                }

                val active = safe ?: continue
                val count = minOf(pcm.size, scratch.size)
                val outPcm = if (!wasAudible) {
                    pcm.copyInto(scratch, 0, 0, count)
                    val ramp = minOf(fadeSamples, count)
                    for (i in 0 until ramp) {
                        scratch[i] = (scratch[i] * i / ramp.toFloat()).toInt().toShort()
                    }
                    wasAudible = true
                    scratch
                } else {
                    pcm
                }
                val err = active.writeVerified(outPcm, 0, count)
                if (err != null) {
                    active.close(); safe = null; wasAudible = false
                    failedKey = key
                    onProblem(err)
                }
            }
        } catch (e: Exception) {
            if (!stopping) onProblem("Could not play it: ${e.message}")
        } finally {
            safe?.close()
        }
    }
}
