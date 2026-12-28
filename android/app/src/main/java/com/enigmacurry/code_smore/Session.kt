package com.enigmacurry.code_smore

import android.annotation.SuppressLint
import android.app.Application
import android.app.NotificationManager
import android.content.Context
import android.media.AudioAttributes
import android.media.AudioDeviceCallback
import android.media.AudioDeviceInfo
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioPlaybackCaptureConfiguration
import android.media.AudioRecord
import android.media.MediaRecorder
import android.media.projection.MediaProjection
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.os.Process
import android.os.SystemClock
import androidx.annotation.RequiresApi
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.core.content.edit
import java.io.File
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import kotlin.concurrent.thread

/** A piece of what was received, chosen for playing. */
data class Clip(val message: Message, val word: Word?, val pcm: ShortArray) {
    val title get() = word?.text ?: message.text
    val seconds get() = pcm.size.toFloat() / RATE
}

/** Where the sound comes from. */
sealed interface Source {
    data class Device(val info: AudioDeviceInfo) : Source
    /** What the other apps play. Android asks the user each time. */
    data object System : Source
}

/** Everything the screens show. Its state, and all that is not private, is for the UI thread. */
class Session(private val app: Application) {
    private val audio = app.getSystemService(AudioManager::class.java)
    private val notifications = app.getSystemService(NotificationManager::class.java)
    private val prefs = app.getSharedPreferences("settings", Context.MODE_PRIVATE)
    private val ui = Handler(Looper.getMainLooper())
    private val run = System.currentTimeMillis()
    private val recording = Recording(File(app.cacheDir, "recording.pcm"))
    private val library = Library(File(app.filesDir, "history"))
    private var receiving: Receiving? = null

    val player = Player(app) { problem = it }
    val waterfall = Waterfall()
    /** Changes with the waterfall. */
    var rows by mutableIntStateOf(0); private set

    var live by mutableStateOf(false); private set
    var started by mutableLongStateOf(0L); private set          // elapsed real time
    var problem by mutableStateOf<String?>(null)
    var transcript by mutableStateOf(Transcript()); private set
    var telemetry by mutableStateOf(Telemetry()); private set
    var signal by mutableStateOf(false); private set
    var level by mutableFloatStateOf(-100f); private set
    /** The pitch that is locked, or null. */
    var lock by mutableStateOf<Float?>(null); private set
    var history by mutableStateOf(library.messages); private set
    /** Bookmarked before they are complete: to be bookmarked again, whole, when they are. */
    var pending by mutableStateOf(setOf<Long>()); private set
    var clip by mutableStateOf<Clip?>(null); private set

    var sources by mutableStateOf(listOf<Source>()); private set
    var source by mutableStateOf<Source?>(null); private set

    private var widthState by mutableIntStateOf(prefs.getInt("width", 120))
    var width: Int
        get() = widthState
        set(v) { widthState = v; prefs.edit { putInt("width", v) } }
    private var sizeState by mutableIntStateOf(prefs.getInt("size", 22))
    var textSize: Int
        get() = sizeState
        set(v) { sizeState = v; prefs.edit { putInt("size", v) } }

    private var screenOnState by mutableStateOf(prefs.getBoolean("screenOn", true))
    var keepScreenOn: Boolean
        get() = screenOnState
        set(v) { screenOnState = v; prefs.edit { putBoolean("screenOn", v) } }
    private var smallWindowState by mutableStateOf(prefs.getBoolean("smallWindow", true))
    /** Show the copy over other apps, when the app is left while receiving. */
    var smallWindow: Boolean
        get() = smallWindowState
        set(v) { smallWindowState = v; prefs.edit { putBoolean("smallWindow", v) } }
    /** The app is in sight. */
    var visible = false

    private val devices = object : AudioDeviceCallback() {
        override fun onAudioDevicesAdded(added: Array<AudioDeviceInfo>) = findSources()
        override fun onAudioDevicesRemoved(removed: Array<AudioDeviceInfo>) = findSources()
    }

    init {
        audio.registerAudioDeviceCallback(devices, ui)
        findSources()
    }

    // -- where the sound comes from --

    private fun findSources() {
        val devices = audio.getDevices(AudioManager.GET_DEVICES_INPUTS).filter { it.type in SOURCES }.distinctBy { it.type to it.productName.toString() }
            .sortedBy { SOURCES.indexOf(it.type) }.map(Source::Device)
        sources = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) devices + Source.System else devices
        if (live) return                    // what it listens to does not change by itself
        val wanted = prefs.getString("source", null)
        source = sources.firstOrNull { key(it) == wanted } ?: sources.firstOrNull { it is Source.Device && it.info.type in USB } ?: sources.firstOrNull()
    }

    private fun key(s: Source) = when (s) {
        is Source.Device -> "${s.info.type} ${s.info.productName}"
        Source.System -> "system"
    }

    fun name(s: Source) = when {
        s !is Source.Device -> "System audio"
        s.info.type == AudioDeviceInfo.TYPE_BUILTIN_MIC -> "Phone mic"
        s.info.type in USB -> "USB: ${s.info.productName}"
        else -> "Headset mic"
    }

    /** Stops receiving; the caller may start again. */
    fun choose(s: Source) {
        prefs.edit { putString("source", key(s)) }
        stop()
        source = s
    }

    /** Is a sound adapter, perhaps of a radio, where the phone's sound goes? */
    fun playsToAdapter() = audio.getDevices(AudioManager.GET_DEVICES_OUTPUTS).any { it.type in USB }

    /** With an adapter plugged in, a notification of the phone can key the radio, unless Do Not Disturb is on. */
    fun mayKeyRadio() = playsToAdapter() &&
        notifications.currentInterruptionFilter == NotificationManager.INTERRUPTION_FILTER_ALL

    // -- receiving --

    /** The caller has the permission to record. */
    fun start() {
        val from = source as? Source.Device ?: return run { problem = "No microphone or adapter" }
        begin(from) { open(from.info) }
        if (live) ReceiveService.start(app)
    }

    /** By [ReceiveService], which Android wants to be running before it gives out the [projection]. */
    @RequiresApi(Build.VERSION_CODES.Q)
    fun startSystem(projection: MediaProjection) {
        projection.registerCallback(object : MediaProjection.Callback() {
            override fun onStop() { if (live && source == Source.System) stop("Android ended the capture of system audio") }
        }, ui)
        begin(Source.System) { open(projection) }
        if (live) receiving?.projection = projection else projection.stop()
    }

    private fun begin(from: Source, open: () -> AudioRecord?) {
        if (live) return
        val record = try { open() } catch (_: Exception) { null } ?: return run { problem = "Android would not let the app record from ${name(from)}" }
        problem = null
        live = true
        started = SystemClock.elapsedRealtime()
        receiving = Receiving(record, from).also { it.begin() }
    }

    fun stop(why: String? = null) {
        if (live) {
            ReceiveService.stop(app)
            if (why != null && !visible) ReceiveService.tell(app, why)
        }
        val was = receiving
        was?.stopping = true
        receiving = null
        live = false; signal = false; level = -100f
        was?.projection?.stop()
        if (why != null) problem = why
        findSources()
    }

    fun lock(hz: Float?) { lock = hz }

    @SuppressLint("MissingPermission")
    @RequiresApi(Build.VERSION_CODES.Q)
    private fun open(projection: MediaProjection): AudioRecord? {
        val what = AudioPlaybackCaptureConfiguration.Builder(projection)
            .addMatchingUsage(AudioAttributes.USAGE_MEDIA).addMatchingUsage(AudioAttributes.USAGE_GAME).addMatchingUsage(AudioAttributes.USAGE_UNKNOWN)
            .excludeUid(Process.myUid())            // a replay was received before
            .build()
        val format = AudioFormat.Builder().setSampleRate(RATE).setEncoding(AudioFormat.ENCODING_PCM_16BIT).setChannelMask(AudioFormat.CHANNEL_IN_MONO).build()
        val record = AudioRecord.Builder().setAudioPlaybackCaptureConfig(what).setAudioFormat(format).setBufferSizeInBytes(RATE * 2).build()
        record.startRecording()
        if (record.recordingState == AudioRecord.RECORDSTATE_RECORDING) return record
        record.release()
        return null
    }

    @SuppressLint("MissingPermission")
    private fun open(from: AudioDeviceInfo): AudioRecord? {
        // without the noise reduction and gain control meant for voices
        val raw = audio.getProperty(AudioManager.PROPERTY_SUPPORT_AUDIO_SOURCE_UNPROCESSED) == "true"
        val mono = AudioFormat.CHANNEL_IN_MONO
        val bits = AudioFormat.ENCODING_PCM_16BIT
        val buffer = maxOf(AudioRecord.getMinBufferSize(RATE, mono, bits), RATE * 2)     // a second
        val record = AudioRecord(if (raw) MediaRecorder.AudioSource.UNPROCESSED else MediaRecorder.AudioSource.VOICE_RECOGNITION, RATE, mono, bits, buffer)
        if (record.state == AudioRecord.STATE_INITIALIZED && record.setPreferredDevice(from)) {
            record.startRecording()
            if (record.recordingState == AudioRecord.RECORDSTATE_RECORDING) return record
        }
        record.release()
        return null
    }

    /** From one press of Start to its end. One thread takes in the sound, so that none is lost while the other decodes. */
    private inner class Receiving(val record: AudioRecord, val from: Source) {
        var projection: MediaProjection? = null
        private val type = (from as? Source.Device)?.info?.type
        @Volatile var stopping = false
        private val pieces = LinkedBlockingQueue<ShortArray>()
        private val offset = recording.seconds
        private val epoch = System.currentTimeMillis()

        fun begin() {
            thread(name = "record") { takeIn() }
            thread(name = "decode") { decode() }
        }

        private fun fail(why: String) {
            stopping = true
            ui.post { if (receiving === this) stop(why) }
        }

        private fun takeIn() {
            var n = 0
            while (!stopping) {
                val piece = ShortArray(PIECE)
                val got = record.read(piece, 0, PIECE)
                if (got < 0) { fail("The sound stopped (error $got)"); break }
                pieces += if (got == PIECE) piece else piece.copyOf(got)
                // unplugged, Android goes on with the phone's microphone: not what was asked for
                if (type != null && ++n % 5 == 0 && record.routedDevice.let { it != null && it.type != type }) {
                    fail("${name(from)} is gone, or Android does not let the app listen to it")
                }
                if (pieces.size > 300) fail("This phone is too slow to decode")
            }
            try { record.stop() } catch (_: IllegalStateException) {}
            record.release()
        }

        private fun decode() {
            var handle = 0L
            var locked: Pair<Float, Int>? = null
            try {
                handle = Decoder.open(RATE)
                while (!stopping) {
                    val first = pieces.poll(200, TimeUnit.MILLISECONDS) ?: continue
                    // all that has come in: when behind, larger pieces take less work
                    val all = mutableListOf(first).also { pieces.drainTo(it) }
                    val pcm = ShortArray(all.sumOf { it.size })
                    all.fold(0) { at, p -> p.copyInto(pcm, at); at + p.size }
                    recording.write(pcm)
                    // the microphone hears what the phone plays: that was received before
                    if (type == AudioDeviceInfo.TYPE_BUILTIN_MIC && SystemClock.elapsedRealtime() < player.audibleUntil) pcm.fill(0)
                    val want = lock?.let { it to width }
                    if (want != locked) { Decoder.lock(handle, want?.first ?: 0f, (want?.second ?: 0).toFloat()); locked = want }
                    val copy = Copy.parse(Decoder.push(handle, pcm, pcm.size))
                    val picture = Decoder.waterfall(handle)
                    ui.post { show(copy, picture) }
                }
            } catch (e: IllegalStateException) {
                fail("The decoder failed: ${e.message}")
            } catch (_: UnsatisfiedLinkError) {
                fail("The decoder does not run on this phone")
            } catch (e: java.io.IOException) {
                fail("Could not keep the recording: ${e.message}")
            } finally {
                if (handle != 0L) try { Copy.parse(Decoder.close(handle)).let { ui.post { take(it.copy(end = true)) } } } catch (_: IllegalStateException) {}
            }
        }

        private fun show(copy: Copy, picture: ByteArray) {
            take(copy)
            waterfall.add(picture)
            rows++
            if (receiving !== this) return
            signal = copy.signal
            level = copy.level
            if (copy.telemetry.wpm != null || copy.telemetry.hz != null) telemetry = copy.telemetry
        }

        private fun take(copy: Copy) {
            val was = transcript
            val now = was.add(copy, offset, epoch, run)
            transcript = now
            // those that were open, or are new, and are not open any more
            val open = if (now.open) now.messages.last() else null
            val before = was.messages.lastOrNull()?.id ?: 0
            for (m in now.messages) if (m !== open && (m.id > before || was.open && m.id == before)) complete(m)
            if (open != null && copy.tokens.isNotEmpty()) saveOpen(open)
        }
    }

    private var saved = 0L

    /** While it is being received, so that it is not lost if the app is killed. */
    private fun saveOpen(message: Message) {
        val now = SystemClock.elapsedRealtime()
        if (now - saved < 10_000) return
        saved = now
        save(message)
    }

    /** With the sound of an earlier bookmark, if it has one. */
    private fun save(message: Message) {
        val was = library.get(message.id)
        keep { library.add(message.copy(audio = was?.audio, audioFrom = was?.audioFrom ?: 0.0)) }
    }

    private fun complete(message: Message) {
        save(message)
        if (message.id in pending) {
            pending = pending - message.id
            bookmark(message)
        }
    }

    // -- bookmarks and replay --

    fun isBookmarked(m: Message) = m.id in pending || history.any { it.id == m.id && it.audio != null }

    fun toggleBookmark(m: Message) {
        val open = transcript.open && transcript.messages.lastOrNull()?.id == m.id
        if (isBookmarked(m)) {
            pending = pending - m.id
            keep { library.unbookmark(m.id) }
        } else {
            if (open) pending = pending + m.id
            bookmark(m)
        }
    }

    private fun bookmark(m: Message) {
        val from = maxOf(0.0, m.words.first().from - MARGIN)
        val pcm = if (m.run == run) recording.read(from, m.words.last().to + MARGIN) else null
        if (pcm == null) problem = GONE else keep { library.bookmark(m, pcm, from) }
    }

    fun delete(m: Message) {
        if (clip?.message?.id == m.id) closeClip()
        keep { library.delete(m.id) }
    }

    private fun keep(change: () -> Unit) {
        try { change() } catch (e: java.io.IOException) { problem = "Could not save: ${e.message}" }
        history = library.messages
    }

    fun hasSound(m: Message) = m.run == run || library.get(m.id)?.audio != null

    fun clearCopy() { transcript = if (transcript.open) transcript.copy(messages = transcript.messages.takeLast(1)) else Transcript() }

    /** A word of a message, or all of it. */
    fun replay(message: Message, word: Word? = null) {
        val from = (word ?: message.words.first()).from - BEFORE
        val to = (word ?: message.words.last()).to + BEFORE
        val pcm = library.get(message.id)?.let { library.sound(it, from, to) } ?: if (message.run == run) recording.read(from, to) else null
        if (pcm == null) { problem = GONE; return }
        clip = Clip(message, word, pcm).also { player.play(it.pcm) }
    }

    fun playClip() { if (player.playing) player.stop() else clip?.let { player.play(it.pcm) } }

    fun closeClip() { player.stop(); clip = null }

    private companion object {
        const val PIECE = RATE / 10
        const val MARGIN = 0.5
        const val BEFORE = 0.08
        const val GONE = "The sound of this one is gone: only bookmarks keep theirs"
        val USB = listOf(AudioDeviceInfo.TYPE_USB_DEVICE, AudioDeviceInfo.TYPE_USB_HEADSET, AudioDeviceInfo.TYPE_USB_ACCESSORY)
        val SOURCES = listOf(AudioDeviceInfo.TYPE_BUILTIN_MIC, AudioDeviceInfo.TYPE_WIRED_HEADSET) + USB
    }
}
