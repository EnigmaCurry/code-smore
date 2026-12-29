package com.enigmacurry.code_smore

import android.media.AudioDeviceInfo
import org.junit.Assert.*
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class ReceiveTest {
    @get:Rule val folder = TemporaryFolder()

    private fun copy(vararg tokens: Pair<String, Double>, end: Boolean = false, guess: String = "", wpm: Int? = 20) =
        Copy(tokens.map { Token(it.first, it.second) }, guess, end, true, -20f, Telemetry(wpm = wpm))

    @Test fun `words and when they were keyed`() {
        var t = Transcript().add(copy(" " to 0.9, "D" to 1.0), 100.0, 5_000, 1)
        t = t.add(copy("E" to 1.6, " " to 1.9, guess = "K"), 100.0, 5_000, 1)
        assertTrue(t.open && t.spaced)
        t = t.add(copy("K" to 2.1, end = true), 100.0, 5_000, 1)
        assertFalse(t.open)
        val m = t.messages.single()
        assertEquals("DE K", m.text)
        assertEquals(6_000, m.id)
        assertEquals(101.0, m.words[0].from, 1e-9)
        assertEquals(101.6 + 0.12, m.words[0].to, 1e-9)          // to the end of its last character
        assertEquals(102.1, m.words[1].from, 1e-9)
        assertEquals(20, m.telemetry.wpm)
        t = t.add(copy("E" to 9.0, "E" to 9.2, end = true, wpm = null), 100.0, 5_000, 1)
        assertEquals(listOf("DE K", "EE"), t.messages.map { it.text })
    }

    @Test fun `two stations are in two lanes`() {
        fun say(at: Double, vararg s: Pair<String, Float?>, end: Boolean = false, pitch: Float? = null) =
            Copy(s.mapIndexed { i, t -> Token(t.first, at + i * .3, t.second) }, "X", end, true, -20f, Telemetry(), pitch)
        var t = Transcript()
        fun add(c: Copy) { t = t.add(c, 0.0, 0, 1) }
        add(say(1.0, "K" to 550f, " " to null, "E" to 556f, "E" to 700f, "E" to 550f, pitch = 600f))     // one crackle
        assertEquals(listOf("K EEE"), t.messages.map { it.text })
        assertEquals(1, t.guessLane)
        assertFalse(t.guessGoesOn)
        add(say(5.0, "R" to 600f, "R" to 600f, " " to null, "T" to null, pitch = 600f))
        assertTrue(t.guessGoesOn)
        add(say(9.0, "S" to 553f, end = true))
        add(say(20.0, "U" to 604f, "V" to 550f, "W" to 550f))
        assertEquals(listOf("K EEE" to 0, "RR T" to 1, "S" to 0, "U" to 1, "VW" to 0), t.messages.map { it.text to it.lane })
        assertEquals(t.messages, t.messages.map { Message.parse(org.json.JSONObject(it.toJson().toString())) })
    }

    @Test fun `prosigns are words of their own`() {
        val t = Transcript().add(copy("K" to 1.0, "1" to 1.5, "A" to 2.0, "<SK>" to 2.5, "E" to 3.5, "E" to 3.6), 0.0, 0, 1)
        assertEquals("K1A <SK> EE", t.messages.single().text)
    }

    @Test fun `callsigns`() {
        for (c in listOf("AI7XP", "WA7PGE", "W1AW", "2E0ABC", "9A1AA", "K1A", "W1AW/P", "VE3/W1AW")) assertTrue(c, Word(c, 0.0, 1.0).isCall)
        for (c in listOf("CQ", "599", "5NN", "R~", "73", "<SK>", "QTH", "OREGON", "TU73")) assertFalse(c, Word(c, 0.0, 1.0).isCall)
    }

    @Test fun `what the decoder says`() {
        val c = Copy.parse("""{"tokens":[["C",1.25,656.25],["<BK>",2.5,null]],"guess":"Q","pitch":650.0,"end":false,"signal":true,"level":-20.5,"wpm":18,"snr":20.6,"hz":649.7,"rst":"579","confidence":0.956}""")
        assertEquals(listOf(Token("C", 1.25, 656.25f), Token("<BK>", 2.5)), c.tokens)
        assertEquals(Telemetry(18, 21, 650, "579", 96), c.telemetry)
        val quiet = Copy.parse("""{"tokens":[],"guess":"","pitch":null,"end":true,"signal":false,"level":-100.0,"wpm":null,"snr":null,"hz":null,"rst":null,"confidence":null}""")
        assertEquals(Telemetry(), quiet.telemetry)
    }

    @Test fun `the recording goes round`() {
        val r = Recording(folder.newFile(), 3L * RATE)
        val all = ShortArray(5 * RATE) { (it % 30011).toShort() }
        for (from in all.indices step 1601) all.copyOfRange(from, minOf(from + 1601, all.size)).let { r.write(it) }
        assertEquals(5.0, r.seconds, 1e-9)
        assertArrayEquals(all.copyOfRange(RATE * 5 / 2, RATE * 7 / 2), r.read(2.5, 3.5))
        assertArrayEquals(all.copyOfRange(2 * RATE, RATE * 5 / 2), r.read(1.0, 2.5))        // the first second of it is gone
        assertArrayEquals(all.copyOfRange(RATE * 9 / 2, 5 * RATE), r.read(4.5, 9.0))
        assertNull(r.read(0.5, 1.5))
    }

    @Test fun `bookmarks keep their sound`() {
        val at = File(folder.root, "history")
        val m = Message(7, listOf(Word("CQ", 10.0, 11.0), Word("K", 12.0, 12.5)), 1, Telemetry(20, 15, 700, "599", 99))
        val pcm = ShortArray(3 * RATE) { (it % 1000).toShort() }
        Library(at, keep = 2).run {
            bookmark(m, pcm, 9.5)
            for (id in 10L..14L) add(m.copy(id = id))
        }
        val l = Library(at, keep = 2)
        assertEquals(listOf(14L, 13L, 7L), l.messages.map { it.id })
        val kept = l.get(7)!!
        assertEquals(m.copy(audio = "7.wav", audioFrom = 9.5), kept)
        assertArrayEquals(pcm.copyOfRange(RATE / 2, RATE), l.sound(kept, 10.0, 10.5))
        assertNull(l.sound(l.get(13)!!, 10.0, 10.5))
        l.unbookmark(7)
        assertNull(l.get(7))                // now one of the old ones, which go
        assertFalse(File(at, "7.wav").exists())
        l.delete(14)
        assertEquals(listOf(13L), Library(at).messages.map { it.id })
    }

    @Test fun `a damaged history is not written over`() {
        val at = folder.newFolder("h")
        File(at, "history.json").writeText("[{")
        assertTrue(Library(at).messages.isEmpty())
        assertEquals("[{", File(at, "history.damaged.json").readText())
    }

    @Test fun `a tap finds the signal beside it`() {
        val w = Waterfall()
        val row = ByteArray(Waterfall.WIDTH) { 20 }
        row[Waterfall.column(650f)] = -1        // 255, the brightest
        repeat(50) { w.add(row) }
        assertEquals(650f, w.nearest(675f), 4f)
        assertEquals(900f, w.nearest(900f), 4f)     // nothing there: just where it was tapped
        w.add(ByteArray(Waterfall.WIDTH * 500))     // more than fits
    }

    @Test fun `sim presets match Rust ids and persist cleanly`() {
        assertEquals(SimPreset.Normal, SimPreset.DEFAULT)
        assertEquals(
            listOf(
                Triple(0, "quiet", "Quiet QSO"),
                Triple(1, "normal", "Active band"),
                Triple(2, "busy", "Busy / QRM"),
                Triple(3, "dx", "Weak DX"),
            ),
            SimPreset.entries.map { Triple(it.id, it.key, it.label) },
        )
        for (preset in SimPreset.entries) {
            assertEquals(preset, SimPreset.fromId(preset.id))
            assertEquals(preset, SimPreset.fromKey(preset.key))
            assertEquals(preset, SimPreset.fromKey(preset.key.uppercase()))
        }
        assertEquals(SimPreset.DEFAULT, SimPreset.fromId(-1))
        assertEquals(SimPreset.DEFAULT, SimPreset.fromId(99))
        assertEquals(SimPreset.DEFAULT, SimPreset.fromKey(null))
        assertEquals(SimPreset.DEFAULT, SimPreset.fromKey("unknown"))
    }

    @Test fun `safe output picker rejects USB devices and prefers private listening`() {
        data class FakeOut(val name: String, val type: Int)

        // USB radio adapters must NEVER be selected, even when they are the only outputs.
        val usbOnly = listOf(
            FakeOut("Digirig", AudioDeviceInfo.TYPE_USB_DEVICE),
            FakeOut("USB Headset", AudioDeviceInfo.TYPE_USB_HEADSET),
            FakeOut("USB Accessory", AudioDeviceInfo.TYPE_USB_ACCESSORY),
        )
        assertNull(pickSafeOutput(usbOnly) { it.type })

        // Unrecognized or non-safe types (e.g. earpiece, HDMI) are also rejected.
        assertNull(pickSafeOutput(listOf(FakeOut("Earpiece", AudioDeviceInfo.TYPE_BUILTIN_EARPIECE))) { it.type })

        // Built-in speaker is chosen over any USB adapter.
        val usbAndSpeaker = usbOnly + FakeOut("Speaker", AudioDeviceInfo.TYPE_BUILTIN_SPEAKER)
        assertEquals("Speaker", pickSafeOutput(usbAndSpeaker) { it.type }?.name)

        // Private listening devices beat built-in speaker and USB, in priority order.
        val btAndSpeaker = listOf(
            FakeOut("Digirig", AudioDeviceInfo.TYPE_USB_DEVICE),
            FakeOut("Speaker", AudioDeviceInfo.TYPE_BUILTIN_SPEAKER),
            FakeOut("BT", AudioDeviceInfo.TYPE_BLUETOOTH_A2DP),
        )
        assertEquals("BT", pickSafeOutput(btAndSpeaker) { it.type }?.name)

        val headsetAndBt = btAndSpeaker + FakeOut("Headset", AudioDeviceInfo.TYPE_WIRED_HEADSET)
        assertEquals("Headset", pickSafeOutput(headsetAndBt) { it.type }?.name)

        val phonesAndAll = headsetAndBt + FakeOut("Headphones", AudioDeviceInfo.TYPE_WIRED_HEADPHONES)
        assertEquals("Headphones", pickSafeOutput(phonesAndAll) { it.type }?.name)
    }

    @Test fun `source keys and names cover simulated, system, and hardware devices`() {
        assertEquals("simulated", sourceKey(Source.Simulated))
        assertEquals("Simulated band", sourceName(Source.Simulated))
        assertEquals("system", sourceKey(Source.System))
        assertEquals("System audio", sourceName(Source.System))
        assertEquals("Phone mic", deviceSourceName(AudioDeviceInfo.TYPE_BUILTIN_MIC, "Built-in"))
        assertEquals("USB: Digirig", deviceSourceName(AudioDeviceInfo.TYPE_USB_DEVICE, "Digirig"))
        assertEquals("USB: SignaLink", deviceSourceName(AudioDeviceInfo.TYPE_USB_HEADSET, "SignaLink"))
        assertEquals("Headset mic", deviceSourceName(AudioDeviceInfo.TYPE_WIRED_HEADSET, "Wired"))
    }

    @Test fun `sim deadline pacing compensates drift and clamps long stalls`() {
        assertEquals(1100L to 98L, advanceSimDeadline(1000L, 1002L))
        assertEquals(1100L to 0L, advanceSimDeadline(1000L, 1150L))
        assertEquals(1800L to 0L, advanceSimDeadline(1000L, 1800L))
    }
}
