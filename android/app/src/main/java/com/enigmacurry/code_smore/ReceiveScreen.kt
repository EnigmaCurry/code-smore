package com.enigmacurry.code_smore

import android.content.ClipData
import android.graphics.Bitmap
import android.os.SystemClock
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.*
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.ClipEntry
import androidx.compose.ui.platform.LocalClipboard
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlin.math.abs
import kotlin.math.roundToInt

@Composable
fun ReceiveScreen(session: Session, toggle: () -> Unit) {
    var settings by remember { mutableStateOf(false) }
    Column(Modifier.fillMaxSize()) {
        Header(session.live, toggle) { settings = true }
        HorizontalDivider(color = LINE)
        SourceRow(session, toggle)
        HorizontalDivider(color = LINE)
        WaterfallView(session)
        HorizontalDivider(color = LINE)
        TelemetryRow(session)
        HorizontalDivider(color = LINE)
        LiveCopy(session, toggle, Modifier.weight(1f))
    }
    if (settings) SettingsDialog(session) { settings = false }
}

@Composable
private fun Header(live: Boolean, toggle: () -> Unit, settings: () -> Unit) {
    Row(Modifier.fillMaxWidth().padding(start = 14.dp, end = 4.dp), verticalAlignment = Alignment.CenterVertically) {
        Canvas(Modifier.size(38.dp, 8.dp)) {        // R, for Roger
            val y = size.height / 2
            val w = 7.dp.toPx()
            drawCircle(GREEN, w / 2, Offset(w / 2, y))
            drawLine(GREEN, Offset(size.width * .37f, y), Offset(size.width * .63f, y), w, StrokeCap.Round)
            drawCircle(GREEN, w / 2, Offset(size.width - w / 2, y))
        }
        Text("Code-Smore", Modifier.weight(1f).padding(start = 14.dp), fontSize = 22.sp, fontWeight = FontWeight.Bold)
        Row(
            Modifier.clip(RoundedCornerShape(20.dp)).border(1.dp, if (live) GREEN.copy(alpha = .5f) else LINE, RoundedCornerShape(20.dp))
                .clickable(onClick = toggle).padding(horizontal = 14.dp, vertical = 8.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            if (live) Box(Modifier.size(10.dp).background(Color(0xFF2BEF4B), CircleShape)) else Icon(Icons.play, null, Modifier.size(16.dp))
            Text(if (live) "LIVE" else "START", Modifier.padding(start = 7.dp), color = if (live) GREEN else Color.White, fontWeight = FontWeight.Medium)
        }
        IconButton(settings) { Icon(Icons.settings, "Settings") }
    }
}

@Composable
private fun SourceRow(session: Session, toggle: () -> Unit) {
    var open by remember { mutableStateOf(false) }
    var now by remember { mutableLongStateOf(SystemClock.elapsedRealtime()) }
    var warn by remember { mutableStateOf<String?>(null) }
    LaunchedEffect(Unit) { while (true) { now = SystemClock.elapsedRealtime(); 
        warn = when {
            session.source == Source.System && session.playsToAdapter() -> "Unplug the USB adapter: the sound of other apps goes to it, and can key the radio."
            session.mayKeyRadio() -> "Turn on Do Not Disturb: a sound of the phone can go to the USB adapter and key the radio."
            else -> null
        }
        delay(500)
     } }
    Row(Modifier.fillMaxWidth().padding(horizontal = 12.dp), verticalAlignment = Alignment.CenterVertically) {
        Box(Modifier.weight(1f)) {
            Row(Modifier.clickable { open = true }.padding(vertical = 9.dp), verticalAlignment = Alignment.CenterVertically) {
                val sourceIcon = when (session.source) {
                    Source.System -> Icons.speaker
                    Source.Simulated -> Icons.receive
                    else -> Icons.mic
                }
                Icon(sourceIcon, null, Modifier.size(20.dp))
                Text(session.source?.let(session::name) ?: "No microphone", Modifier.weight(1f, fill = false).padding(start = 8.dp), maxLines = 1, overflow = TextOverflow.Ellipsis)
                Icon(Icons.down, "Choose", Modifier.size(20.dp))
            }
            DropdownMenu(open, { open = false }) {
                for (s in session.sources) DropdownMenuItem({ Text(session.name(s)) }, {
                    open = false
                    val again = session.live
                    session.choose(s)
                    if (again) toggle()
                })
            }
        }
        if (session.live) {
            Level(session.level)
            Box(Modifier.padding(start = 12.dp, end = 7.dp).size(9.dp).background(Color(0xFFFF4B4B), CircleShape))
            val s = (now - session.started).coerceAtLeast(0) / 1000
            Text("%02d:%02d:%02d".format(s / 3600, s / 60 % 60, s % 60), fontFamily = FontFamily.Monospace)
        }
    }
    if (session.source == Source.Simulated) {
        SimControls(session)
    }
    warn?.let { Text(
        it, Modifier.fillMaxWidth().background(Color(0xFF3A2A08)).padding(horizontal = 14.dp, vertical = 6.dp), color = AMBER, fontSize = 13.sp,
    ) }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun SimControls(session: Session) {
    Row(
        Modifier.fillMaxWidth().padding(start = 12.dp, end = 4.dp, bottom = 6.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        FlowRow(
            Modifier.weight(1f),
            horizontalArrangement = Arrangement.spacedBy(6.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            for (preset in SimPreset.entries) {
                val selected = session.simPreset == preset
                Text(
                    preset.label,
                    Modifier
                        .clip(RoundedCornerShape(14.dp))
                        .background(if (selected) Color(0xFF1C3326) else Color.Transparent)
                        .border(1.dp, if (selected) GREEN.copy(alpha = .5f) else LINE, RoundedCornerShape(14.dp))
                        .clickable { session.simPreset = preset }
                        .padding(horizontal = 10.dp, vertical = 5.dp),
                    color = if (selected) GREEN else DIM,
                    fontSize = 12.sp,
                    fontWeight = if (selected) FontWeight.Medium else FontWeight.Normal,
                    maxLines = 1,
                )
            }
        }
        IconButton({ session.simSound = !session.simSound }) {
            Icon(
                if (session.simSound) Icons.speaker else Icons.speakerOff,
                if (session.simSound) "Mute simulated band" else "Unmute simulated band",
                tint = if (session.simSound) GREEN else DIM,
            )
        }
        IconButton({ session.simNoise = !session.simNoise }) {
            Icon(
                if (session.simNoise) Icons.noise else Icons.noiseOff,
                if (session.simNoise) "Disable noise floor" else "Enable noise floor",
                tint = if (session.simNoise) GREEN else DIM,
            )
        }
    }
}

/** Of the sound: too quiet at the left, too loud when red. */
@Composable
private fun Level(db: Float) = Canvas(Modifier.size(44.dp, 6.dp)) {
    drawRoundRect(LINE, cornerRadius = CornerRadius(3.dp.toPx()))
    drawRoundRect(if (db > -6) Color(0xFFFF4B4B) else GREEN, size = Size(size.width * ((db + 70) / 70).coerceIn(0f, 1f), size.height), cornerRadius = CornerRadius(3.dp.toPx()))
}

@Composable
private fun WaterfallView(session: Session) {
    val measurer = rememberTextMeasurer()
    val bitmap = remember { Bitmap.createBitmap(Waterfall.WIDTH, Waterfall.HEIGHT, Bitmap.Config.ARGB_8888) }
    val image = remember { bitmap.asImageBitmap() }
    fun x(hz: Float, width: Float) = (hz - Decoder.LOW) / (Decoder.HIGH - Decoder.LOW) * width
    val label = TextStyle(color = Color.White, fontSize = 12.sp)
    val lock = session.lock
    val hz = lock ?: session.telemetry.hz?.toFloat()?.takeIf { session.signal }
    Canvas(Modifier.fillMaxWidth().height(34.dp)) {
        for (f in 300..1200 step 100) {
            val at = x(f.toFloat(), size.width)
            val t = measurer.measure(if (f == 1200) "Hz" else "$f", label)
            drawText(t, topLeft = Offset((at - t.size.width / 2).coerceIn(3f, size.width - t.size.width - 3f), 2f))
            drawLine(Color.White, Offset(at, size.height - 7.dp.toPx()), Offset(at, size.height), 1.dp.toPx())
        }
        if (hz != null) {
            val at = x(hz, size.width)
            val w = 6.dp.toPx()
            drawPath(Path().apply { moveTo(at - w, size.height - 1.7f * w); lineTo(at + w, size.height - 1.7f * w); lineTo(at, size.height); close() }, AMBER)
        }
    }
    Canvas(
        Modifier.fillMaxWidth().height(150.dp).pointerInput(Unit) {
            detectTapGestures { p ->
                val at = Decoder.LOW + p.x / size.width * (Decoder.HIGH - Decoder.LOW)
                val now = session.lock
                session.lock(if (now != null && abs(now - at) < maxOf(session.width / 2f, 40f)) null else session.waterfall.nearest(at))
            }
        },
    ) {
        session.rows        // drawn again when this changes
        bitmap.setPixels(session.waterfall.pixels, 0, Waterfall.WIDTH, 0, 0, Waterfall.WIDTH, Waterfall.HEIGHT)
        drawImage(image, dstOffset = IntOffset.Zero, dstSize = IntSize(size.width.roundToInt(), size.height.roundToInt()), filterQuality = FilterQuality.Low)
        val chosen = session.lock
        if (chosen == null) {
            if (session.live) drawText(measurer.measure("Tap a signal to lock on to it", TextStyle(color = Color.White.copy(alpha = .75f), fontSize = 12.sp)), topLeft = Offset(8.dp.toPx(), size.height - 20.dp.toPx()))
        } else {
            val half = x(Decoder.LOW + session.width / 2f, size.width)
            val at = x(chosen, size.width)
            for (side in listOf(at - half, at + half)) drawLine(CYAN, Offset(side, 0f), Offset(side, size.height), 1.5f.dp.toPx())
            val t = measurer.measure("${chosen.roundToInt()} Hz  ×", TextStyle(color = AMBER, fontSize = 13.sp, fontFamily = FontFamily.Monospace))
            val pad = 6.dp.toPx()
            val box = Size(t.size.width + 2 * pad, t.size.height + pad)
            val left = if (at + half + pad + box.width < size.width) at + half + pad else at - half - pad - box.width
            val top = size.height * .72f - box.height / 2
            drawRoundRect(BACK.copy(alpha = .85f), Offset(left, top), box, CornerRadius(pad))
            drawRoundRect(AMBER, Offset(left, top), box, CornerRadius(pad), style = Stroke(1.dp.toPx()))
            drawText(t, topLeft = Offset(left + pad, top + pad / 2))
        }
    }
}

@Composable
private fun TelemetryRow(session: Session) {
    val t = session.telemetry
    Row(Modifier.fillMaxWidth().height(IntrinsicSize.Min).padding(vertical = 7.dp)) {
        val values = listOf(
            "SPEED" to t.wpm?.let { "$it WPM" }, "SNR" to t.snr?.let { "%+d dB".format(it) }, "RST" to t.rst, "CONF" to t.confidence?.let { "$it%" },
        )
        for ((i, v) in values.withIndex()) {
            if (i > 0) VerticalDivider(color = LINE)
            Column(Modifier.weight(1f).padding(start = 12.dp)) {
                Text(v.first, color = DIM, fontSize = 11.sp)
                Text(v.second ?: "–", fontFamily = FontFamily.Monospace, fontSize = 18.sp, maxLines = 1, color = if (session.signal) Color.White else DIM)
            }
        }
    }
}

@Composable
private fun LiveCopy(session: Session, toggle: () -> Unit, modifier: Modifier) {
    val copy = session.transcript
    val clipboard = LocalClipboard.current
    val scope = rememberCoroutineScope()
    val list = rememberLazyListState()
    val lanes = copy.messages.any { it.lane != 0 }
    var follow by remember { mutableStateOf(true) }
    // the newest stays in sight, unless one has scrolled back
    LaunchedEffect(list.isScrollInProgress) { if (!list.isScrollInProgress) follow = !list.canScrollForward }
    LaunchedEffect(copy) { if (follow && copy.messages.isNotEmpty()) list.scrollToItem(copy.messages.size, 0) }
    Column(modifier.fillMaxWidth()) {
        Row(Modifier.padding(start = 14.dp), verticalAlignment = Alignment.CenterVertically) {
            Text("Live copy", Modifier.weight(1f), fontSize = 19.sp, fontWeight = FontWeight.Bold)
            val chosen = session.clip?.message?.takeIf { c -> copy.messages.any { it.id == c.id } }?.let { c -> copy.messages.first { it.id == c.id } } ?: copy.messages.lastOrNull()
            if (copy.messages.isNotEmpty()) TextButton({ session.clearCopy() }) { Text("Clear", color = DIM) }
            IconButton({
                val text = copy.messages.joinToString("\n") { CLOCK.format(Date(it.id)) + (if (lanes && it.pitch != null) "  ${it.pitch.roundToInt()} Hz" else "") + "  " + it.text }
                scope.launch { clipboard.setClipEntry(ClipEntry(ClipData.newPlainText("CW", text))) }
            }, enabled = copy.messages.isNotEmpty()) { Icon(Icons.copy, "Copy the text") }
            IconButton({ chosen?.let(session::toggleBookmark) }, enabled = chosen != null) {
                val on = chosen != null && session.isBookmarked(chosen)
                Icon(if (on) Icons.bookmarked else Icons.bookmark, "Bookmark", tint = if (on) AMBER else LocalContentColor.current)
            }
        }
        HorizontalDivider(Modifier.padding(horizontal = 12.dp), color = LINE)
        if (copy.messages.isEmpty() && copy.guess.isBlank()) Column(Modifier.fillMaxSize().padding(24.dp), Arrangement.Center, Alignment.CenterHorizontally) {
            Text(
                when {
                    session.source == Source.Simulated && !session.live -> "Practice with a built-in CW band: multiple stations, QSB fading, and realistic QSOs. Tap a signal on the waterfall to lock on. Needs no microphone permission."
                    session.source == Source.System && !session.live -> "Copy what another app plays, such as a web receiver in the browser. Android asks for your consent; only the sound is taken."
                    session.source == Source.System && session.level < -95 -> "No sound yet. Play something in another app. Some apps do not let their sound be captured."
                    session.live -> "Listening…"
                    else -> "Hold the phone near a radio, or plug in a USB sound adapter."
                },
                color = DIM,
            )
            if (!session.live) Button(toggle, Modifier.padding(top = 14.dp)) { Text("START RECEIVING") }
        }
        LazyColumn(Modifier.fillMaxSize(), list, contentPadding = PaddingValues(horizontal = 14.dp, vertical = 8.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
            items(copy.messages, key = { it.id }) { m ->
                val open = copy.open && m === copy.messages.last()
                Lane(m.lane, lanes) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Text(CLOCK.format(Date(m.id)), color = DIM, fontFamily = FontFamily.Monospace, fontSize = 14.sp)
                        if (lanes && m.pitch != null) Text("${m.pitch.roundToInt()} Hz", Modifier.padding(start = 10.dp), color = laneColor(m.lane).copy(alpha = .7f), fontSize = 13.sp)
                        if (session.isBookmarked(m)) Icon(Icons.bookmarked, "Bookmarked", Modifier.padding(start = 8.dp).size(14.dp), tint = AMBER)
                    }
                    Words(session, m, session.textSize, if (open) (if (copy.guessGoesOn) copy.guess else "") else null, copy.spaced, cursor = copy.guessGoesOn)
                }
            }
            // what may still change, before there is anything that will not; and something to scroll down to
            item {
                if (!copy.guessGoesOn && copy.guess.isNotBlank()) Lane(copy.guessLane, lanes || copy.guessLane != 0) {
                    Text(AnnotatedString(copy.guess.trim()) + cursor, color = laneColor(copy.guessLane).copy(alpha = .5f), fontFamily = FontFamily.Monospace, fontSize = session.textSize.sp)
                } else Spacer(Modifier.height(1.dp))
            }
        }
    }
}

/** A space with a color: the block character is of another font, and taller. */
val cursor = AnnotatedString("\u00a0", SpanStyle(background = GREEN))
val CLOCK = SimpleDateFormat("HH:mm:ss", Locale.US)

fun laneColor(lane: Int) = if (lane == 0) GREEN else PEACH

/** The two stations of a contact apart, as in a chat. [on]: there are two. */
@Composable
private fun Lane(lane: Int, on: Boolean, content: @Composable ColumnScope.() -> Unit) {
    if (!on) return Column(content = content)
    Row(Modifier.fillMaxWidth().height(IntrinsicSize.Min).padding(start = if (lane == 0) 0.dp else 36.dp, end = if (lane == 0) 36.dp else 0.dp)) {
        Box(Modifier.fillMaxHeight().width(3.dp).background(laneColor(lane).copy(alpha = .6f), RoundedCornerShape(2.dp)))
        Column(Modifier.weight(1f).padding(start = 8.dp), content = content)
    }
}

/** Tap one to hear it. [guess]: what may come next, dim, if this message is still being received. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
fun Words(session: Session, m: Message, size: Int, guess: String? = null, spaced: Boolean = false, cursor: Boolean = true) {
    val end = if (cursor) com.enigmacurry.code_smore.cursor else AnnotatedString("")
    val color = laneColor(m.lane)
    val dim = SpanStyle(color = color.copy(alpha = .5f))
    // the guess may go on with the last word, or begin a new one
    val joined = if (guess == null || spaced || guess.startsWith(" ")) "" else guess.substringBefore(' ')
    val rest = guess?.drop(joined.length)?.trim() ?: ""
    FlowRow {
        for ((i, w) in m.words.withIndex()) {
            val chosen = session.clip?.let { it.message.id == m.id && it.word?.from == w.from } == true
            Text(
                buildAnnotatedString {
                    append(w.text)
                    if (i == m.words.lastIndex) {
                        withStyle(dim) { append(joined) }
                        if (guess != null && rest.isEmpty()) append(end)
                    }
                },
                Modifier.clip(RoundedCornerShape(6.dp)).background(if (chosen) CYAN.copy(alpha = .25f) else Color.Transparent)
                    .clickable { session.replay(m, w) }.padding(horizontal = (size * .3f).dp, vertical = 2.dp),
                color = if (w.isCall) CYAN else color, fontFamily = FontFamily.Monospace, fontSize = size.sp,
            )
        }
        if (rest.isNotEmpty()) Text(AnnotatedString(rest) + end, Modifier.padding(horizontal = (size * .3f).dp, vertical = 2.dp), color = dim.color, fontFamily = FontFamily.Monospace, fontSize = size.sp)
    }
}

@Composable
fun PlayerBar(session: Session, clip: Clip) {
    val bars = remember(clip) {
        val peak = clip.pcm.maxOf { abs(it.toInt()) }.coerceAtLeast(1)
        List(BARS) { i ->
            val from = i * clip.pcm.size / BARS
            val to = ((i + 1) * clip.pcm.size / BARS).coerceAtLeast(from + 1).coerceAtMost(clip.pcm.size)
            (from until to).maxOf { abs(clip.pcm[it].toInt()) }.toFloat() / peak
        }
    }
    Row(
        Modifier.fillMaxWidth().padding(8.dp).background(PANEL, RoundedCornerShape(12.dp)).border(1.dp, LINE, RoundedCornerShape(12.dp)).padding(8.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        FilledIconButton({ session.playClip() }, Modifier.size(48.dp)) { Icon(if (session.player.playing) Icons.stop else Icons.play, if (session.player.playing) "Stop" else "Play") }
        Column(Modifier.weight(1f).padding(horizontal = 12.dp)) {
            Row {
                Text(clip.title, Modifier.weight(1f, fill = false), color = if (clip.word?.isCall != false) CYAN else GREEN, fontFamily = FontFamily.Monospace, maxLines = 1, overflow = TextOverflow.Ellipsis)
                Text("%.1f s".format(clip.seconds), Modifier.padding(start = 14.dp), color = DIM)
            }
            Canvas(Modifier.fillMaxWidth().height(28.dp).padding(top = 4.dp)) {
                val step = size.width / BARS
                for ((i, b) in bars.withIndex()) {
                    val h = (b * size.height).coerceAtLeast(2.dp.toPx())
                    val past = !session.player.playing || i < session.player.progress * BARS
                    drawLine(if (past) GREEN else GREEN.copy(alpha = .35f), Offset((i + .5f) * step, (size.height - h) / 2), Offset((i + .5f) * step, (size.height + h) / 2), step * .55f, StrokeCap.Round)
                }
            }
        }
        IconButton({ session.closeClip() }) { Icon(Icons.close, "Close") }
    }
}

private const val BARS = 70

@Composable
private fun SettingsDialog(session: Session, close: () -> Unit) = AlertDialog(
    close, containerColor = PANEL, title = { Text("Settings") }, confirmButton = { TextButton(close) { Text("Done") } },
    text = {
        Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
            Text("How much a lock lets through")
            Choice(listOf(80, 120, 200), session.width, { "$it Hz" }) { session.width = it }
            Text("Size of the copy")
            Choice(listOf(18, 22, 28), session.textSize, { mapOf(18 to "Small", 22 to "Medium", 28 to "Large").getValue(it) }) { session.textSize = it }
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text("Keep the screen on while receiving", Modifier.weight(1f))
                Switch(session.keepScreenOn, { session.keepScreenOn = it })
            }
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text("Show the copy in a small window over other apps", Modifier.weight(1f))
                Switch(session.smallWindow, { session.smallWindow = it })
            }
            Text(
                "Code-Smore ${BuildConfig.VERSION_NAME}. Everything is decoded on this phone; nothing is sent anywhere. " +
                    "The last hour of sound is kept while the app runs, and bookmarks keep theirs.\n\ngithub.com/EnigmaCurry/code-smore, MIT license",
                Modifier.padding(top = 10.dp), color = DIM, fontSize = 13.sp,
            )
        }
    },
)

@Composable
private fun Choice(values: List<Int>, chosen: Int, name: (Int) -> String, choose: (Int) -> Unit) = Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
    for (v in values) FilterChip(v == chosen, { choose(v) }, { Text(name(v)) })
}
