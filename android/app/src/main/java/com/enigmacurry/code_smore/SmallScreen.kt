package com.enigmacurry.code_smore

import androidx.compose.foundation.layout.*
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.dp

private const val LETTERS = 22      // on a line, however large the window is

/** Only the text, for the small window over other apps: the newest at the bottom. */
@Composable
fun SmallScreen(session: Session) = BoxWithConstraints(Modifier.fillMaxSize().padding(6.dp).clipToBounds(), Alignment.BottomStart) {
    val size = with(LocalDensity.current) { (maxWidth / (LETTERS * 0.61f)).toSp() }
    val copy = session.transcript
    val text = buildAnnotatedString {
        for ((i, m) in copy.messages.takeLast(3).withIndex()) {
            if (i > 0) append("\n")
            for ((k, w) in m.words.takeLast(40).withIndex()) {
                if (k > 0) append(" ")
                withStyle(SpanStyle(if (w.isCall) CYAN else laneColor(m.lane))) { append(w.text) }
            }
        }
        if (copy.guess.isNotBlank()) {
            val goesOn = copy.guessGoesOn
            if (!goesOn && copy.messages.isNotEmpty()) append("\n") else if (copy.spaced) append(" ")
            withStyle(SpanStyle(laneColor(copy.guessLane).copy(alpha = .5f))) { append(if (goesOn) copy.guess else copy.guess.trim()) }
        }
        if (!session.live) withStyle(SpanStyle(AMBER)) { append(if (length > 0) "\nStopped" else "Stopped") }
        else if (length == 0) withStyle(SpanStyle(DIM)) { append("Listening…") }
        else append(cursor)
    }
    Text(text, Modifier.fillMaxWidth().wrapContentHeight(Alignment.Bottom, unbounded = true), fontFamily = FontFamily.Monospace, fontSize = size, lineHeight = size * 1.25f)
}
