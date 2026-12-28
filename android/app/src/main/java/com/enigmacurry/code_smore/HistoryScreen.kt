package com.enigmacurry.code_smore

import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

private val DAY = SimpleDateFormat("EEE d MMM, HH:mm:ss", Locale.US)

@Composable
fun HistoryScreen(session: Session) {
    var only by rememberSaveable { mutableStateOf(false) }
    var deleting by remember { mutableStateOf<Message?>(null) }
    val shown = if (only) session.history.filter { it.audio != null } else session.history
    Column(Modifier.fillMaxSize()) {
        Row(Modifier.padding(horizontal = 14.dp, vertical = 6.dp), Arrangement.spacedBy(8.dp), Alignment.CenterVertically) {
            Text("History", Modifier.weight(1f), fontSize = 22.sp, fontWeight = FontWeight.Bold)
            FilterChip(!only, { only = false }, { Text("All") })
            FilterChip(only, { only = true }, { Text("Bookmarks") })
        }
        HorizontalDivider(color = LINE)
        if (shown.isEmpty()) Text(
            if (only) "No bookmarks yet. A bookmark keeps the sound of a transmission, to practice with." else "Nothing received yet.",
            Modifier.padding(24.dp), color = DIM,
        )
        LazyColumn(Modifier.fillMaxSize()) {
            items(shown, key = { it.id }) { m ->
                Column(Modifier.padding(start = 14.dp, top = 6.dp, bottom = 6.dp)) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        val t = m.telemetry
                        Column(Modifier.weight(1f)) {
                            Text(DAY.format(Date(m.id)), color = DIM, fontSize = 13.sp)
                            Text(listOfNotNull((m.pitch?.let(Math::round) ?: t.hz)?.let { "$it Hz" }, t.wpm?.let { "$it WPM" }, t.rst?.let { "RST $it" }).joinToString("  "), color = DIM, fontSize = 12.sp)
                        }
                        if (session.hasSound(m)) IconButton({ session.replay(m) }) { Icon(Icons.play, "Play all of it", tint = GREEN) }
                        if (session.hasSound(m)) IconButton({ session.toggleBookmark(m) }) {
                            Icon(if (m.audio != null) Icons.bookmarked else Icons.bookmark, "Bookmark", tint = if (m.audio != null) AMBER else DIM)
                        }
                        IconButton({ deleting = m }) { Icon(Icons.delete, "Delete", tint = DIM) }
                    }
                    Words(session, m, 17)
                }
                HorizontalDivider(color = LINE)
            }
        }
    }
    deleting?.let { m ->
        AlertDialog({ deleting = null }, containerColor = PANEL, title = { Text("Delete this?") },
            text = { Text(m.text.take(200) + if (m.audio != null) "\n\nIts recording is deleted too." else "") },
            confirmButton = { TextButton({ session.delete(m); deleting = null }) { Text("Delete") } },
            dismissButton = { TextButton({ deleting = null }) { Text("Keep") } })
    }
}
