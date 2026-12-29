package com.enigmacurry.code_smore

import android.Manifest
import android.app.PictureInPictureParams
import android.content.pm.PackageManager
import android.content.res.Configuration
import android.media.projection.MediaProjectionConfig
import android.media.projection.MediaProjectionManager
import android.os.Build
import android.os.Bundle
import android.util.Rational
import android.view.WindowManager
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat

val BACK = Color(0xFF0B0C0E)
val PANEL = Color(0xFF15181B)
val LINE = Color(0xFF34383C)
val GREEN = Color(0xFF90F5B0)
/** The other station of a contact. */
val PEACH = Color(0xFFFFC59A)
val CYAN = Color(0xFF22E5F5)
val AMBER = Color(0xFFFFB31A)
val DIM = Color(0xFF9AA0A6)

class MainActivity : ComponentActivity() {
    private val session get() = (application as App).session
    private var small by mutableStateOf(false)
    private val askToRecord = registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { yes ->
        // without the other one, for notifications, it works too
        if (yes[Manifest.permission.RECORD_AUDIO] == true) begin() else session.problem = "Android has not allowed this app to record: allow the microphone in its settings"
    }

    private val askForSystem = registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { answer ->
        val grant = answer.data
        if (answer.resultCode == RESULT_OK && grant != null) ReceiveService.start(this, grant)
        else session.problem = "System audio needs your consent each time. Only the sound is taken, not the picture"
    }

    /** There is the permission to record. */
    private fun begin() {
        if (session.source != Source.System) return session.start()
        val manager = getSystemService(MediaProjectionManager::class.java)
        askForSystem.launch(
            // of everything: the sound of one app would be the only other choice
            if (Build.VERSION.SDK_INT >= 34) manager.createScreenCaptureIntent(MediaProjectionConfig.createConfigForDefaultDisplay())
            else manager.createScreenCaptureIntent(),
        )
    }

    private fun toggle() {
        if (session.live) session.stop()
        else if (session.source == Source.Simulated) session.startSimulated()
        else if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) begin()
        else askToRecord.launch(
            listOfNotNull(Manifest.permission.RECORD_AUDIO, if (Build.VERSION.SDK_INT >= 33) Manifest.permission.POST_NOTIFICATIONS else null).toTypedArray(),
        )
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val dark = SystemBarStyle.dark(android.graphics.Color.TRANSPARENT)
        enableEdgeToEdge(dark, dark)
        setContent {
            MaterialTheme(darkColorScheme(primary = GREEN, onPrimary = BACK, background = BACK, surface = BACK, onSurface = Color.White, surfaceVariant = PANEL, onSurfaceVariant = DIM, secondaryContainer = Color(0xFF1C3326), onSecondaryContainer = GREEN)) {
                Surface(Modifier.fillMaxSize(), color = BACK) {
                    var tab by rememberSaveable { mutableIntStateOf(0) }
                    if (small) SmallScreen(session) else Main(session, ::toggle, tab) { tab = it }
                }
            }
            LaunchedEffect(session.live, session.smallWindow) { smallWindow() }
            LaunchedEffect(session.live, session.keepScreenOn) {
                val on = WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON
                if (session.live && session.keepScreenOn) window.addFlags(on) else window.clearFlags(on)
            }
        }
    }

    /** Tells Android whether to make a small window of the app when it is left. */
    private fun smallWindow(): PictureInPictureParams? {
        if (!packageManager.hasSystemFeature(PackageManager.FEATURE_PICTURE_IN_PICTURE)) return null
        val params = PictureInPictureParams.Builder().setAspectRatio(Rational(2, 1))
        if (Build.VERSION.SDK_INT >= 31) params.setAutoEnterEnabled(session.live && session.smallWindow).setSeamlessResizeEnabled(false)
        return params.build().also(::setPictureInPictureParams)
    }

    override fun onUserLeaveHint() {
        super.onUserLeaveHint()
        if (Build.VERSION.SDK_INT < 31 && session.live && session.smallWindow) smallWindow()?.let(::enterPictureInPictureMode)
    }

    override fun onPictureInPictureModeChanged(isInPictureInPictureMode: Boolean, newConfig: Configuration) {
        super.onPictureInPictureModeChanged(isInPictureInPictureMode, newConfig)
        small = isInPictureInPictureMode
    }

    override fun onStart() {
        super.onStart()
        session.visible = true
    }

    /** Receiving goes on: see [ReceiveService]. */
    override fun onStop() {
        session.visible = false
        session.player.stop()
        super.onStop()
    }
}

@Composable
private fun Main(session: Session, toggle: () -> Unit, tab: Int, select: (Int) -> Unit) {
    Column(Modifier.fillMaxSize().safeDrawingPadding()) {
        Box(Modifier.weight(1f)) { if (tab == 0) ReceiveScreen(session, toggle) else HistoryScreen(session) }
        session.problem?.let { text ->
            Row(Modifier.fillMaxWidth().background(Color(0xFF3A2A08)).padding(start = 14.dp), verticalAlignment = Alignment.CenterVertically) {
                Text(text, Modifier.weight(1f).padding(vertical = 8.dp), color = AMBER, fontSize = 14.sp)
                IconButton({ session.problem = null }) { Icon(Icons.close, "Dismiss", tint = AMBER) }
            }
        }
        session.clip?.let { PlayerBar(session, it) }
        HorizontalDivider(color = LINE)
        Row(Modifier.fillMaxWidth().padding(6.dp), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            Tab(Icons.receive, "Receive", tab == 0, Modifier.weight(1f)) { select(0) }
            Tab(Icons.clock, "History", tab == 1, Modifier.weight(1f)) { select(1) }
        }
    }
}

@Composable
private fun Tab(icon: ImageVector, name: String, on: Boolean, modifier: Modifier, select: () -> Unit) {
    Column(
        modifier.clip(RoundedCornerShape(14.dp)).background(if (on) Color(0xFF1C3326) else Color.Transparent).clickable(onClick = select).padding(vertical = 7.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        Icon(icon, null, tint = if (on) GREEN else Color.White)
        Text(name, color = if (on) GREEN else Color.White, fontSize = 13.sp)
    }
}
