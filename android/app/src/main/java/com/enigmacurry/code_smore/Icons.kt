package com.enigmacurry.code_smore

import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.graphics.vector.addPathNodes
import androidx.compose.ui.unit.dp

object Icons {
    private fun icon(path: String, line: Boolean = true): ImageVector = ImageVector.Builder("icon", 24.dp, 24.dp, 24f, 24f).addPath(
        addPathNodes(path),
        fill = if (line) null else SolidColor(Color.White), stroke = if (line) SolidColor(Color.White) else null,
        strokeLineWidth = 1.7f, strokeLineCap = StrokeCap.Round, strokeLineJoin = StrokeJoin.Round,
    ).build()

    val mic = icon("M12,3a3,3 0,0 1,3 3v5a3,3 0,0 1,-6 0v-5a3,3 0,0 1,3 -3zM5.5,11a6.5,6.5 0,0 0,13 0M12,17.5V21M9,21h6")
    val speaker = icon("M4,9.5v5h3.5l5,4.5V5l-5,4.5zM16,9a4.2,4.2 0,0 1,0 6M18.6,6.4a8,8 0,0 1,0 11.2")
    val speakerOff = icon("M4,9.5v5h3.5l5,4.5V5l-5,4.5zM16,9.5l5,5M21,9.5l-5,5")
    val noise = icon("M3,12h2l2,-5l2.5,10l2.5,-11.5l2.5,13l2.5,-9.5l2,3h2")
    val noiseOff = icon("M3,12h2l2,-5l2.5,10l2.5,-11.5l2.5,13l2.5,-9.5l2,3h2M4,4L20,20")
    val down = icon("M7,10l5,5l5,-5")
    val copy = icon("M9,3h10a2,2 0,0 1,2 2v10a2,2 0,0 1,-2 2h-10a2,2 0,0 1,-2 -2v-10a2,2 0,0 1,2 -2zM7,7H5a2,2 0,0 0,-2 2v10a2,2 0,0 0,2 2h10a2,2 0,0 0,2 -2v-2")
    val bookmark = icon("M6,3h12v18l-6,-5l-6,5z")
    val bookmarked = icon("M6,3h12v18l-6,-5l-6,5z", line = false)
    val play = icon("M8,5v14l11,-7z", line = false)
    val stop = icon("M7,7h10v10H7z", line = false)
    val close = icon("M6,6L18,18M18,6L6,18")
    val clock = icon("M12,3a9,9 0,1 1,-0.01 0zM12,7v5l3.5,2")
    val delete = icon("M4,7h16M9,7V4h6v3M6,7l1,14h10l1,-14M10,11v6M14,11v6")
    val receive = icon("M8.5,21L12,11L15.5,21M9.8,17.5h4.4M12,11a1.6,1.6 0,1 0,-0.01 0M8.5,12.5a4.8,4.8 0,0 1,0 -6.5M15.5,6a4.8,4.8 0,0 1,0 6.5M5.8,15a8.5,8.5 0,0 1,0 -11.5M18.2,3.5a8.5,8.5 0,0 1,0 11.5")
    val settings = icon("M12,8.8a3.2,3.2 0,1 1,-0.01 0zM10.3,2.8h3.4l0.6,2.6l1.9,1.1l2.6,-0.8l1.7,3l-2,1.8v2.2l2,1.8l-1.7,3l-2.6,-0.8l-1.9,1.1l-0.6,2.6h-3.4l-0.6,-2.6l-1.9,-1.1l-2.6,0.8l-1.7,-3l2,-1.8v-2.2l-2,-1.8l1.7,-3l2.6,0.8l1.9,-1.1z")
}
