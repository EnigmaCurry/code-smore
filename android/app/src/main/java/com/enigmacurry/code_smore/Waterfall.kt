package com.enigmacurry.code_smore

import kotlin.math.abs
import kotlin.math.roundToInt

/** The picture: the newest row on top. Only for the UI thread. */
class Waterfall {
    val pixels = IntArray(WIDTH * HEIGHT) { COLORS[0] }
    private val values = ByteArray(WIDTH * HEIGHT)

    /** [rows]: from [Decoder.waterfall]. */
    fun add(rows: ByteArray) {
        val n = rows.size / WIDTH
        val fresh = minOf(n, HEIGHT)
        System.arraycopy(values, 0, values, fresh * WIDTH, (HEIGHT - fresh) * WIDTH)
        System.arraycopy(pixels, 0, pixels, fresh * WIDTH, (HEIGHT - fresh) * WIDTH)
        for (y in 0 until fresh) for (x in 0 until WIDTH) {
            val v = rows[(n - 1 - y) * WIDTH + x]
            values[y * WIDTH + x] = v
            pixels[y * WIDTH + x] = COLORS[v.toInt() and 255]
        }
    }

    /** The strongest signal of the last few seconds close to this pitch. */
    fun nearest(hz: Float): Float {
        val c = column(hz)
        val reach = (NEAR / STEP).roundToInt()
        return pitch(((c - reach).coerceAtLeast(0)..(c + reach).coerceAtMost(WIDTH - 1)).maxWith(
            compareBy({ x -> (0 until HEIGHT / 2).sumOf { y -> values[y * WIDTH + x].toInt() and 255 } }, { x -> -abs(x - c) }),
        ))
    }

    companion object {
        const val WIDTH = Decoder.COLUMNS
        const val HEIGHT = 160                  // eight seconds
        private const val STEP = (Decoder.HIGH - Decoder.LOW) / (WIDTH - 1)
        private const val NEAR = 40f

        fun column(hz: Float) = ((hz - Decoder.LOW) / STEP).roundToInt().coerceIn(0, WIDTH - 1)
        fun pitch(column: Int) = Decoder.LOW + column * STEP

        /** Black, blue, cyan, yellow. */
        private val COLORS = IntArray(256) { i ->
            val stops = listOf(0 to 0x02030F, 70 to 0x0A1E78, 130 to 0x1478DC, 180 to 0x28E6E6, 220 to 0xE6FF32, 256 to 0xFFFFA0)
            val k = stops.indexOfLast { it.first <= i }
            val (a, b) = stops[k] to stops[k + 1]
            val f = (i - a.first).toFloat() / (b.first - a.first)
            fun part(shift: Int): Int {
                val p = a.second shr shift and 255
                val q = b.second shr shift and 255
                return (p + (q - p) * f).toInt() shl shift
            }
            (0xFF shl 24) or part(16) or part(8) or part(0)
        }
    }
}
