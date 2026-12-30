package com.drawdragon.data

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.net.Uri
import com.caverock.androidsvg.SVG
import com.chaquo.python.Python
import com.chaquo.python.android.AndroidPlatform
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.File

object DragonFinder {
    private val lock = Mutex()

    suspend fun find(context: Context, source: Uri, variant: Int): File? = withContext(Dispatchers.Default) {
        lock.withLock {
            if (!Python.isStarted()) {
                Python.start(AndroidPlatform(context.applicationContext))
            }
            val bitmap = ImageProcessor.decode(context, source)
            try {
                val module = Python.getInstance().getModule("mobile")
                val paths = module.callAttr(
                    "find_dragon", luminance(bitmap), bitmap.width, bitmap.height, variant
                ).toString()
                ensureActive()
                if (paths.isEmpty()) return@withLock null

                SVG.getFromString(paths).renderToCanvas(Canvas(bitmap))
                ResultStore.saveGenerated(context, bitmap)
            } finally {
                bitmap.recycle()
            }
        }
    }

    private fun luminance(bitmap: Bitmap): ByteArray {
        val result = ByteArray(bitmap.width * bitmap.height)
        val row = IntArray(bitmap.width)
        for (y in 0 until bitmap.height) {
            bitmap.getPixels(row, 0, row.size, 0, y, row.size, 1)
            for (x in row.indices) {
                val pixel = row[x]
                val r = (pixel shr 16) and 255
                val g = (pixel shr 8) and 255
                val b = pixel and 255
                result[y * row.size + x] = ((19595 * r + 38470 * g + 7471 * b + 32768) shr 16).toByte()
            }
        }
        return result
    }
}
