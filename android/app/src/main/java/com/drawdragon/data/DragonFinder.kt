package com.drawdragon.data

import android.content.Context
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

    suspend fun find(
        context: Context,
        source: Uri,
        variant: Int,
        classic: Boolean = false,
        onDrawing: ((String) -> Unit)? = null,
    ): File? = withContext(Dispatchers.Default) {
        lock.withLock {
            if (!Python.isStarted()) {
                Python.start(AndroidPlatform(context.applicationContext))
            }
            val bitmap = ImageProcessor.decode(context, source)
            try {
                val module = Python.getInstance().getModule("mobile")
                val pixels = IntArray(bitmap.width * bitmap.height)
                bitmap.getPixels(pixels, 0, bitmap.width, 0, 0, bitmap.width, bitmap.height)
                val paths = module.callAttr(
                    "find_dragon", pixels, bitmap.width, bitmap.height, variant, classic
                ).toString()
                ensureActive()
                if (paths.isEmpty()) return@withLock null
                onDrawing?.invoke(paths)

                SVG.getFromString(paths).renderToCanvas(Canvas(bitmap))
                ResultStore.saveGenerated(context, bitmap)
            } finally {
                bitmap.recycle()
            }
        }
    }
}
