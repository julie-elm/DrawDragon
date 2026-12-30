package com.drawdragon.data

import android.content.ClipData
import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Paint
import android.net.Uri
import android.provider.MediaStore
import androidx.core.content.FileProvider
import com.drawdragon.BuildConfig
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.io.IOException
import kotlin.math.roundToInt

object ResultStore {
    fun newImageFile(context: Context, extension: String = "jpg"): File {
        val directory = File(context.cacheDir, "shared").apply { mkdirs() }
        return File.createTempFile("dragon_", ".$extension", directory)
    }

    fun saveGenerated(context: Context, bitmap: Bitmap): File {
        val file = newImageFile(context, "png")
        try {
            file.outputStream().use { output ->
                if (!bitmap.compress(Bitmap.CompressFormat.PNG, 100, output)) {
                    throw IOException("Не удалось сохранить рисунок")
                }
            }
            return file
        } catch (error: Exception) {
            file.delete()
            throw error
        }
    }

    private fun mimeType(file: File) = if (file.extension == "png") "image/png" else "image/jpeg"

    suspend fun withStrength(context: Context, original: Uri, rendered: File, strength: Float): File =
        withContext(Dispatchers.IO) {
            if (strength >= 1f) return@withContext rendered
            val base = ImageProcessor.decode(context, original)
            try {
                val ink = BitmapFactory.decodeFile(rendered.absolutePath) ?: throw IOException("Missing sketch")
                try {
                    require(ink.width == base.width && ink.height == base.height)
                    val paint = Paint().apply { alpha = (255 * strength.coerceIn(0f, 1f)).roundToInt() }
                    Canvas(base).drawBitmap(ink, 0f, 0f, paint)
                    saveGenerated(context, base)
                } finally {
                    ink.recycle()
                }
            } finally {
                base.recycle()
            }
        }

    suspend fun saveToGallery(context: Context, source: File): Uri = withContext(Dispatchers.IO) {
        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, "DrawDragon-${System.currentTimeMillis()}.${source.extension}")
            put(MediaStore.Images.Media.MIME_TYPE, mimeType(source))
            put(MediaStore.Images.Media.RELATIVE_PATH, "Pictures/DrawDragon")
            put(MediaStore.Images.Media.IS_PENDING, 1)
        }
        val resolver = context.contentResolver
        val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
            ?: throw IOException("Cannot create gallery entry")
        try {
            resolver.openOutputStream(uri)?.use { output ->
                source.inputStream().use { it.copyTo(output) }
            } ?: throw IOException("Cannot write image to gallery")
            resolver.update(uri, ContentValues().apply {
                put(MediaStore.Images.Media.IS_PENDING, 0)
            }, null, null)
            uri
        } catch (error: Exception) {
            resolver.delete(uri, null, null)
            throw error
        }
    }

    fun shareIntent(context: Context, image: File): Intent {
        val uri = FileProvider.getUriForFile(
            context,
            "${BuildConfig.APPLICATION_ID}.fileprovider",
            image,
        )
        return Intent(Intent.ACTION_SEND).apply {
            type = mimeType(image)
            putExtra(Intent.EXTRA_STREAM, uri)
            clipData = ClipData.newRawUri("DrawDragon", uri)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
    }
}
