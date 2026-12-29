package com.drawdragon.data

import android.content.ClipData
import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.graphics.BitmapFactory
import android.net.Uri
import android.provider.MediaStore
import androidx.core.content.FileProvider
import com.drawdragon.BuildConfig
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.io.IOException

object ResultStore {
    fun newImageFile(context: Context, extension: String = "jpg"): File {
        val directory = File(context.cacheDir, "shared").apply { mkdirs() }
        return File.createTempFile("dragon_", ".$extension", directory)
    }

    fun saveGenerated(context: Context, bytes: ByteArray): File {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(bytes, 0, bytes.size, bounds)
        if (bounds.outWidth <= 0 || bounds.outHeight <= 0) {
            throw IOException("Server returned an invalid image")
        }
        val extension = when (bounds.outMimeType) {
            "image/png" -> "png"
            "image/jpeg" -> "jpg"
            else -> throw IOException("Unsupported image format")
        }
        return newImageFile(context, extension).apply { writeBytes(bytes) }
    }

    private fun mimeType(file: File) = if (file.extension == "png") "image/png" else "image/jpeg"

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
