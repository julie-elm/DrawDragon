package com.drawdragon

import android.app.Activity
import android.app.Instrumentation
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Rect
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Debug
import android.os.SystemClock
import android.system.Os
import android.system.OsConstants
import androidx.exifinterface.media.ExifInterface
import com.drawdragon.data.DragonFinder
import com.drawdragon.data.ImageProcessor
import com.drawdragon.data.ResultStore
import kotlinx.coroutines.runBlocking
import java.io.File
import java.io.IOException
import kotlin.math.abs

/** Test the installed application without opening the user's media or sending anything. */
internal fun Instrumentation.runPhoneCheck() {
    val app = targetContext
    val tmp = File.createTempFile("dd-test-", ".tmp", app.cacheDir).apply {
        check(delete() && mkdir())
    }
    val created = mutableListOf<File>()
    var total = 0
    var failures = 0

    fun stage(name: String, body: () -> String) {
        val start = SystemClock.elapsedRealtime()
        val detail = try {
            body()
        } catch (e: Exception) {
            failures++
            android.util.Log.e("DrawDragonTest", name, e)
            "FAILED ${e.javaClass.simpleName}"
        }
        total++
        sendStatus(0, Bundle().apply {
            putString("step", "$name | $detail | ${SystemClock.elapsedRealtime() - start} ms")
            putInt("pssAfterKiB", Debug.getPss().toInt())
        })
    }

    fun sample(name: String): Uri {
        val file = File(tmp, name)
        if (!file.exists()) {
            context.assets.open(name).use { input ->
                file.outputStream().use { output -> input.copyTo(output) }
            }
        }
        return Uri.fromFile(file)
    }

    fun find(photo: Uri, variant: Int = 0, classic: Boolean = false): File? {
        return runBlocking { DragonFinder.find(app, photo, variant, classic) }?.also { created.add(it) }
    }

    fun verifyPng(file: File): String {
        val meta = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeFile(file.path, meta)
        check(meta.outMimeType == "image/png" && meta.outWidth == 1024 && meta.outHeight == 683)
        return "${meta.outWidth}x${meta.outHeight} PNG"
    }

    var mountain: File? = null
    var coffee: File? = null
    try {
        stage("device") {
            "${Build.MANUFACTURER} ${Build.MODEL} | Android ${Build.VERSION.RELEASE} | " +
                "${Build.SUPPORTED_ABIS.first()} | page ${Os.sysconf(OsConstants._SC_PAGESIZE)}"
        }
        stage("first mountain") {
            val file = checkNotNull(find(sample("03_mountain.jpg")))
            mountain = file
            verifyPng(file)
        }
        stage("coffee") {
            val file = checkNotNull(find(sample("02_coffee.jpg")))
            coffee = file
            verifyPng(file)
        }
        stage("coffee repeat") {
            val next = checkNotNull(find(sample("02_coffee.jpg"), 1))
            check(!next.readBytes().contentEquals(checkNotNull(coffee).readBytes()))
            "different " + verifyPng(next)
        }
        stage("circuit") {
            find(sample("01_circuit.jpg"))?.let { verifyPng(it) } ?: "no contour"
        }
        stage("classic mountain") {
            verifyPng(checkNotNull(find(sample("03_mountain.jpg"), classic = true)))
        }
        stage("export at 50 percent") {
            val uri = sample("03_mountain.jpg")
            val full = checkNotNull(mountain)
            val half = runBlocking { ResultStore.withStrength(app, uri, full, .5f) }
            created.add(half)
            val original = ImageProcessor.decode(app, uri)
            val a = BitmapFactory.decodeFile(full.path)
            val b = BitmapFactory.decodeFile(half.path)
            try {
                var marks = 0
                for (y in 0 until original.height step 3) for (x in 0 until original.width step 3) {
                    val src = Color.green(original.getPixel(x, y))
                    val dst = Color.green(a.getPixel(x, y))
                    val mid = Color.green(b.getPixel(x, y))
                    if (abs(src - dst) > 24) marks++
                    check(abs(mid * 2 - src - dst) <= 5)
                }
                check(marks > 100)
            } finally {
                original.recycle()
                a.recycle()
                b.recycle()
            }
            val share = ResultStore.shareIntent(app, half)
            check(share.action == Intent.ACTION_SEND && share.type == "image/png")
            val local = checkNotNull(share.clipData).getItemAt(0).uri
            check(local.scheme == "content")
            check(app.contentResolver.openInputStream(local)?.use { it.read() } == 137)
            verifyPng(half) + " | readable content URI"
        }
        stage("gallery round trip") {
            val png = checkNotNull(mountain)
            val uri = runBlocking { ResultStore.saveToGallery(app, png) }
            try {
                check(app.contentResolver.getType(uri) == "image/png")
                val saved = app.contentResolver.openInputStream(uri)?.use { it.readBytes() }
                check(png.readBytes().contentEquals(saved))
                val decoded = ImageProcessor.decode(app, uri)
                try {
                    check(decoded.width == 1024 && decoded.height == 683)
                } finally {
                    decoded.recycle()
                }
                "identical PNG via MediaStore"
            } finally {
                // Remove only the new entry returned by our own export.
                check(app.contentResolver.delete(uri, null, null) == 1)
            }
        }
        stage("blank") {
            val blank = File(tmp, "blank.png")
            val bitmap = Bitmap.createBitmap(640, 480, Bitmap.Config.ARGB_8888)
            try {
                bitmap.eraseColor(Color.GRAY)
                blank.outputStream().use { check(bitmap.compress(Bitmap.CompressFormat.PNG, 100, it)) }
            } finally {
                bitmap.recycle()
            }
            check(find(Uri.fromFile(blank)) == null)
            "no contour"
        }
        stage("corrupt") {
            val bad = File(tmp, "bad.jpg").apply { writeText("broken JPEG") }
            try {
                find(Uri.fromFile(bad))
                error("Unexpected acceptance")
            } catch (_: IOException) {
                "rejected"
            }
        }
        stage("large rotated JPEG") {
            val source = ImageProcessor.decode(app, sample("03_mountain.jpg"))
            val rotated = File(tmp, "rotated.jpg")
            try {
                writeRotated(source, rotated)
                val decoded = ImageProcessor.decode(app, Uri.fromFile(rotated))
                try {
                    check(decoded.width == source.width && decoded.height == source.height)
                    var sum = 0
                    var n = 0
                    for (y in 20 until decoded.height step 27) for (x in 20 until decoded.width step 27) {
                        sum += abs(Color.green(source.getPixel(x, y)) - Color.green(decoded.getPixel(x, y)))
                        n++
                    }
                    check(sum.toDouble() / n < 15)
                } finally {
                    decoded.recycle()
                }
            } finally {
                source.recycle()
            }
            val output = checkNotNull(find(Uri.fromFile(rotated)))
            "2732x4096 EXIF 6 -> " + verifyPng(output)
        }
        stage("mountain after errors") {
            val next = checkNotNull(find(sample("03_mountain.jpg")))
            val first = BitmapFactory.decodeFile(checkNotNull(mountain).path)
            val last = BitmapFactory.decodeFile(next.path)
            try {
                check(first.sameAs(last))
            } finally {
                first.recycle()
                last.recycle()
            }
            "same pixels"
        }
    } finally {
        created.forEach { it.delete() }
        tmp.listFiles()?.forEach { it.delete() }
        tmp.delete()
    }
    finish(if (failures == 0) Activity.RESULT_OK else Activity.RESULT_CANCELED, Bundle().apply {
        putInt("total", total)
        putInt("failures", failures)
    })
}

private fun writeRotated(source: Bitmap, file: File) {
    val w = source.width * 4
    val h = source.height * 4
    val photo = Bitmap.createBitmap(h, w, Bitmap.Config.ARGB_8888)
    try {
        Canvas(photo).apply {
            translate(0f, w.toFloat())
            rotate(-90f)
            drawBitmap(source, null, Rect(0, 0, w, h), null)
        }
        file.outputStream().use { check(photo.compress(Bitmap.CompressFormat.JPEG, 90, it)) }
    } finally {
        photo.recycle()
    }
    ExifInterface(file).apply {
        setAttribute(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_ROTATE_90.toString())
        saveAttributes()
    }
}
