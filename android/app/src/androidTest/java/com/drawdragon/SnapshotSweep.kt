package com.drawdragon

import android.app.Activity
import android.app.Instrumentation
import android.net.Uri
import android.os.Bundle
import android.os.SystemClock
import com.drawdragon.data.DragonFinder
import kotlinx.coroutines.runBlocking
import java.io.File

/** Run the real, offline image pipeline on a directory supplied to the test device. */
class SnapshotSweep : Instrumentation() {
    private var directory = "sweep"
    private var phoneCheck = false

    override fun onCreate(arguments: Bundle?) {
        super.onCreate(arguments)
        phoneCheck = arguments?.getString("phoneCheck") == "1"
        arguments?.getString("dataset")?.let {
            require(it.matches(Regex("[a-zA-Z0-9_-]+")))
            directory = it
        }
        start()
    }

    override fun onStart() {
        if (phoneCheck) {
            runPhoneCheck()
            return
        }
        val context = targetContext
        val root = File(context.getExternalFilesDir(null), directory)
        val inputs = File(root, "photos").listFiles().orEmpty()
            .filter { it.isFile && it.extension.lowercase() in setOf("jpg", "jpeg", "png") }
            .sortedBy { it.name }
        val output = File(root, "results")
        if (inputs.isEmpty() || !output.mkdirs()) {
            finish(Activity.RESULT_CANCELED, Bundle().apply {
                putString("error", "Provide photos in $directory/photos and a fresh $directory/results path")
            })
            return
        }

        var failures = 0
        File(output, "report.tsv").bufferedWriter().use { report ->
            report.appendLine("source\tstatus\tms\tsubject\tfamily\tpose\tcandidates\treveal\tprofile\tneck")
            inputs.forEachIndexed { index, photo ->
                val start = SystemClock.elapsedRealtime()
                var details = "\t\t\t\t\t\t"
                val status = try {
                    val result = runBlocking {
                        DragonFinder.find(context, Uri.fromFile(photo), 0) { svg ->
                            val header = svg.substringBefore('>')
                            val fields = listOf("subject", "family", "pose", "candidates", "reveal", "profile", "neck")
                            details = fields.joinToString("\t") {
                                header.substringAfter("data-$it=\"", "").substringBefore('"')
                            }
                        }
                    }
                    if (result == null) {
                        "miss"
                    } else {
                        result.copyTo(File(output, "${photo.name}.png"))
                        result.delete()
                        "drawn"
                    }
                } catch (error: Exception) {
                    android.util.Log.e("SnapshotSweep", "Processing failed for ${photo.name}", error)
                    failures++
                    "error:${error.javaClass.simpleName}"
                }
                report.appendLine("${photo.name}\t$status\t${SystemClock.elapsedRealtime() - start}\t$details")
                report.flush()
                if ((index + 1) % 20 == 0) {
                    sendStatus(0, Bundle().apply { putInt("processed", index + 1) })
                }
            }
        }
        finish(if (failures == 0) Activity.RESULT_OK else Activity.RESULT_CANCELED, Bundle().apply {
            putInt("total", inputs.size)
            putInt("failures", failures)
        })
    }
}
