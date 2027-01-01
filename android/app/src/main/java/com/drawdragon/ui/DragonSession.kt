package com.drawdragon.ui

import android.app.Application
import android.net.Uri
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.drawdragon.data.DragonFinder
import java.io.File
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.launch

internal data class Reveal(val x: Float, val y: Float, val radius: Float, val width: Float, val height: Float) {
    companion object {
        fun fromSvg(svg: String): Reveal? {
            val fields = svg.substringBefore('>').substringAfter("data-reveal=\"", "")
                .substringBefore('"').split(' ').mapNotNull { it.toFloatOrNull() }
            if (fields.size != 5 || !fields.all { it.isFinite() } || fields.drop(2).any { it <= 0f }) return null
            return Reveal(fields[0], fields[1], fields[2], fields[3], fields[4])
        }
    }
}

/** Keep the photo, candidate and in-flight search across Activity recreation. */
internal class DragonSession(application: Application) : AndroidViewModel(application) {
    var originalUri by mutableStateOf<Uri?>(null)
        private set
    var resultFile by mutableStateOf<File?>(null)
        private set
    var reveal by mutableStateOf<Reveal?>(null)
        private set
    var classic by mutableStateOf(false)
        private set
    var missed by mutableStateOf(false)
        private set
    var exhausted by mutableStateOf(false)
        private set
    var searching by mutableStateOf(false)
        private set
    var strength by mutableStateOf(1f)
    var showCamera by mutableStateOf(false)
    var message by mutableStateOf<String?>(null)
    private var variant = 0

    fun useImage(uri: Uri) {
        originalUri = uri
        resultFile = null
        variant = 0
        reveal = null
        strength = 1f
        missed = false
        exhausted = false
        classic = false
        message = null
    }

    fun search(useClassic: Boolean) {
        val source = originalUri ?: return
        if (searching || exhausted) return
        viewModelScope.launch {
            searching = true
            message = null
            val attempt = if (classic == useClassic) variant else 0
            try {
                var nextReveal: Reveal? = null
                val generated = DragonFinder.find(getApplication<Application>(), source, attempt, classic = useClassic) {
                    nextReveal = Reveal.fromSvg(it)
                }
                if (generated == null) {
                    missed = true
                    exhausted = useClassic && resultFile == null
                    message = when {
                        exhausted -> "Оба режима не нашли дракона. Выбери другое фото или подойди ближе."
                        resultFile != null -> "В другом режиме дракона найти не удалось."
                        else -> "Связного контура не нашлось. Можно попробовать свободный рисунок."
                    }
                } else {
                    missed = false
                    reveal = nextReveal
                    resultFile = generated
                    variant = attempt + 1
                    classic = useClassic
                    if (strength == 0f) strength = 1f
                }
            } catch (error: CancellationException) {
                throw error
            } catch (error: Exception) {
                message = "Не удалось обработать снимок. Попробуй выбрать другое фото."
            } finally {
                searching = false
            }
        }
    }
}
