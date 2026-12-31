package com.drawdragon.ui

import android.Manifest
import android.content.Intent
import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.LinearOutSlowInEasing
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.gestures.detectTransformGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Slider
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.draw.drawWithContent
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.BlendMode
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.CompositingStrategy
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import coil3.compose.AsyncImage
import com.drawdragon.data.DragonFinder
import com.drawdragon.data.ResultStore
import java.io.File
import kotlin.math.roundToInt
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

private data class Reveal(val x: Float, val y: Float, val radius: Float, val width: Float, val height: Float) {
    companion object {
        fun fromSvg(svg: String): Reveal? {
            val fields = svg.substringBefore('>').substringAfter("data-reveal=\"", "")
                .substringBefore('"').split(' ').mapNotNull { it.toFloatOrNull() }
            if (fields.size != 5 || !fields.all { it.isFinite() } || fields.drop(2).any { it <= 0f }) return null
            return Reveal(fields[0], fields[1], fields[2], fields[3], fields[4])
        }
    }
}

@Composable
private fun ResultImage(file: File, reveal: Reveal?, replay: Int, opacity: Float) {
    val progress = remember(file) { Animatable(if (reveal == null) 1f else 0f) }
    var loaded by remember(file) { mutableStateOf(false) }
    LaunchedEffect(file, loaded, replay) {
        if (reveal != null && loaded) {
            progress.snapTo(0f)
            progress.animateTo(1f, tween(1450, easing = LinearOutSlowInEasing))
        }
    }
    AsyncImage(
        model = file,
        contentDescription = "Дракон",
        onSuccess = { loaded = true },
        alpha = opacity,
        contentScale = ContentScale.Fit,
        // Mask only the result layer. The original, gallery export and share file are unchanged.
        modifier = Modifier.fillMaxSize()
            .graphicsLayer {
                compositingStrategy = if (progress.value < 1f) CompositingStrategy.Offscreen
                    else CompositingStrategy.Auto
            }
            .drawWithContent {
                val t = progress.value
                if (reveal == null || t >= 1f) {
                    drawContent()
                } else if (t > 0f) {
                    drawContent()
                    val fit = minOf(size.width / reveal.width, size.height / reveal.height)
                    val center = Offset(
                        size.width * 0.5f + (reveal.x - reveal.width * 0.5f) * fit,
                        size.height * 0.5f + (reveal.y - reveal.height * 0.5f) * fit,
                    )
                    val brush = Brush.radialGradient(
                        0f to Color.Black, 0.75f to Color.Black, 1f to Color.Transparent,
                        center = center, radius = maxOf(1f, reveal.radius * fit * t / 0.75f),
                    )
                    drawRect(brush, blendMode = BlendMode.DstIn)
                }
            },
    )
}

@Composable
fun DragonScreen() {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    var originalUri by remember { mutableStateOf<Uri?>(null) }
    var resultFile by remember { mutableStateOf<File?>(null) }
    var variant by remember { mutableStateOf(0) }
    var held by remember { mutableStateOf(false) }
    var reveal by remember { mutableStateOf<Reveal?>(null) }
    var replay by remember(resultFile) { mutableStateOf(0) }
    var strength by remember { mutableStateOf(1f) }
    var missed by remember { mutableStateOf(false) }
    var classic by remember { mutableStateOf(false) }
    var showCamera by remember { mutableStateOf(false) }
    var busy by remember { mutableStateOf(false) }
    var message by remember { mutableStateOf<String?>(null) }

    var zoom by remember(resultFile) { mutableStateOf(1f) }
    var displacement by remember(resultFile) { mutableStateOf(Offset.Zero) }

    fun zoomAt(view: IntSize, pivot: Offset, pan: Offset, target: Float) {
        val scale = target.coerceIn(1f, 4f)
        val center = Offset(view.width / 2f, view.height / 2f)
        val anchor = pivot - center
        val shifted = anchor + (displacement - anchor) * (scale / zoom) + pan
        val limit = center * (scale - 1f)
        displacement = Offset(
            shifted.x.coerceIn(-limit.x, limit.x),
            shifted.y.coerceIn(-limit.y, limit.y),
        )
        zoom = scale
    }

    fun useImage(uri: Uri) {
        originalUri = uri
        resultFile = null
        variant = 0
        held = false
        strength = 1f
        missed = false
        classic = false
        message = null
    }

    val galleryLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.PickVisualMedia(),
    ) { uri ->
        uri?.let(::useImage)
    }
    val cameraPermission = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission(),
    ) { granted ->
        if (granted) showCamera = true else message = "Без разрешения камера недоступна"
    }

    if (showCamera) {
        CameraScreen(
            onClose = { showCamera = false },
            onCaptured = { uri ->
                useImage(uri)
                showCamera = false
            },
        )
        return
    }

    fun search(useClassic: Boolean) {
        val source = originalUri ?: return
        scope.launch {
            busy = true
            message = null
            val attempt = if (classic == useClassic) variant else 0
            try {
                var nextReveal: Reveal? = null
                val generated = DragonFinder.find(context, source, attempt, classic = useClassic) {
                    nextReveal = Reveal.fromSvg(it)
                }
                if (generated == null) {
                    missed = true
                    message = if (useClassic) "Попробуй другой ракурс или подойди ближе."
                        else "Связного контура не нашлось. Можно попробовать свободный рисунок."
                } else {
                    missed = false
                    reveal = nextReveal
                    resultFile = generated
                    variant = attempt + 1
                    classic = useClassic
                    held = false
                    if (strength == 0f) strength = 1f
                }
            } catch (error: CancellationException) {
                throw error
            } catch (error: Exception) {
                message = "Не удалось обработать снимок. Попробуй выбрать другое фото."
            } finally {
                busy = false
            }
        }
    }

    fun export(share: Boolean) {
        val source = originalUri ?: return
        val rendered = resultFile ?: return
        scope.launch {
            busy = true
            message = null
            try {
                val file = ResultStore.withStrength(context, source, rendered, strength)
                if (share) {
                    context.startActivity(
                        Intent.createChooser(ResultStore.shareIntent(context, file), "Отправить дракона"),
                    )
                } else {
                    try {
                        ResultStore.saveToGallery(context, file)
                        message = "Сохранено в Pictures/DrawDragon"
                    } finally {
                        if (file != rendered) file.delete()
                    }
                }
            } catch (error: CancellationException) {
                throw error
            } catch (error: Exception) {
                message = "Не удалось подготовить изображение."
            } finally {
                busy = false
            }
        }
    }

    Column(
        modifier = Modifier.fillMaxSize()
            .background(MaterialTheme.colorScheme.background)
            .safeDrawingPadding()
            .padding(horizontal = 16.dp, vertical = 10.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        Row(
            verticalAlignment = Alignment.CenterVertically,
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Text("DrawDragon", fontFamily = FontFamily.Serif, fontSize = 29.sp, fontWeight = FontWeight.Bold)
            if (resultFile != null) {
                TextButton(enabled = !busy, onClick = { search(!classic) }) {
                    Text(if (classic) "По контуру" else "Свободный рисунок")
                }
            }
        }
        Text(
            text = when {
                resultFile != null && held -> "Оригинал"
                resultFile != null && classic -> "Свободный рисунок · удерживай для сравнения"
                resultFile != null -> "Коснись для повтора · удерживай для сравнения"
                else -> "Где-то здесь спрятался дракон"
            },
            fontSize = 14.sp,
            color = MaterialTheme.colorScheme.secondary,
        )
        Card(
            modifier = Modifier.fillMaxWidth().weight(1f),
            shape = RoundedCornerShape(20.dp),
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant),
        ) {
            Box(
                modifier = Modifier.fillMaxSize().clipToBounds()
                    .pointerInput(resultFile) {
                        if (resultFile != null) {
                            detectTransformGestures { pivot, pan, factor, _ ->
                                held = false
                                zoomAt(size, pivot, pan, zoom * factor)
                            }
                        }
                    }
                    .pointerInput(resultFile) {
                        if (resultFile != null) {
                            var comparing = false
                            detectTapGestures(
                                onTap = { if (!comparing && reveal != null) replay += 1 },
                                onDoubleTap = { pivot ->
                                    zoomAt(size, pivot, Offset.Zero, if (zoom > 1f) 1f else 2.5f)
                                },
                                onPress = {
                                    comparing = false
                                    coroutineScope {
                                        val timer = launch {
                                            delay(160)
                                            comparing = true
                                            held = true
                                        }
                                        try {
                                            tryAwaitRelease()
                                        } finally {
                                            timer.cancel()
                                            held = false
                                        }
                                    }
                                },
                            )
                        }
                    },
                contentAlignment = Alignment.Center,
            ) {
                if (originalUri == null) {
                    Text(
                        text = "Сфотографируй предмет\nили выбери снимок из галереи",
                        textAlign = TextAlign.Center,
                        modifier = Modifier.padding(24.dp),
                    )
                } else {
                    // One transform keeps the original and the stroke layer registered.
                    Box(
                        Modifier.fillMaxSize().graphicsLayer {
                            scaleX = zoom
                            scaleY = zoom
                            translationX = displacement.x
                            translationY = displacement.y
                        },
                    ) {
                        AsyncImage(
                            model = originalUri,
                            contentDescription = "Исходная фотография",
                            contentScale = ContentScale.Fit,
                            modifier = Modifier.fillMaxSize(),
                        )
                        resultFile?.let {
                            ResultImage(it, reveal, replay, if (held) 0f else strength)
                        }
                    }
                }
                if (busy) {
                    LinearProgressIndicator(modifier = Modifier.align(Alignment.BottomCenter).fillMaxWidth())
                }
            }
        }
        if (resultFile != null) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                Text("Штрихи")
                Slider(
                    value = strength,
                    enabled = !busy,
                    onValueChange = {
                        strength = it
                        message = null
                    },
                    modifier = Modifier.weight(1f),
                )
                Text("${(100 * strength).roundToInt()}%")
            }
        }
        message?.let {
            Text(
                text = it,
                fontSize = 14.sp,
                color = MaterialTheme.colorScheme.secondary,
                textAlign = TextAlign.Center,
                modifier = Modifier.fillMaxWidth(),
            )
        }
        if (originalUri != null) {
            Button(
                enabled = !busy,
                modifier = Modifier.fillMaxWidth().height(50.dp),
                onClick = { search(if (missed && resultFile == null) true else classic) },
            ) {
                Text(
                    when {
                        busy -> "Обрабатываем снимок…"
                        missed && resultFile == null -> "Попробовать свободный рисунок"
                        resultFile != null -> "Найти другого дракона"
                        else -> "Найти дракончика"
                    },
                )
            }
        }
        if (resultFile != null) {
            Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                OutlinedButton(enabled = !busy && strength > 0f, modifier = Modifier.weight(1f),
                    onClick = { export(false) }) { Text("Сохранить") }
                OutlinedButton(enabled = !busy && strength > 0f, modifier = Modifier.weight(1f),
                    onClick = { export(true) }) { Text("Поделиться") }
            }
        }
        Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            OutlinedButton(
                enabled = !busy,
                onClick = { cameraPermission.launch(Manifest.permission.CAMERA) },
                modifier = Modifier.weight(1f),
            ) { Text("Камера") }
            OutlinedButton(
                enabled = !busy,
                onClick = {
                    galleryLauncher.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
                },
                modifier = Modifier.weight(1f),
            ) { Text("Галерея") }
        }
    }
}
