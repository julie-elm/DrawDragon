package com.drawdragon.ui

import android.Manifest
import android.content.Intent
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
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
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
import com.drawdragon.data.ResultStore
import java.io.File
import kotlin.math.roundToInt
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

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
internal fun DragonScreen(session: DragonSession) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val originalUri = session.originalUri
    val resultFile = session.resultFile
    var held by remember(resultFile) { mutableStateOf(false) }
    var replay by remember(resultFile) { mutableStateOf(0) }
    var exporting by remember { mutableStateOf(false) }
    val busy = session.searching || exporting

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

    val galleryLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.PickVisualMedia(),
    ) { uri ->
        uri?.let(session::useImage)
    }
    val cameraPermission = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission(),
    ) { granted ->
        if (granted) session.showCamera = true else session.message = "Без разрешения камера недоступна"
    }

    if (session.showCamera) {
        CameraScreen(
            onClose = { session.showCamera = false },
            onCaptured = { uri ->
                session.useImage(uri)
                session.showCamera = false
            },
        )
        return
    }

    fun export(share: Boolean) {
        val source = originalUri ?: return
        val rendered = resultFile ?: return
        scope.launch {
            exporting = true
            session.message = null
            try {
                val file = ResultStore.withStrength(context, source, rendered, session.strength)
                if (share) {
                    context.startActivity(
                        Intent.createChooser(ResultStore.shareIntent(context, file), "Отправить дракона"),
                    )
                } else {
                    try {
                        ResultStore.saveToGallery(context, file)
                        session.message = "Сохранено в Pictures/DrawDragon"
                    } finally {
                        if (file != rendered) file.delete()
                    }
                }
            } catch (error: CancellationException) {
                throw error
            } catch (error: Exception) {
                session.message = "Не удалось подготовить изображение."
            } finally {
                exporting = false
            }
        }
    }

    val heading: @Composable () -> Unit = {
        Row(
            verticalAlignment = Alignment.CenterVertically,
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Text("DrawDragon", fontFamily = FontFamily.Serif, fontSize = 29.sp, fontWeight = FontWeight.Bold)
            if (resultFile != null) {
                TextButton(enabled = !busy, onClick = { session.search(!session.classic) }) {
                    Text(if (session.classic) "По контуру" else "Свободный рисунок")
                }
            }
        }
        Text(
            text = when {
                resultFile != null && held -> "Оригинал"
                resultFile != null && session.classic -> "Свободный рисунок · удерживай для сравнения"
                resultFile != null -> "Коснись для повтора · удерживай для сравнения"
                else -> "Где-то здесь спрятался дракон"
            },
            fontSize = 14.sp,
            color = MaterialTheme.colorScheme.secondary,
        )
    }
    val preview: @Composable (Modifier) -> Unit = { bounds ->
        Card(
            modifier = bounds,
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
                                onTap = { if (!comparing && session.reveal != null) replay += 1 },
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
                            ResultImage(it, session.reveal, replay, if (held) 0f else session.strength)
                        }
                    }
                }
                if (busy) {
                    LinearProgressIndicator(modifier = Modifier.align(Alignment.BottomCenter).fillMaxWidth())
                }
            }
        }
    }
    val actions: @Composable () -> Unit = {
        if (resultFile != null) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                Text("Штрихи")
                Slider(
                    value = session.strength,
                    enabled = !busy,
                    onValueChange = {
                        session.strength = it
                        session.message = null
                    },
                    modifier = Modifier.weight(1f),
                )
                Text("${(100 * session.strength).roundToInt()}%")
            }
        }
        session.message?.let {
            Text(
                text = it,
                fontSize = 14.sp,
                color = MaterialTheme.colorScheme.secondary,
                textAlign = TextAlign.Center,
                modifier = Modifier.fillMaxWidth(),
            )
        }
        if (originalUri != null && !session.exhausted) {
            Button(
                enabled = !busy,
                modifier = Modifier.fillMaxWidth().height(50.dp),
                onClick = { session.search(if (session.missed && resultFile == null) true else session.classic) },
            ) {
                Text(
                    when {
                        busy -> "Обрабатываем снимок…"
                        session.missed && resultFile == null -> "Попробовать свободный рисунок"
                        resultFile != null -> "Найти другого дракона"
                        else -> "Найти дракончика"
                    },
                )
            }
        }
        if (resultFile != null) {
            Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                OutlinedButton(enabled = !busy && session.strength > 0f, modifier = Modifier.weight(1f),
                    onClick = { export(false) }) { Text("Сохранить") }
                OutlinedButton(enabled = !busy && session.strength > 0f, modifier = Modifier.weight(1f),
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

    BoxWithConstraints(
        modifier = Modifier.fillMaxSize()
            .background(MaterialTheme.colorScheme.background)
            .safeDrawingPadding()
            .padding(horizontal = 16.dp, vertical = 10.dp),
    ) {
        if (maxWidth > maxHeight && maxWidth >= 540.dp) {
            val panelWidth = minOf(360.dp, maxWidth * 0.48f)
            Row(Modifier.fillMaxSize(), horizontalArrangement = Arrangement.spacedBy(16.dp)) {
                preview(Modifier.weight(1f).fillMaxSize())
                Column(
                    Modifier.width(panelWidth).verticalScroll(rememberScrollState()),
                    verticalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    heading()
                    actions()
                }
            }
        } else {
            Column(Modifier.fillMaxSize(), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                heading()
                preview(Modifier.fillMaxWidth().weight(1f))
                actions()
            }
        }
    }
}
