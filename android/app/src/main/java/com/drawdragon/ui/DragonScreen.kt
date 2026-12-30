package com.drawdragon.ui

import android.Manifest
import android.content.Intent
import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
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
import androidx.compose.material3.Tab
import androidx.compose.material3.TabRow
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import coil3.compose.AsyncImage
import com.drawdragon.data.DragonFinder
import com.drawdragon.data.ResultStore
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.launch
import java.io.File

@Composable
fun DragonScreen() {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    var originalUri by remember { mutableStateOf<Uri?>(null) }
    var resultFile by remember { mutableStateOf<File?>(null) }
    var variant by remember { mutableStateOf(0) }
    var showOriginal by remember { mutableStateOf(false) }
    var showCamera by remember { mutableStateOf(false) }
    var busy by remember { mutableStateOf(false) }
    var message by remember { mutableStateOf<String?>(null) }

    fun useImage(uri: Uri) {
        originalUri = uri
        resultFile = null
        variant = 0
        showOriginal = false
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

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(MaterialTheme.colorScheme.background)
            .safeDrawingPadding()
            .padding(20.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp),
    ) {
        Text(
            text = "DrawDragon",
            fontSize = 32.sp,
            fontWeight = FontWeight.Bold,
        )
        Text(
            text = "Где-то здесь спрятался дракон",
            color = MaterialTheme.colorScheme.secondary,
        )

        Card(
            modifier = Modifier.fillMaxWidth().weight(1f),
            shape = RoundedCornerShape(24.dp),
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant),
        ) {
            Box(modifier = Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                val displayedImage = if (showOriginal || resultFile == null) originalUri else resultFile
                if (displayedImage == null) {
                    Text(
                        text = "Сфотографируй предмет\nили выбери снимок из галереи",
                        textAlign = TextAlign.Center,
                        modifier = Modifier.padding(32.dp),
                    )
                } else {
                    AsyncImage(
                        model = displayedImage,
                        contentDescription = if (showOriginal) "Исходная фотография" else "Дракон",
                        contentScale = ContentScale.Fit,
                        modifier = Modifier.fillMaxSize(),
                    )
                }
                if (busy) {
                    LinearProgressIndicator(
                        modifier = Modifier.align(Alignment.BottomCenter).fillMaxWidth(),
                    )
                }
            }
        }

        if (resultFile != null) {
            TabRow(selectedTabIndex = if (showOriginal) 1 else 0) {
                Tab(
                    selected = !showOriginal,
                    onClick = { showOriginal = false },
                    text = { Text("Дракон") },
                )
                Tab(
                    selected = showOriginal,
                    onClick = { showOriginal = true },
                    text = { Text("Оригинал") },
                )
            }
        }

        Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            OutlinedButton(
                enabled = !busy,
                onClick = { cameraPermission.launch(Manifest.permission.CAMERA) },
                modifier = Modifier.weight(1f),
            ) {
                Text("Камера")
            }
            OutlinedButton(
                enabled = !busy,
                onClick = {
                    galleryLauncher.launch(
                        PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly),
                    )
                },
                modifier = Modifier.weight(1f),
            ) {
                Text("Галерея")
            }
        }

        if (originalUri != null) {
            Button(
                enabled = !busy,
                modifier = Modifier.fillMaxWidth().height(54.dp),
                onClick = {
                    val source = originalUri ?: return@Button
                    scope.launch {
                        busy = true
                        message = null
                        try {
                            val generated = DragonFinder.find(context, source, variant)
                            if (generated == null) {
                                message = "Силуэт не сложился. Попробуй снять предмет крупнее или с другого ракурса."
                            } else {
                                resultFile = generated
                                variant += 1
                                showOriginal = false
                            }
                        } catch (error: CancellationException) {
                            throw error
                        } catch (error: Exception) {
                            message = "Не удалось обработать снимок. Попробуй выбрать другое фото."
                        } finally {
                            busy = false
                        }
                    }
                },
            ) {
                Text(
                    when {
                        busy -> "Ищем хвост и крылья…"
                        resultFile != null -> "Найти другого дракона"
                        else -> "Найти дракончика"
                    },
                )
            }
        }

        resultFile?.let { file ->
            Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                OutlinedButton(
                    enabled = !busy,
                    modifier = Modifier.weight(1f),
                    onClick = {
                        scope.launch {
                            try {
                                ResultStore.saveToGallery(context, file)
                                message = "Сохранено в Pictures/DrawDragon"
                            } catch (error: Exception) {
                                message = "Не удалось сохранить изображение"
                            }
                        }
                    },
                ) {
                    Text("Сохранить")
                }
                OutlinedButton(
                    enabled = !busy,
                    modifier = Modifier.weight(1f),
                    onClick = {
                        context.startActivity(
                            Intent.createChooser(ResultStore.shareIntent(context, file), "Отправить дракона"),
                        )
                    },
                ) {
                    Text("Поделиться")
                }
            }
        }

        message?.let {
            Text(
                text = it,
                color = MaterialTheme.colorScheme.error,
                textAlign = TextAlign.Center,
                modifier = Modifier.fillMaxWidth(),
            )
        }
        Spacer(modifier = Modifier.height(2.dp))
    }
}
