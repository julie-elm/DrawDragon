package com.drawdragon.ui

import android.net.Uri
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.material3.Button
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.Observer
import com.drawdragon.data.ResultStore

@Composable
fun CameraScreen(
    onCaptured: (Uri) -> Unit,
    onClose: () -> Unit,
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val previewView = remember { PreviewView(context) }
    val imageCapture = remember {
        ImageCapture.Builder()
            .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
            .build()
    }
    var capturing by remember { mutableStateOf(false) }
    var ready by remember { mutableStateOf(false) }
    var cameraError by remember { mutableStateOf<String?>(null) }

    DisposableEffect(lifecycleOwner) {
        val executor = ContextCompat.getMainExecutor(context)
        val providerFuture = ProcessCameraProvider.getInstance(context)
        val preview = Preview.Builder().build().also {
            it.surfaceProvider = previewView.surfaceProvider
        }
        val stream = Observer<PreviewView.StreamState> { state ->
            ready = state == PreviewView.StreamState.STREAMING
        }
        previewView.previewStreamState.observe(lifecycleOwner, stream)
        var provider: ProcessCameraProvider? = null
        var disposed = false
        providerFuture.addListener({
            try {
                val cameraProvider = providerFuture.get()
                if (!disposed) {
                    provider = cameraProvider
                    cameraProvider.bindToLifecycle(
                        lifecycleOwner,
                        CameraSelector.DEFAULT_BACK_CAMERA,
                        preview,
                        imageCapture,
                    )
                }
            } catch (error: Exception) {
                cameraError = "Не удалось открыть камеру"
            }
        }, executor)
        onDispose {
            disposed = true
            previewView.previewStreamState.removeObserver(stream)
            provider?.unbind(preview, imageCapture)
        }
    }

    Box(modifier = Modifier.fillMaxSize().background(Color.Black)) {
        AndroidView(
            factory = { previewView },
            modifier = Modifier.fillMaxSize(),
        )
        TextButton(
            onClick = onClose,
            modifier = Modifier.statusBarsPadding().padding(12.dp),
        ) {
            Text("Назад", color = Color.White)
        }
        cameraError?.let {
            Text(
                text = it,
                color = Color.White,
                modifier = Modifier.align(Alignment.Center).padding(24.dp),
            )
        }
        Row(
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .fillMaxWidth()
                .navigationBarsPadding()
                .padding(24.dp),
            horizontalArrangement = Arrangement.Center,
        ) {
            Button(
                enabled = ready && !capturing,
                onClick = {
                    capturing = true
                    cameraError = null
                    val outputFile = ResultStore.newImageFile(context)
                    imageCapture.targetRotation = previewView.display.rotation
                    imageCapture.takePicture(
                        ImageCapture.OutputFileOptions.Builder(outputFile).build(),
                        ContextCompat.getMainExecutor(context),
                        object : ImageCapture.OnImageSavedCallback {
                            override fun onImageSaved(output: ImageCapture.OutputFileResults) {
                                onCaptured(Uri.fromFile(outputFile))
                            }

                            override fun onError(error: ImageCaptureException) {
                                outputFile.delete()
                                capturing = false
                                cameraError = "Не удалось сделать снимок"
                            }
                        },
                    )
                },
            ) {
                Text(
                    when {
                        capturing -> "Сохраняем…"
                        !ready -> "Запускаем камеру…"
                        else -> "Сфотографировать"
                    },
                )
            }
        }
    }
}
