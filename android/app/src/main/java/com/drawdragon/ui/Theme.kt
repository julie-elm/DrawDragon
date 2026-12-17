package com.drawdragon.ui

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color

private val DrawDragonColors = lightColorScheme(
    primary = Color(0xFF465443),
    onPrimary = Color.White,
    secondary = Color(0xFF62685E),
    background = Color(0xFFF5F3ED),
    surface = Color(0xFFFFFCF7),
    surfaceVariant = Color(0xFFE5E3DB),
    onBackground = Color(0xFF20221F),
    onSurface = Color(0xFF20221F),
    error = Color(0xFF9B352F),
)

@Composable
fun DrawDragonTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = DrawDragonColors,
        content = content,
    )
}
