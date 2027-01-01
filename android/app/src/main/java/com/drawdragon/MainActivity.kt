package com.drawdragon

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.viewModels
import com.drawdragon.ui.DragonSession
import com.drawdragon.ui.DragonScreen
import com.drawdragon.ui.DrawDragonTheme

class MainActivity : ComponentActivity() {
    private val session by viewModels<DragonSession>()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            DrawDragonTheme {
                DragonScreen(session)
            }
        }
    }
}
