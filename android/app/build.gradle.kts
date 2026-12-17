plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

fun quoted(value: String): String =
    "\"" + value.replace("\\", "\\\\").replace("\"", "\\\"") + "\""

val serverUrl = (findProperty("DRAWDRAGON_SERVER_URL") as String?)
    ?: System.getenv("DRAWDRAGON_SERVER_URL")
    ?: "http://10.0.2.2:8000"
val serverApiKey = (findProperty("DRAWDRAGON_API_KEY") as String?)
    ?: System.getenv("DRAWDRAGON_API_KEY")
    ?: ""

android {
    namespace = "com.drawdragon"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.drawdragon"
        minSdk = 29
        targetSdk = 35
        versionCode = 1
        versionName = "0.1.0"
        buildConfigField("String", "SERVER_URL", quoted(serverUrl))
        buildConfigField("String", "SERVER_API_KEY", quoted(serverApiKey))
    }

    buildFeatures {
        compose = true
        buildConfig = true
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlin {
        compilerOptions {
            jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17)
        }
    }
}

dependencies {
    val cameraVersion = "1.4.2"

    implementation("androidx.activity:activity-compose:1.10.1")
    implementation("androidx.camera:camera-camera2:$cameraVersion")
    implementation("androidx.camera:camera-lifecycle:$cameraVersion")
    implementation("androidx.camera:camera-view:$cameraVersion")
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.8.7")
    implementation("androidx.exifinterface:exifinterface:1.4.1")
    implementation(platform("androidx.compose:compose-bom:2025.04.01"))
    implementation("io.coil-kt.coil3:coil-compose:3.1.0")
}
