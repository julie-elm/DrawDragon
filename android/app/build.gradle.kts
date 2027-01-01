plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
    id("com.chaquo.python")
}

android {
    namespace = "com.drawdragon"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.drawdragon"
        minSdk = 29
        targetSdk = 35
        versionCode = 11
        versionName = "0.6.5"
        testInstrumentationRunner = "com.drawdragon.SnapshotSweep"
        ndk {
            abiFilters += listOf("arm64-v8a", "armeabi-v7a", "x86_64")
        }
    }

    buildFeatures {
        compose = true
        buildConfig = true
    }

    // Test inputs belong to the separate instrumentation APK only.
    sourceSets.getByName("androidTest").assets.srcDir("../../test_photos")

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

chaquopy {
    defaultConfig {
        version = "3.10"
        providers.gradleProperty("drawdragon.python").orNull?.let { buildPython(it) }
        pip {
            install("numpy==1.26.2")
            install("opencv-python==4.5.1.48")
        }
    }
    sourceSets {
        getByName("main") {
            srcDir("../../server")
            include(
                "app/__init__.py", "app/articulation.py", "app/silhouette.py", "app/contours.py",
                "app/subjects.py", "app/poses.py", "app/proportions.py", "app/pencil.py",
                "app/flank.py", "app/spiral.py", "app/surface.py", "app/graphite.py",
                "app/anatomy.py", "app/collar.py", "app/rosette.py", "app/studies/*.png", "app/models/**", "mobile.py"
            )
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
    implementation("com.caverock:androidsvg-aar:1.4")
}
