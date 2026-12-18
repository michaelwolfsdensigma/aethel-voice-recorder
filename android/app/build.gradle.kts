plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "org.aethel.voicenote"
    compileSdk = 35

    defaultConfig {
        applicationId = "org.aethel.voicenote"
        minSdk = 31          // Android 12+: Recordings/ folder + modern widget APIs
        targetSdk = 35
        versionCode = 1
        versionName = "1.0"
    }

    signingConfigs {
        // A fixed, throwaway debug key committed to the repo so every CI build
        // is signed the same way and installs over the previous one.
        // It protects nothing; do not reuse it for anything else.
        getByName("debug") {
            storeFile = file("aethel-debug.keystore")
            storePassword = "android"
            keyAlias = "androiddebugkey"
            keyPassword = "android"
        }
    }

    buildTypes {
        getByName("release") {
            isMinifyEnabled = false
            signingConfig = signingConfigs.getByName("debug")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
}
