plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.plugin.compose")
}

android {
    namespace = "com.enigmacurry.code_smore"
    compileSdk = 37

    defaultConfig {
        applicationId = "com.enigmacurry.code_smore"
        minSdk = 26
        targetSdk = 36
        // A release build gets its name from `just android-apk` (Cargo.toml's version). The code is the minutes since
        // 2020, so each build installs over the one before it without anybody keeping count.
        versionCode = (findProperty("codeSmoreVersionCode") as String?)?.toInt()
            ?: ((System.currentTimeMillis() - 1_577_836_800_000L) / 60_000).toInt()
        versionName = findProperty("codeSmoreVersionName") as String? ?: "0.2.0"
        ndk { abiFilters += "arm64-v8a" }
    }

    // Signed with the keystore in ANDROID_KEYSTORE (with ANDROID_KEYSTORE_PASSWORD, ANDROID_KEY_ALIAS and
    // ANDROID_KEY_PASSWORD) when that is set, debug builds too, and with the debug key otherwise. See
    // `just android-keystore`.
    val keystore = System.getenv("ANDROID_KEYSTORE")?.takeIf { it.isNotEmpty() }
    signingConfigs {
        if (keystore != null) {
            create("release") {
                storeFile = file(keystore)
                storePassword = System.getenv("ANDROID_KEYSTORE_PASSWORD")
                keyAlias = System.getenv("ANDROID_KEY_ALIAS")?.takeIf { it.isNotEmpty() } ?: "code-smore"
                keyPassword = System.getenv("ANDROID_KEY_PASSWORD")?.takeIf { it.isNotEmpty() } ?: storePassword
            }
        }
    }

    buildTypes {
        debug {
            if (keystore != null) signingConfig = signingConfigs.getByName("release")
        }
        release {
            isMinifyEnabled = false
            signingConfig = signingConfigs.getByName(if (keystore != null) "release" else "debug")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildFeatures {
        compose = true
        buildConfig = true
    }

    sourceSets["main"].jniLibs.directories.add(layout.buildDirectory.dir("native").get().asFile.path)
}

dependencies {
    implementation(platform("androidx.compose:compose-bom:2026.09.00"))
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.ui:ui")
    implementation("androidx.activity:activity-compose:1.13.0")
    implementation("androidx.core:core-ktx:1.15.0")
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.json:json:20240303")      // Android's own is only a stub in unit tests
}

// The receiver, ../../receiver with its JNI face ../native, over the code-smore that this directory is in. Needs cargo-ndk,
// the NDK (ANDROID_NDK_HOME) and `rustup target add aarch64-linux-android`.
val native = tasks.register<Exec>("native") {
    workingDir = rootDir.resolve("native")
    val out = layout.buildDirectory.dir("native")
    commandLine("cargo", "ndk", "-t", "arm64-v8a", "--platform", "26", "-o", out.get().asFile.path, "build", "--release", "--locked")
    environment("CARGO_TARGET_DIR", rootDir.resolve("native/target/android").path)
    inputs.dir(rootDir.resolve("native/src"))
    inputs.dir(rootDir.resolve("../receiver/src"))
    inputs.dir(rootDir.resolve("../src"))
    inputs.dir(rootDir.resolve("../models"))
    inputs.files(rootDir.resolve("native/Cargo.toml"), rootDir.resolve("native/Cargo.lock"), rootDir.resolve("../receiver/Cargo.toml"), rootDir.resolve("../Cargo.toml"))
    outputs.dir(out)
}
tasks.matching { it.name.startsWith("merge") && it.name.endsWith("JniLibFolders") }.configureEach { dependsOn(native) }
