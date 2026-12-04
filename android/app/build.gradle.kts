import org.gradle.api.tasks.Copy
import java.util.Properties

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

// Release signing — credentials live OUTSIDE the repo in ~/.sloth/
// keystore.properties (storeFile/storePassword/keyAlias/keyPassword).
// Absent file => release builds stay unsigned (CI / other machines).
val signingProps = Properties().apply {
    val f = File(System.getProperty("user.home"), ".sloth/keystore.properties")
    if (f.exists()) f.inputStream().use { load(it) }
}

android {
    namespace = "com.sloth.ime"
    compileSdk = 34            // android-34 installed; bump to 35 (android-35 also installed) by editing this line only

    defaultConfig {
        applicationId = "com.sloth.ime"
        minSdk = 30            // Android 11, BOOX Tab Mini C
        targetSdk = 34
        versionCode = 3
        versionName = "0.3.0"

        // arm64-v8a ONLY — the only ABI the Tab Mini C needs.
        ndk {
            abiFilters += "arm64-v8a"
        }

        externalNativeBuild {
            cmake {
                cppFlags += listOf("-std=c++17", "-fexceptions", "-frtti")
                // The vendored ggml static libs (app/ggml/) were cross-compiled
                // with the shared STL; match it so libc++_shared.so is bundled.
                arguments += "-DANDROID_STL=c++_shared"
            }
        }
    }

    // Pin the NDK + CMake that are actually installed under ~/Android/Sdk.
    ndkVersion = "27.2.12479018"

    externalNativeBuild {
        cmake {
            // Canonical native build owned by the decode-port/native agent. Target "sloth"
            // -> libsloth.so, matching Core.kt's System.loadLibrary("sloth"). It compiles
            // app/cpp/{jni_sloth,onnx_decoder,slothe}.cpp + engine/common headers, and links
            // the vendored ggml static libs (app/ggml/lib/arm64-v8a/) — the ternary GGUF encoder.
            path = file("CMakeLists.txt")
            version = "3.22.1"   // the ONLY cmake installed; without this AGP tries to fetch another
        }
    }

    // Curated asset staging happens via the copyModelAssets task below,
    // but keep the default assets dir too (holds the staged files + any static assets).
    sourceSets["main"].assets.srcDirs("src/main/assets")

    // ggml is linked STATICALLY into libsloth.so (app/ggml/lib/arm64-v8a/*.a),
    // so there is no external inference .so to bundle here anymore. libc++_shared.so
    // is added automatically by the NDK from the c++_shared STL.

    signingConfigs {
        if (signingProps.isNotEmpty()) {
            create("release") {
                storeFile = file(signingProps.getProperty("storeFile"))
                storePassword = signingProps.getProperty("storePassword")
                keyAlias = signingProps.getProperty("keyAlias")
                keyPassword = signingProps.getProperty("keyPassword")
            }
        }
    }

    buildTypes {
        getByName("debug") {
            isMinifyEnabled = false
            isJniDebuggable = true
        }
        getByName("release") {
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
            if (signingProps.isNotEmpty()) {
                signingConfig = signingConfigs.getByName("release")
            }
        }
    }

    compileOptions {
        // Run the build on JDK 21, emit Java 17 bytecode (the Android-standard target).
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }

    // Do NOT compress the model; slothe_load reads the GGUF from a real file
    // (copied to cache) and the .tsv/.json assets stay uncompressed too.
    androidResources {
        noCompress += listOf("gguf", "onnx", "tsv", "json")
    }

    packaging {
        // Two arm64 libc++_shared.so can collide (ORT ships one); keep the first.
        jniLibs.pickFirsts += "**/libc++_shared.so"
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.appcompat:appcompat:1.7.0")

    // Core.kt hops heavy ONNX calls to Dispatchers.Default via withContext.
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.8.1")

    // No ONNX Runtime dependency: inference is now libslothe/ggml, cross-compiled
    // for arm64-v8a and vendored as static libs under app/ggml/ (linked directly
    // by app/CMakeLists.txt into libsloth.so). Fully offline, no AAR/Prefab.
}

/*
 * Stage ONLY the assets the IME actually loads, out of ../../model, into the APK.
 * Avoids bundling all six .onnx variants (~38 MB) — we ship one 4.9 MB quantized model.
 * Source of truth: /home/luigi/sloth-zhuyin-linux/model/
 */
val modelDir = rootProject.file("../model")
// Trained encoder + ternary live in space-static/enc/, which is TRACKED. Not in
// model/slothe_10m_onnx/, which .gitignore:22 keeps out of the repo: a clean
// checkout has nothing there, and `from()` on a missing directory copies nothing
// and still reports SUCCESS. The two directories hold the same bytes; enc/ is
// the one that survives a fresh clone (and is what the web demo ships).
val encDir   = rootProject.file("../space-static/enc")

// src/main/assets/sloth is gitignored too, so nothing in the staging dir is
// recoverable from a stale working tree — an APK built without these installs,
// draws a keyboard, and can never decode a single syllable. Checked at
// configuration time, not in doFirst {}, because a doFirst {} lambda in a .kts
// script captures the script object, which the configuration cache cannot
// serialize.
val missingModelAssets = listOf(
    modelDir to listOf("phonetic_table.tsv", "assoc_tc.tsv"),
    encDir to listOf("char2id.json", "syl_vocab.json", "slothe-t-12m-256x12.gguf"),
    rootProject.file("../eval") to listOf("reference_mspy.tsv"),
).flatMap { (dir, names) -> names.filterNot { File(dir, it).isFile } }
if (missingModelAssets.isNotEmpty()) {
    throw org.gradle.api.GradleException(
        "Model assets missing for the APK build: ${missingModelAssets.joinToString()}. " +
            "An APK without them installs and cannot decode, so the build stops here."
    )
}

val copyModelAssets by tasks.registering(Copy::class) {
    description = "Stage vocab + phonetic table + 聯想 dict + ternary into src/main/assets/sloth"
    into(layout.projectDirectory.dir("src/main/assets/sloth"))

    // The ternary GGUF is staged here rather than dropped into the (gitignored)
    // assets dir by hand: doing it by hand is why a clean checkout used to ship
    // an APK with no model in it. `noCompress` below keeps the .gguf STORED so
    // the engine can mmap it straight out of the APK instead of extracting
    // 10 MB on the first keystroke.
    from(encDir) {
        include("syl_vocab.json")
        include("char2id.json")
        include("slothe-t-12m-256x12.gguf")
    }
    from(modelDir) {
        include("phonetic_table.tsv")
        include("assoc_tc.tsv")   // 聯想 dictionary (built by model/build_assoc.py)
    }
    // on-device accuracy benchmark (230-case 免選字 reference set)
    from(rootProject.file("../eval")) {
        include("reference_mspy.tsv")
    }
    // Existence of every file above is asserted at configuration time, so a clean
    // checkout fails the build instead of shipping a keyboard that cannot type.
}

// Make every APK build stage the assets first.
tasks.named("preBuild").configure { dependsOn(copyModelAssets) }
