// JNI engine of the test app. Built once per llama.cpp version, as one static library each.
// ENGINE_CLASS is the Java class that gets the native methods, for example local/banc/EngineMaster
#include "llama.h"
#include "ggml-backend.h"

#include <jni.h>
#include <algorithm>
#include <cstdlib>
#include <mutex>
#include <string>
#include <vector>

#ifdef __ANDROID__
#include <android/log.h>
#define LOG(prio, text) __android_log_write(prio, "banc", text)
#else
#define ANDROID_LOG_INFO 4
#define ANDROID_LOG_ERROR 6
#define LOG(prio, text) fputs(text, stderr)
#endif

struct engine {
    llama_model   * model = nullptr;
    llama_context * ctx   = nullptr;
    llama_sampler * smpl  = nullptr;
    llama_token     last  = LLAMA_TOKEN_NULL; // sampled but not decoded yet
    int             n_past = 0;

    ~engine() {
        if (smpl)  { llama_sampler_free(smpl); }
        if (ctx)   { llama_free(ctx); }
        if (model) { llama_model_free(model); }
    }
};

static std::mutex  log_mutex;
static std::string last_error;
static std::string device_name;

static void log_cb(ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_ERROR) {
        std::lock_guard<std::mutex> lock(log_mutex);
        last_error = text;
    }
    if (level != GGML_LOG_LEVEL_DEBUG) {
        LOG(level == GGML_LOG_LEVEL_ERROR ? ANDROID_LOG_ERROR : ANDROID_LOG_INFO, text);
    }
}

static void fail(JNIEnv * env, const std::string & what) {
    std::lock_guard<std::mutex> lock(log_mutex);
    env->ThrowNew(env->FindClass("java/lang/IllegalStateException"), (what + " " + last_error).c_str());
}

static std::string to_string(JNIEnv * env, jbyteArray a) {
    std::string s(env->GetArrayLength(a), '\0');
    env->GetByteArrayRegion(a, 0, s.size(), reinterpret_cast<jbyte *>(s.data()));
    return s;
}

static jlong n_load(JNIEnv * env, jobject, jbyteArray jpath, jint n_ctx, jint n_threads, jboolean no_coopmat) {
    // read by the Vulkan backend when it creates its device, once per library
    if (no_coopmat) { setenv("GGML_VK_DISABLE_COOPMAT", "1", 1); } else { unsetenv("GGML_VK_DISABLE_COOPMAT"); }
    llama_log_set(log_cb, nullptr);
    llama_backend_init();

    device_name = "CPU";
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
            device_name = ggml_backend_dev_description(dev);
            break;
        }
    }

    auto * e = new engine;
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    e->model = llama_model_load_from_file(to_string(env, jpath).c_str(), mp);
    if (!e->model) { delete e; fail(env, "Chargement du modele impossible."); return 0; }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_threads = cp.n_threads_batch = n_threads;
    cp.no_perf = true;
    e->ctx = llama_init_from_model(e->model, cp);
    if (!e->ctx) { delete e; fail(env, "Creation du contexte impossible."); return 0; }

    // same answer for every version: no random choice, light repetition penalty
    e->smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(e->smpl, llama_sampler_init_penalties(llama_vocab_n_tokens(llama_model_get_vocab(e->model)), 64, 1.1f, 0.0f, 0.0f));
    llama_sampler_chain_add(e->smpl, llama_sampler_init_greedy());

    // the two token warmup of the llama.cpp tools
    const llama_vocab * vocab = llama_model_get_vocab(e->model);
    std::vector<llama_token> w;
    if (llama_vocab_bos(vocab) != LLAMA_TOKEN_NULL) { w.push_back(llama_vocab_bos(vocab)); }
    if (llama_vocab_eos(vocab) != LLAMA_TOKEN_NULL) { w.push_back(llama_vocab_eos(vocab)); }
    if (w.empty()) { w.push_back(0); }
    llama_decode(e->ctx, llama_batch_get_one(w.data(), w.size()));
    llama_memory_clear(llama_get_memory(e->ctx), true);
    llama_synchronize(e->ctx);
    return reinterpret_cast<jlong>(e);
}

static void n_reset(JNIEnv *, jobject, jlong h) {
    auto * e = reinterpret_cast<engine *>(h);
    llama_memory_clear(llama_get_memory(e->ctx), true);
    llama_sampler_reset(e->smpl);
    e->n_past = 0;
    e->last   = LLAMA_TOKEN_NULL;
}

static void n_free(JNIEnv *, jobject, jlong h) {
    delete reinterpret_cast<engine *>(h);
}

static jstring n_device(JNIEnv * env, jobject) {
    return env->NewStringUTF(device_name.c_str());
}

// returns { prompt tokens, answer tokens, ms to the first token, ms from the first to the last token, tokens in the context }
static jdoubleArray n_run(JNIEnv * env, jobject, jlong h, jbyteArray jtext, jint n_max, jobject cb) {
    auto * e = reinterpret_cast<engine *>(h);
    const llama_vocab * vocab = llama_model_get_vocab(e->model);
    jmethodID on_token = env->GetMethodID(env->GetObjectClass(cb), "onToken", "([B)Z");

    const int64_t t_start = ggml_time_us();

    // Qwen3 chat format, without the thinking part
    std::string text;
    if (e->n_past > 0) { text = "<|im_end|>\n"; }
    text += "<|im_start|>user\n" + to_string(env, jtext) + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

    std::vector<llama_token> tokens(text.size() + 8);
    const int n = llama_tokenize(vocab, text.data(), text.size(), tokens.data(), tokens.size(), false, true);
    if (n <= 0) { fail(env, "Texte illisible."); return nullptr; }
    tokens.resize(n);
    if (e->last != LLAMA_TOKEN_NULL && !llama_vocab_is_eog(vocab, e->last)) {
        tokens.insert(tokens.begin(), e->last);
    }
    e->last = LLAMA_TOKEN_NULL;

    const int n_ctx = llama_n_ctx(e->ctx);
    if (e->n_past + (int) tokens.size() + 16 > n_ctx) { fail(env, "Discussion trop longue, commence une nouvelle discussion."); return nullptr; }

    const int n_batch = llama_n_batch(e->ctx);
    for (size_t i = 0; i < tokens.size(); i += n_batch) {
        const int k = std::min<int>(n_batch, tokens.size() - i);
        if (llama_decode(e->ctx, llama_batch_get_one(tokens.data() + i, k)) != 0) { fail(env, "Erreur pendant la lecture."); return nullptr; }
        e->n_past += k;
    }

    int     n_gen   = 0;
    int64_t t_first = 0;
    int64_t t_last  = 0;
    while (true) {
        llama_token id = llama_sampler_sample(e->smpl, e->ctx, -1);
        t_last = ggml_time_us();
        if (n_gen == 0) { t_first = t_last; }
        e->last = id;
        if (llama_vocab_is_eog(vocab, id)) { break; }
        n_gen++;

        char buf[256];
        const int len = llama_token_to_piece(vocab, id, buf, sizeof(buf), 0, false);
        jbyteArray piece = env->NewByteArray(std::max(len, 0));
        env->SetByteArrayRegion(piece, 0, std::max(len, 0), reinterpret_cast<jbyte *>(buf));
        const bool go_on = env->CallBooleanMethod(cb, on_token, piece);
        env->DeleteLocalRef(piece);
        if (env->ExceptionCheck()) { return nullptr; }
        if (!go_on || n_gen >= n_max || e->n_past + 1 >= n_ctx) { break; }

        if (llama_decode(e->ctx, llama_batch_get_one(&id, 1)) != 0) { fail(env, "Erreur pendant la reponse."); return nullptr; }
        e->n_past++;
    }

    const double r[5] = { (double) tokens.size(), (double) n_gen, (t_first - t_start) / 1e3, (t_last - t_first) / 1e3, (double) e->n_past };
    jdoubleArray out = env->NewDoubleArray(5);
    env->SetDoubleArrayRegion(out, 0, 5, r);
    return out;
}

extern "C" JNIEXPORT jint JNI_OnLoad(JavaVM * vm, void *) {
    JNIEnv * env = nullptr;
    if (vm->GetEnv(reinterpret_cast<void **>(&env), JNI_VERSION_1_6) != JNI_OK) { return JNI_ERR; }
    jclass c = env->FindClass(ENGINE_CLASS);
    if (!c) { return JNI_ERR; }
    static const JNINativeMethod m[] = {
        { (char *) "load",   (char *) "([BIIZ)J",                       (void *) n_load   },
        { (char *) "reset",  (char *) "(J)V",                           (void *) n_reset  },
        { (char *) "free",   (char *) "(J)V",                           (void *) n_free   },
        { (char *) "device", (char *) "()Ljava/lang/String;",           (void *) n_device },
        { (char *) "run",    (char *) "(J[BILlocal/banc/Engine$Out;)[D", (void *) n_run    },
    };
    return env->RegisterNatives(c, m, 5) == JNI_OK ? JNI_VERSION_1_6 : JNI_ERR;
}
