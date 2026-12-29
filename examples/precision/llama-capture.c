// Optional CPU comparison using the public C API from llama.cpp b13762.
// Build separately with headers matching the shared libraries. See docs/precision.md.
#include "llama.h"

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { VOCAB = 262144, LIMIT = 65536, CONTEXT = 8192, BATCH = 4096, THREADS = 8 };
static llama_token ids[LIMIT + 1];

static void require(int ok, const char *why) {
    if (!ok) {
        fprintf(stderr, "%s\n", why);
        exit(EXIT_FAILURE);
    }
}

static int number(const char *text, int max) {
    char *end;
    errno = 0;
    long n = strtol(text, &end, 10);
    require(!errno && end != text && !*end && n >= 0 && n <= max, "Invalid integer");
    return (int)n;
}

static void read_ids(const char *path, int end) {
    FILE *f = fopen(path, "r");
    require(f != NULL, "Cannot open token IDs");
    // Parse one decimal ID at a time. Reject overflow before multiplying.
    int n = 0;
    for (int c = fgetc(f); c != EOF; c = fgetc(f)) {
        if (isspace(c)) continue;
        require(isdigit(c) && n <= end, "Invalid or extra token ID");
        int token = 0;
        do {
            token = token * 10 + c - '0';
            require(token < VOCAB, "Token outside the vocabulary");
            c = fgetc(f);
        } while (isdigit(c));
        require(c == EOF || isspace(c), "Expected decimal token IDs");
        ids[n++] = token;
    }
    require(!ferror(f) && n >= end && n <= end + 1, "Expected the inputs and at most one label");
    fclose(f);
}

static void submit(struct llama_context *ctx, struct llama_batch_ext *batch,
                   int first, int count, int from) {
    llama_batch_ext_clear(batch);
    for (int j = 0; j < count; ++j) {
        const llama_pos pos = first + j;
        require(llama_batch_ext_add_token(batch, 0, ids[pos]) == j, "Cannot add token");
        require(llama_batch_ext_set_pos(batch, j, &pos), "Cannot set position");
        require(llama_batch_ext_set_output_logits(batch, j, pos >= from), "Cannot request scores");
    }
    require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0, "Inference failed");
    llama_synchronize(ctx);
    require(llama_memory_seq_pos_max(llama_get_memory(ctx), 0) == first + count - 1,
            "Unexpected sequence position");
}

int main(int argc, char **argv) {
    require(argc == 9 || argc == 10,
            "Usage: llama-capture CPU_BACKEND FIRST_GGUF IDS FROM END decode|prefill f16|f32 OUT [UBATCH]");
    const int from = number(argv[4], LIMIT - 1);
    const int end = number(argv[5], LIMIT);
    const int prefill = !strcmp(argv[6], "prefill");
    const int fp32 = !strcmp(argv[7], "f32");
    const int ubatch = argc == 10 ? number(argv[9], BATCH) : 512;
    require(prefill || !strcmp(argv[6], "decode"), "Expected prefill or decode");
    require(fp32 || !strcmp(argv[7], "f16"), "Expected f16 or f32");
    require(end > from && ubatch >= 32, "Invalid range or microbatch");
    require(!prefill || end <= CONTEXT, "A single prefill submission accepts up to 8192 inputs");
    const unsigned short one = 1;
    require(sizeof(float) == 4 && *(const unsigned char *)&one, "Expected little-endian FP32");
    read_ids(argv[3], end);

    require(ggml_backend_load(argv[1]) != NULL, "Cannot load CPU backend");
    require(ggml_backend_dev_count() == 1 &&
            ggml_backend_dev_type(ggml_backend_dev_get(0)) == GGML_BACKEND_DEVICE_TYPE_CPU,
            "Expected one CPU device");
    llama_backend_init();
    struct llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    model_params.load_mode = LLAMA_LOAD_MODE_MMAP;
    model_params.use_extra_bufts = false;
    model_params.load_mtp = false;
    struct llama_model *model = llama_model_load_from_file(argv[2], model_params);
    require(model != NULL, "Cannot open the model");
    char arch[128];
    require(llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch)) > 0 &&
            !strcmp(arch, "nemochonk") && llama_model_n_layer(model) == 40 &&
            llama_vocab_n_tokens(llama_model_get_vocab(model)) == VOCAB,
            "Expected the 40-block NemoChonk model");

    struct llama_context_params p = llama_context_default_params();
    p.n_ctx = end > CONTEXT ? LIMIT : CONTEXT;
    // Keep the short-document protocol and the decode prefix chunks fixed.
    // A longer prefill still goes through one call with the same microbatch.
    p.n_batch = prefill && end > BATCH ? end : BATCH;
    p.n_ubatch = ubatch;
    p.n_seq_max = 1;
    p.n_outputs_max = p.n_outputs_max_per_seq = prefill ? end - from : 1;
    p.n_threads = p.n_threads_batch = THREADS;
    p.type_act = GGML_TYPE_F32;
    p.type_k = p.type_v = fp32 ? GGML_TYPE_F32 : GGML_TYPE_F16;
    p.offload_kqv = p.op_offload = p.embeddings = false;
    struct llama_context *ctx = llama_init_from_model(model, p);
    require(ctx != NULL, "Cannot create the CPU context");
    struct llama_batch_ext *batch = llama_batch_ext_init(ctx);
    require(batch != NULL, "Cannot initialize the batch");
    fprintf(stderr, "%s ctx=%u batch=%u ubatch=%u threads=%d k=%s v=%s activation=%s\n",
            argv[6], llama_n_ctx(ctx), llama_n_batch(ctx), llama_n_ubatch(ctx), llama_n_threads(ctx),
            ggml_type_name(p.type_k), ggml_type_name(p.type_v), ggml_type_name(p.type_act));

    FILE *out = fopen(argv[8], "wbx");
    require(out != NULL, "Cannot create output or file already exists");
    if (prefill) {
        submit(ctx, batch, 0, end, from);
    } else {
        for (int i = 0; i < from; i += BATCH) {
            submit(ctx, batch, i, from - i < BATCH ? from - i : BATCH, from);
        }
    }
    for (int i = from; i < end; ++i) {
        if (!prefill) submit(ctx, batch, i, 1, from);
        // Positive indices refer to the original batch, including skipped inputs.
        const float *row = llama_get_logits_ith(ctx, prefill ? i : 0);
        require(row != NULL, "No output for this token");
        if (prefill) require(row == llama_get_logits_ith(ctx, i - end), "Misaligned score row");
        for (int j = 0; j < VOCAB; ++j) require(isfinite(row[j]), "Non-finite score");
        require(fwrite(row, sizeof(float), VOCAB, out) == VOCAB, "Short write");
    }
    require(fclose(out) == 0, "Failed to flush output");
    fprintf(stderr, "Saved %d rows of %d FP32 scores\n", end - from, VOCAB);
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
