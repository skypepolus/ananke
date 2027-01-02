#include "qwen35_install.h"
#include "muse_install.h"

#include <CommonCrypto/CommonDigest.h>
#include <curl/curl.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <signal.h>
#include <spawn.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <sys/file.h>
#include <sys/statvfs.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "buf.h"
#include "json.h"

extern char **environ;

enum { DISK_MARGIN_GIB = 2, MAX_URL = 2048, MAX_PATH = 4096 };
#define DISK_MARGIN ((uint64_t)DISK_MARGIN_GIB << 30)
#define QWEN_WEIGHTS "qwen3_5_weights_aot.bin"
#define QWEN_VISION "qwen3_5_vision_aot.bin"
#define QWEN_VOCAB "qwen_vocab_aot.bin"

static const char *MUSE_REPOSITORY =
    "meta-models/Muse-Glimmer-1.5-30B-GGUF";
static const char *MUSE_REVISION =
    "916bf4e6737f6e99751310a7d4c569f21da516aa";
static const char *MUSE_GGUF =
    "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf";
static const char *MUSE_GGUF_SHA256 =
    "ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91";
static const char *MUSE_MMPROJ =
    "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf";
static const char *MUSE_MMPROJ_SHA256 =
    "7b7ccaf0d05732d42c6c41add16616086cffdf426c7c55b9460db82429da2827";
static const uint64_t MUSE_GGUF_BYTES =
    UINT64_C(15686273440);
static const uint64_t MUSE_MMPROJ_BYTES =
    UINT64_C(1664293760);
static const char MUSE_WEIGHTS[] =
    "muse_glimmer_weights_aot.bin";
static const char MUSE_VISION[] =
    "muse_glimmer_vision_aot.bin";
static const char MUSE_VOCAB[] =
    "muse_vocab_aot.bin";
static const char MUSE_CONTROLS[] =
    "muse_tokens.c";
static const char MUSE_TOKENIZER[] =
    "tokenizer.json";
static const char MUSE_TEXT_SHA256[] =
    "5e2c43858387ff3c38948d546180f3cbfba63fb56e4e7d33e9fe55caac1c9340";
static const char MUSE_VOCAB_SHA256[] =
    "22eee1b4e0b48a8bc5466769354d575e4f45310bbcaeb427356fa510edfe08c9";
static const char MUSE_CONTROLS_SHA256[] =
    "3db8b81e9a0a00e338a4f7b2c19456f73f6fad1465cd15274594bd4f70ae2bfc";

static const char *MODEL = "qwen3.8-27b";
static const char *QWEN_512K_NATIVE_MODEL = "qwen3.8-27b-512k-q4_k_m";
static const char *QWEN_512K_KIVI_MODEL = "qwen3.8-27b-512k-kivi8-g128-q4_k_m";
static const char *REPOSITORY = "Qwen/Qwen3.8-27B";
static const char *REVISION = "37561816e66b5b9153b1b64c10968c18c1e6f4a0";
static const char *LICENSE_ID = "apache-2.0";
static const char *RUNTIME_FILES[] = {
    "LICENSE", "README.md", "chat_template.jinja", "config.json", "generation_config.json",
    "merges.txt", "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json",
    "video_preprocessor_config.json", "vocab.json"
};
static const char *GRANITE_NATIVE_MODEL = "granite-4.2-30b-512k-q4_k_m";
static const char *GRANITE_KIVI_MODEL = "granite-4.2-30b-512k-kivi8-g128-q4_k_m";
static const char *GRANITE_ASSET_MODEL = "granite-4.2-30b";
static const char *GRANITE_REPOSITORY = "ibm-granite/granite-4.2-30b";
static const char *GRANITE_REVISION = "9e668ce1c538387ef24d3644e9b0606647762636";
static const char *GRANITE_RUNTIME_FILES[] = {
    "README.md", "config.json", "generation_config.json", "chat_template.jinja",
    "merges.txt", "tokenizer.json", "tokenizer_config.json",
    "special_tokens_map.json", "vocab.json"
};
static volatile sig_atomic_t cancelled;
static int progress_json;
static double last_progress;
static size_t file_write(void *data, size_t item, size_t count, void *opaque);

typedef struct {
    char *name;
    char *sha256;
    uint64_t size;
} RemoteFile;

typedef struct {
    char base[MAX_URL];
    char token[4096];
    CURL *curl;
} Remote;

typedef struct {
    RemoteFile *items;
    size_t count;
} Manifest;

typedef struct {
    FILE *file;
    uint64_t position;
    uint64_t total;
    char label[128];
} DownloadSink;

typedef struct {
    unsigned char *data;
    size_t size, capacity, expected;
} MemorySink;

typedef struct {
    CURL *curl;
    uint64_t start;
    uint64_t total;
    uint64_t last;
    int valid_start;
    DownloadSink *sink;
} RangeHeader;

typedef struct {
    char prefix[MAX_PATH];
    char family[MAX_PATH];
    char fp16[MAX_PATH];
    char q4[MAX_PATH];
    char vision[MAX_PATH];
    char vocabulary[MAX_PATH];
    char source[MAX_PATH];
    char temporary_fp16_marker[MAX_PATH];
    int want_fp16, want_q4, keep_fp16, make_fp16, make_q4, make_vision, make_vocabulary, force;
} Work;

typedef struct {
    char prefix[MAX_PATH];
    char family[MAX_PATH];
    char q4[MAX_PATH];
    char vocabulary[MAX_PATH];
    char source[MAX_PATH];
    int make_q4, make_vocabulary, force;
} GraniteWork;

typedef struct {
    char prefix[MAX_PATH];
    char family[MAX_PATH];
    char weights[MAX_PATH];
    char vision[MAX_PATH];
    char vocabulary[MAX_PATH];
    char controls[MAX_PATH];
    char tokenizer[MAX_PATH];
    char manifest[MAX_PATH];
    int force;
    int make_weights;
    int make_vision;
    int make_vocabulary;
} MuseWork;

static void converter_progress(
    void *opaque, const char *tensor, size_t done, size_t total);
static int atomic_muse_weights(
    const char *input, uint64_t input_size, const char *destination,
    const Qwen35Source *source, int vision,
    char *error, size_t error_size);
static int atomic_muse_vocabulary(
    const char *input, uint64_t input_size,
    const char *vocabulary, const char *controls, const char *tokenizer,
    const Qwen35Source *source, char *error, size_t error_size);
static int invalidate_manifest(
    const char *prefix, const char *model,
    char *error, size_t error_size);

static double monotonic_seconds(void) {
    struct timespec time;
    clock_gettime(CLOCK_MONOTONIC, &time);
    return (double)time.tv_sec + (double)time.tv_nsec / 1000000000.0;
}

static int path_join(char *out, size_t size, const char *left, const char *right) {
    int n = snprintf(out, size, "%s/%s", left, right);
    return n < 0 || (size_t)n >= size ? -1 : 0;
}

static int make_directory(const char *path, mode_t mode) {
    char copy[MAX_PATH], *at;
    size_t length;
    if (snprintf(copy, sizeof copy, "%s", path) >= (int)sizeof copy) return -1;
    length = strlen(copy);
    while (length > 1 && copy[length - 1] == '/') copy[--length] = '\0';
    for (at = copy + 1; *at; at++) {
        if (*at != '/') continue;
        *at = '\0';
        if (mkdir(copy, mode) && errno != EEXIST) return -1;
        *at = '/';
    }
    return mkdir(copy, mode) && errno != EEXIST ? -1 : 0;
}

static int parent_directory(const char *path, char *out, size_t size) {
    const char *slash = strrchr(path, '/');
    size_t length;
    if (!slash) return -1;
    length = (size_t)(slash - path);
    if (length >= size) return -1;
    memcpy(out, path, length);
    out[length] = '\0';
    return 0;
}

static int copy_file(const char *source, const char *destination) {
    FILE *from = fopen(source, "rb"), *to = NULL;
    char temporary[MAX_PATH], buffer[1024 * 1024];
    size_t count;
    int ok = -1;
    if (!from) return -1;
    if (snprintf(temporary, sizeof temporary, "%s.tmp", destination) >= (int)sizeof temporary) goto done;
    to = fopen(temporary, "wb");
    if (!to) goto done;
    while ((count = fread(buffer, 1, sizeof buffer, from))) {
        if (cancelled) goto done;
        if (fwrite(buffer, 1, count, to) != count) goto done;
    }
    if (ferror(from) || fflush(to) || fsync(fileno(to))) goto done;
    if (fclose(to)) { to = NULL; goto done; }
    to = NULL;
    if (cancelled || chmod(temporary, 0644)) goto done;
    if (rename(temporary, destination)) goto done;
    ok = 0;
done:
    if (to) fclose(to);
    fclose(from);
    if (ok) unlink(temporary);
    return ok;
}

static void event(const char *kind, const char *phase, const char *message,
                  const char *label, uint64_t current, uint64_t total) {
    Buf out = {0};
    buf_puts(&out, "{\"event\":");
    json_put_str(&out, kind);
    if (phase) { buf_puts(&out, ",\"phase\":"); json_put_str(&out, phase); }
    if (message) { buf_puts(&out, ",\"message\":"); json_put_str(&out, message); }
    if (label) { buf_puts(&out, ",\"label\":"); json_put_str(&out, label); }
    if (current || total) buf_printf(&out, ",\"current\":%" PRIu64 ",\"total\":%" PRIu64, current, total);
    buf_putc(&out, '}');
    if (progress_json) printf("%s\n", out.p ? out.p : "{}"), fflush(stdout);
    else if (message) fprintf(stderr, "%s\n", message);
    buf_free(&out);
}

static void phase(const char *name, const char *message) {
    event("phase", name, message, NULL, 0, 0);
}

static void progress(const char *label, uint64_t current, uint64_t total) {
    double now = monotonic_seconds();
    if ((!total || current < total) && now - last_progress < 0.25) return;
    last_progress = now;
    event("progress", NULL, NULL, label, current, total);
    if (!progress_json && total) {
        fprintf(stderr, "\r%s %5.1f%%", label, 100.0 * (double)current / (double)total);
        if (current == total) fputc('\n', stderr);
        fflush(stderr);
    }
}

static size_t memory_write(void *data, size_t item, size_t count, void *opaque) {
    MemorySink *sink = opaque;
    size_t length = item * count, needed = sink->size + length;
    if (cancelled) return 0;
    if (sink->expected && needed > sink->expected) return 0;
    if (needed > sink->capacity) {
        size_t capacity = sink->capacity ? sink->capacity * 2 : 65536;
        unsigned char *more;
        while (capacity < needed) capacity *= 2;
        more = realloc(sink->data, capacity);
        if (!more) return 0;
        sink->data = more;
        sink->capacity = capacity;
    }
    memcpy(sink->data + sink->size, data, length);
    sink->size += length;
    return length;
}

static size_t header_write(void *data, size_t item, size_t count, void *opaque) {
    RangeHeader *header = opaque;
    size_t length = item * count;
    char line[512];
    uint64_t first = 0, last = 0, total = 0;
    if (length && length < sizeof line) {
        memcpy(line, data, length);
        line[length] = '\0';
        while (length && (line[length - 1] == '\r' || line[length - 1] == '\n')) line[--length] = '\0';
        if (!strncasecmp(line, "Content-Range:", 14) &&
            sscanf(line + 14, " bytes %" SCNu64 "-%" SCNu64 "/%" SCNu64, &first, &last, &total) == 3) {
            header->valid_start = first == header->start && last >= first && total > last;
            header->total = total;
            header->last = last;
            if (header->sink) header->sink->total = total;
        }
    }
    return item * count;
}

static int transfer_progress(void *opaque, curl_off_t download_total, curl_off_t downloaded,
                             curl_off_t upload_total, curl_off_t uploaded) {
    (void)opaque;
    (void)download_total;
    (void)downloaded;
    (void)upload_total;
    (void)uploaded;
    return cancelled ? 1 : 0;
}

static int add_auth(Remote *remote, struct curl_slist **headers) {
    if (remote->token[0]) {
        char value[4200];
        if (snprintf(value, sizeof value, "Authorization: Bearer %s", remote->token) >= (int)sizeof value)
            return -1;
        *headers = curl_slist_append(*headers, value);
        if (!*headers) return -1;
    }
    return 0;
}

static int url_for(Remote *remote, const char *name, char *url, size_t size) {
    CURL *curl = remote->curl ? remote->curl : curl_easy_init();
    char *escaped = NULL;
    const char *at = name;
    Buf path = {0};
    int rc = -1;
    if (!curl) goto done;
    while (*at) {
        const char *slash = strchr(at, '/');
        size_t part = slash ? (size_t)(slash - at) : strlen(at);
        char *temporary = malloc(part + 1);
        if (!temporary) goto done;
        memcpy(temporary, at, part);
        temporary[part] = '\0';
        escaped = curl_easy_escape(curl, temporary, (int)part);
        free(temporary);
        if (!escaped) goto done;
        if (path.n) buf_putc(&path, '/');
        buf_puts_dynamic(&path, escaped);
        curl_free(escaped);
        escaped = NULL;
        if (!slash) break;
        at = slash + 1;
    }
    if (snprintf(url, size, "%s/%s", remote->base, path.p ? path.p : "") >= (int)size) goto done;
    rc = 0;
done:
    curl_free(escaped);
    buf_free(&path);
    if (!remote->curl) curl_easy_cleanup(curl);
    return rc;
}

static int curl_request(Remote *remote, const char *url, const char *range, uint64_t range_start,
                        size_t expected,
                        void *context, size_t (*write)(void *, size_t, size_t, void *),
                        char *error, size_t error_size) {
    CURL *easy = curl_easy_init();
    struct curl_slist *headers = NULL;
    CURLcode code = CURLE_FAILED_INIT;
    long status = 0;
    RangeHeader range_header = {easy, range_start, 0, 0, 0,
                                write == file_write ? context : NULL};
    if (!easy) return snprintf(error, error_size, "cannot create libcurl request"), -1;
    curl_easy_setopt(easy, CURLOPT_URL, url);
    curl_easy_setopt(easy, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(easy, CURLOPT_CONNECTTIMEOUT, 30L);
    curl_easy_setopt(easy, CURLOPT_TIMEOUT, 180L);
    curl_easy_setopt(easy, CURLOPT_NOSIGNAL, 1L);
    curl_easy_setopt(easy, CURLOPT_WRITEFUNCTION, write);
    curl_easy_setopt(easy, CURLOPT_WRITEDATA, context);
    curl_easy_setopt(easy, CURLOPT_HEADERFUNCTION, header_write);
    curl_easy_setopt(easy, CURLOPT_HEADERDATA, &range_header);
    curl_easy_setopt(easy, CURLOPT_NOPROGRESS, 0L);
    curl_easy_setopt(easy, CURLOPT_XFERINFOFUNCTION, transfer_progress);
    if (range) {
        headers = curl_slist_append(headers, "Accept-Encoding: identity");
        char value[256];
        snprintf(value, sizeof value, "Range: %s", range);
        headers = curl_slist_append(headers, value);
    }
    if (add_auth(remote, &headers)) goto done;
    curl_easy_setopt(easy, CURLOPT_HTTPHEADER, headers);
    code = curl_easy_perform(easy);
    curl_easy_getinfo(easy, CURLINFO_RESPONSE_CODE, &status);
done:
    curl_slist_free_all(headers);
    curl_easy_cleanup(easy);
    if (cancelled) return snprintf(error, error_size, "installation cancelled"), -1;
    if (code != CURLE_OK || (range ? status != 206 : (status < 200 || status >= 300))) {
        snprintf(error, error_size, "HTTPS request failed (%s%s%ld): %s",
                 range ? "range " : "", range ? "" : "HTTP ", status,
                 code == CURLE_OK ? "unexpected response" : curl_easy_strerror(code));
        return -1;
    }
    if (range && (!range_header.valid_start ||
                  (expected && range_header.last - range_header.start + 1 != expected))) {
        snprintf(error, error_size, "range response has invalid Content-Range or byte count");
        return -1;
    }
    return 0;
}

static int memory_get(Remote *remote, const char *url, char **out, size_t *length,
                      char *error, size_t error_size) {
    MemorySink sink = {0};
    if (curl_request(remote, url, NULL, 0, 0, &sink, memory_write, error, error_size)) return -1;
    unsigned char *resized = realloc(sink.data, sink.size + 1);
    if (!resized) {
        free(sink.data);
        return snprintf(error, error_size, "out of memory downloading metadata"), -1;
    }
    sink.data = resized;
    sink.data[sink.size] = 0;
    *out = (char *)sink.data;
    *length = sink.size;
    return 0;
}

static int sha_file(const char *path, char digest[65]) {
    CC_SHA256_CTX context;
    unsigned char value[CC_SHA256_DIGEST_LENGTH], buffer[1024 * 1024];
    FILE *file = fopen(path, "rb");
    size_t count;
    if (!file) return -1;
    CC_SHA256_Init(&context);
    while ((count = fread(buffer, 1, sizeof buffer, file))) {
        if (cancelled) { fclose(file); return -1; }
        CC_SHA256_Update(&context, buffer, (CC_LONG)count);
    }
    int failed = ferror(file);
    if (fclose(file)) failed = 1;
    if (failed || cancelled) return -1;
    CC_SHA256_Final(value, &context);
    for (size_t i = 0; i < sizeof value; i++) snprintf(digest + i * 2, 3, "%02x", value[i]);
    return 0;
}

static int download_file(Remote *remote, const char *name, uint64_t expected_size, const char *expected_hash,
                         const char *destination, char *error, size_t error_size) {
    char url[MAX_URL], partial[MAX_PATH], hash[65], range[128];
    struct stat st;
    uint64_t start = 0;
    FILE *file = NULL;
    DownloadSink sink = {0};
    int rc = -1;
    if (snprintf(partial, sizeof partial, "%s.part", destination) >= (int)sizeof partial ||
        url_for(remote, name, url, sizeof url)) return snprintf(error, error_size, "download path is too long"), -1;
    if (!stat(destination, &st) && (expected_hash ? (!sha_file(destination, hash) &&
                                                     !strcmp(hash, expected_hash)) :
                                                     (uint64_t)st.st_size == expected_size)) return 0;
    if (!stat(partial, &st)) start = (uint64_t)st.st_size;
    if (start == expected_size &&
        (!expected_hash || (!sha_file(partial, hash) && !strcmp(hash, expected_hash)))) {
        if (!rename(partial, destination)) return 0;
        return snprintf(error, error_size, "cannot finish resumed download of %s", name), -1;
    }
    for (int attempt = 0; attempt < 3 && rc; attempt++) {
        file = fopen(partial, start ? "ab" : "wb");
        if (!file) break;
        sink = (DownloadSink){file, start, expected_size, {0}};
        snprintf(range, sizeof range, "bytes=%" PRIu64 "-", start);
        snprintf(sink.label, sizeof sink.label, "%s", name);
        if (cancelled) {
            rc = -1;
            fclose(file);
            file = NULL;
            break;
        }
        rc = curl_request(remote, url, range, start, 0, &sink, file_write, error, error_size);
        if (!rc && (fflush(file) || fsync(fileno(file)))) {
            snprintf(error, error_size, "cannot write download of %s", name);
            rc = -1;
        }
        if (fclose(file) && !rc) {
            snprintf(error, error_size, "cannot close download of %s", name);
            rc = -1;
        }
        file = NULL;
        if (rc) {
            unlink(partial);
            start = 0;
            if (cancelled) break;
            sleep((unsigned)(1u << attempt));
        }
    }
    if (file) fclose(file);
    if (!rc && expected_hash && (sha_file(partial, hash) || strcmp(hash, expected_hash))) {
        snprintf(error, error_size, "checksum mismatch for %s", name);
        unlink(partial);
        rc = -1;
    }
    if (!rc && !expected_hash && (!stat(partial, &st) && (uint64_t)st.st_size != expected_size)) {
        snprintf(error, error_size, "short download for %s", name);
        unlink(partial);
        rc = -1;
    }
    if (!rc && cancelled) {
        snprintf(error, error_size, "installation cancelled");
        rc = -1;
    }
    if (!rc && rename(partial, destination)) {
        snprintf(error, error_size, "cannot finish download of %s", name);
        rc = -1;
    }
    return rc;
}

static size_t file_write(void *data, size_t item, size_t count, void *opaque) {
    DownloadSink *sink = opaque;
    size_t length = item * count;
    if (cancelled) return 0;
    if (fwrite(data, 1, length, sink->file) != length) return 0;
    sink->position += length;
    progress(sink->label, sink->position, sink->total);
    return length;
}

static int remote_read(void *opaque, const char *shard, uint64_t offset, void *output,
                       size_t count, char *error, size_t error_size) {
    Remote *remote = opaque;
    MemorySink sink = {(unsigned char *)output, 0, count, count};
    char url[MAX_URL], range[256];
    if (url_for(remote, shard, url, sizeof url)) return snprintf(error, error_size, "shard URL is too long"), -1;
    snprintf(range, sizeof range, "bytes=%" PRIu64 "-%" PRIu64, offset, offset + count - 1);
    for (int attempt = 0; attempt < 3; attempt++) {
        sink.size = 0;
        if (cancelled) return snprintf(error, error_size, "installation cancelled"), -1;
        if (!curl_request(remote, url, range, offset, count, &sink, memory_write, error, error_size) &&
            sink.size == count) return 0;
        if (cancelled) return snprintf(error, error_size, "installation cancelled"), -1;
        sleep((unsigned)(1u << attempt));
    }
    return -1;
}

static void manifest_free(Manifest *manifest) {
    for (size_t i = 0; i < manifest->count; i++) {
        free(manifest->items[i].name);
        free(manifest->items[i].sha256);
    }
    free(manifest->items);
    memset(manifest, 0, sizeof *manifest);
}

static RemoteFile *manifest_get(Manifest *manifest, const char *name) {
    for (size_t i = 0; i < manifest->count; i++)
        if (!strcmp(manifest->items[i].name, name)) return &manifest->items[i];
    return NULL;
}

static int manifest_load_for(Remote *remote, Manifest *manifest, const char *repository,
                             const char *revision, const char *model,
                             char *error, size_t error_size) {
    char api[MAX_URL], *text = NULL;
    size_t length;
    JVal *root = NULL;
    const JVal *sha, *siblings;
    if (snprintf(api, sizeof api,
                 "https://huggingface.co/api/models/%s/revision/%s?blobs=true",
                 repository, revision) >= (int)sizeof api ||
        memory_get(remote, api, &text, &length, error, error_size) ||
        !(root = json_parse(text, length))) {
        free(text);
        json_free(root);
        return error[0] ? -1 : snprintf(error, error_size, "cannot parse model manifest"), -1;
    }
    sha = json_get(root, "sha");
    siblings = json_get(root, "siblings");
    if (!sha || sha->type != J_STR || strcmp(sha->str, revision) ||
        !siblings || siblings->type != J_ARR) {
        snprintf(error, error_size, "Hugging Face revision changed while resolving %s", model);
        goto fail;
    }
    manifest->items = calloc(siblings->count, sizeof *manifest->items);
    if (!manifest->items) goto memory;
    for (size_t i = 0; i < siblings->count; i++) {
        const JVal *name = json_get(siblings->items[i], "rfilename");
        const JVal *size = json_get(siblings->items[i], "size");
        const JVal *lfs = json_get(siblings->items[i], "lfs");
        const JVal *hash = lfs && lfs->type == J_OBJ ? json_get(lfs, "sha256") : NULL;
        RemoteFile *item;
        if (!name || name->type != J_STR || !size || size->type != J_NUM ||
            size->num < 0 || size->num > 9007199254740991.0) continue;
        item = &manifest->items[manifest->count++];
        item->name = strdup(name->str);
        item->size = (uint64_t)size->num;
        if (hash && hash->type == J_STR) item->sha256 = strdup(hash->str);
        if (!item->name) goto memory;
    }
    {
        const JVal *card = json_get(root, "cardData");
        const JVal *license = card && card->type == J_OBJ ? json_get(card, "license") : NULL;
        if (license && license->type == J_STR && strcmp(license->str, LICENSE_ID)) {
            snprintf(error, error_size, "model repository license changed; review before proceeding");
            goto fail;
        }
    }
    free(text);
    json_free(root);
    return 0;
memory:
    snprintf(error, error_size, "out of memory loading model manifest");
fail:
    free(text);
    json_free(root);
    manifest_free(manifest);
    return -1;
}

static int manifest_load(Remote *remote, Manifest *manifest, char *error, size_t error_size) {
    return manifest_load_for(remote, manifest, REPOSITORY, REVISION, MODEL,
                             error, error_size);
}

static int regular_file(const char *path) {
    struct stat st;
    return !stat(path, &st) && S_ISREG(st.st_mode) && st.st_size > 0;
}

static uint32_t read_le32(const unsigned char *p) {
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

static uint64_t read_le64(const unsigned char *p) {
    return (uint64_t)read_le32(p) | (uint64_t)read_le32(p + 4) << 32;
}

static int qwen_asset_valid(const char *path, int vocabulary) {
    unsigned char header[60], entry[64];
    struct stat st;
    FILE *file = fopen(path, "rb");
    int valid = 0;
    if (!file) return 0;
    if (fstat(fileno(file), &st) || !S_ISREG(st.st_mode) || st.st_size < 0) goto done;
    size_t header_size = vocabulary ? sizeof header : 32;
    if (fread(header, 1, header_size, file) != header_size) goto done;
    if (vocabulary) {
        uint64_t size = (uint64_t)st.st_size;
        valid = !memcmp(header, "AOTV", 4) && read_le32(header + 4) == 2 &&
                read_le32(header + 8) > 0 && read_le64(header + 44) == size &&
                read_le64(header + 20) >= sizeof header && read_le64(header + 20) < size &&
                read_le64(header + 28) < size && read_le64(header + 36) < size &&
                read_le64(header + 52) < size;
    } else {
        uint64_t size = (uint64_t)st.st_size;
        uint32_t count = read_le32(header + 8);
        uint64_t table_end = 32 + (uint64_t)count * sizeof entry;
        if (memcmp(header, "AOTW", 4) || read_le32(header + 4) != 1 || !count ||
            read_le64(header + 16) != size || table_end > size) goto done;
        for (uint32_t i = 0; i < count; i++) {
            if (fread(entry, 1, sizeof entry, file) != sizeof entry) goto done;
            uint64_t offset = read_le64(entry + 48), length = read_le64(entry + 56);
            if (!entry[0] || !length || offset < table_end || offset > size || length > size - offset) goto done;
        }
        valid = 1;
    }
done:
    fclose(file);
    return valid;
}

static JVal *read_manifest(const char *path) {
    FILE *file = fopen(path, "rb");
    char *text = NULL;
    JVal *root = NULL;
    long length;
    if (!file) return NULL;
    if (fseek(file, 0, SEEK_END) || (length = ftell(file)) < 0 ||
        length > 1024 * 1024 || fseek(file, 0, SEEK_SET)) goto done;
    text = malloc((size_t)length + 1);
    if (!text || fread(text, 1, (size_t)length, file) != (size_t)length) goto done;
    text[length] = '\0';
    root = json_parse(text, (size_t)length);
done:
    free(text);
    fclose(file);
    return root;
}

static int manifest_matches(const JVal *root, const char *repo, const char *revision) {
    const JVal *id = json_get(root, "repo_id");
    const JVal *rev = json_get(root, "revision");
    const JVal *license = json_get(root, "license");
    const JVal *accepted = json_get(root, "license_accepted");
    return id && id->type == J_STR && !strcmp(id->str, repo) &&
           rev && rev->type == J_STR && !strcmp(rev->str, revision) &&
           license && license->type == J_STR && !strcmp(license->str, LICENSE_ID) &&
           accepted && accepted->type == J_BOOL && accepted->boolean;
}

static int qwen_record_matches(const JVal *root, const Work *work, const char *label, const char *path,
                               int allow_missing_hash) {
    const JVal *installed = json_get(root, "installed");
    const JVal *record = json_get(installed, label);
    const JVal *name = json_get(record, "path");
    const JVal *bytes = json_get(record, "bytes");
    const JVal *hash = json_get(record, "sha256");
    char digest[65];
    struct stat st;
    size_t prefix_length = strlen(work->prefix);
    if (!(name && name->type == J_STR && bytes && bytes->type == J_NUM &&
           !strncmp(path, work->prefix, prefix_length) && path[prefix_length] == '/' &&
           !strcmp(name->str, path + prefix_length + 1) &&
           !stat(path, &st) && S_ISREG(st.st_mode) && st.st_size > 0)) return 0;
    if (hash && (hash->type != J_STR || sha_file(path, digest) || strcmp(hash->str, digest))) return -1;
    return (hash || allow_missing_hash) && bytes->num == (double)st.st_size &&
           qwen_asset_valid(path, !strcmp(label, "vocabulary"));
}

static int qwen_metadata_complete(const Work *work) {
    char path[MAX_PATH], digest[65];
    static const char *required[] = {"config.json", "tokenizer.json"};
    if (snprintf(path, sizeof path, "%s/models/%s/aot-manifest.json", work->prefix, MODEL) >= (int)sizeof path)
        return 0;
    JVal *root = read_manifest(path);
    int complete = root && manifest_matches(root, REPOSITORY, REVISION);
    const JVal *hashes = root ? json_get(root, "source_sha256") : NULL;
    for (size_t i = 0; complete && i < sizeof(required) / sizeof(required[0]); i++) {
        const JVal *hash = json_get(hashes, required[i]);
        if (!hash || hash->type != J_STR ||
            snprintf(path, sizeof path, "%s/models/%s/%s", work->prefix, MODEL, required[i]) >= (int)sizeof path ||
            sha_file(path, digest) || strcmp(hash->str, digest)) complete = 0;
    }
    if (complete && work->want_fp16) complete = qwen_record_matches(root, work, "fp16", work->fp16, 0) == 1;
    if (complete && work->want_q4) complete = qwen_record_matches(root, work, "q4_k_m", work->q4, 0) == 1;
    if (complete) complete = qwen_record_matches(root, work, "vision", work->vision, 0) == 1 &&
                             qwen_record_matches(root, work, "vocabulary", work->vocabulary, 0) == 1;
    json_free(root);
    return complete;
}

static uint64_t free_bytes(const char *path) {
    struct statvfs fs;
    char existing[MAX_PATH], *slash;
    snprintf(existing, sizeof existing, "%s", path);
    while (statvfs(existing, &fs) && (slash = strrchr(existing, '/'))) {
        *slash = '\0';
        if (!existing[0]) return UINT64_MAX;
    }
    return (uint64_t)fs.f_bavail * (uint64_t)fs.f_frsize;
}

static int work_init(Work *work, const char *prefix, int fp16, int q4, int force,
                     char *error, size_t error_size) {
    char manifest_path[MAX_PATH];
    JVal *manifest;
    int known = 0, fp16_ok, q4_ok, vision_ok, vocabulary_ok;
    memset(work, 0, sizeof *work);
    if (!prefix[0] || prefix[0] != '/' || snprintf(work->prefix, sizeof work->prefix, "%s", prefix) >=
        (int)sizeof work->prefix) return -1;
    if (snprintf(work->family, sizeof work->family, "%s/bin/%s", prefix, MODEL) >= (int)sizeof work->family ||
        snprintf(work->fp16, sizeof work->fp16, "%s/fp16/%s", work->family, QWEN_WEIGHTS) >= (int)sizeof work->fp16 ||
        snprintf(work->q4, sizeof work->q4, "%s/q4_k_m/%s", work->family, QWEN_WEIGHTS) >= (int)sizeof work->q4 ||
        snprintf(work->vision, sizeof work->vision, "%s/%s", work->family, QWEN_VISION) >= (int)sizeof work->vision ||
        snprintf(work->vocabulary, sizeof work->vocabulary, "%s/%s", work->family, QWEN_VOCAB) >= (int)sizeof work->vocabulary ||
        snprintf(work->temporary_fp16_marker, sizeof work->temporary_fp16_marker,
                 "%s/.q4-fp16-temporary", work->family) >= (int)sizeof work->temporary_fp16_marker ||
        snprintf(work->source, sizeof work->source, "%s/.aot-downloads/%s", prefix, MODEL) >= (int)sizeof work->source)
        return -1;
    if (make_directory(prefix, 0755)) return -1;
    if (snprintf(manifest_path, sizeof manifest_path, "%s/models/%s/aot-manifest.json", prefix, MODEL) >=
        (int)sizeof manifest_path) return -1;
    manifest = read_manifest(manifest_path);
    known = manifest && manifest_matches(manifest, REPOSITORY, REVISION);
    const char *labels[] = {"fp16", "q4_k_m", "vision", "vocabulary"};
    const char *paths[] = {work->fp16, work->q4, work->vision, work->vocabulary};
    int valid[4];
    for (size_t i = 0; i < 4; i++) {
        valid[i] = known ? qwen_record_matches(manifest, work, labels[i], paths[i], 1) :
                           qwen_asset_valid(paths[i], i == 3);
        if (valid[i] < 0) {
            snprintf(error, error_size, "cannot verify checksum of installed %s; move it aside before retrying",
                     labels[i]);
            json_free(manifest);
            return -1;
        }
    }
    fp16_ok = valid[0];
    q4_ok = valid[1];
    vision_ok = valid[2];
    vocabulary_ok = valid[3];
    json_free(manifest);
    work->force = force;
    work->want_fp16 = fp16;
    work->want_q4 = q4;
    work->make_q4 = q4 && (force || !q4_ok);
    work->keep_fp16 = fp16 || (fp16_ok && access(work->temporary_fp16_marker, F_OK));
    work->make_fp16 = (force || !fp16_ok) && fp16;
    work->make_vision = force || !vision_ok;
    work->make_vocabulary = force || !vocabulary_ok;
    return 0;
}

static int granite_manifest_complete(const GraniteWork *work) {
    char path[MAX_PATH], digest[65];
    static const char *required[] = {"config.json", "tokenizer.json"};
    if (snprintf(path, sizeof path, "%s/models/%s/aot-manifest.json",
                 work->prefix, GRANITE_ASSET_MODEL) >= (int)sizeof path)
        return 0;
    JVal *root = read_manifest(path);
    int complete = root && manifest_matches(
        root, GRANITE_REPOSITORY, GRANITE_REVISION);
    const JVal *precision = root ? json_get(root, "precision") : NULL;
    const JVal *aot_hash = root ? json_get(root, "aot_sha256") : NULL;
    const JVal *vocab_hash = root ? json_get(root, "vocabulary_sha256") : NULL;
    const JVal *hashes = root ? json_get(root, "source_sha256") : NULL;
    complete = complete && precision && precision->type == J_STR &&
               !strcmp(precision->str, "q4_k_m") &&
               qwen_asset_valid(work->q4, 0) &&
               qwen_asset_valid(work->vocabulary, 1);
    if (complete && (!aot_hash || aot_hash->type != J_STR ||
                     sha_file(work->q4, digest) || strcmp(aot_hash->str, digest)))
        complete = 0;
    if (complete && vocab_hash) {
        if (vocab_hash->type != J_STR || sha_file(work->vocabulary, digest) ||
            strcmp(vocab_hash->str, digest)) complete = 0;
    }
    for (size_t i = 0; complete && i < sizeof(required) / sizeof(required[0]); i++) {
        const JVal *hash = json_get(hashes, required[i]);
        if (!hash || hash->type != J_STR ||
            snprintf(path, sizeof path, "%s/models/%s/%s",
                     work->prefix, GRANITE_ASSET_MODEL, required[i]) >= (int)sizeof path ||
            sha_file(path, digest) || strcmp(hash->str, digest)) complete = 0;
    }
    json_free(root);
    return complete;
}

static int granite_work_init(GraniteWork *work, const char *prefix, int force,
                             char *error, size_t error_size) {
    char manifest_path[MAX_PATH];
    JVal *manifest;
    int manifest_ok;
    memset(work, 0, sizeof *work);
    if (!prefix[0] || prefix[0] != '/' ||
        snprintf(work->prefix, sizeof work->prefix, "%s", prefix) >= (int)sizeof work->prefix ||
        snprintf(work->family, sizeof work->family,
                 "%s/bin/granite-4.2/30b", prefix) >= (int)sizeof work->family ||
        snprintf(work->q4, sizeof work->q4,
                 "%s/q4_k_m/qwen_weights_aot.bin", work->family) >= (int)sizeof work->q4 ||
        snprintf(work->vocabulary, sizeof work->vocabulary,
                 "%s/qwen_vocab_aot.bin", work->family) >= (int)sizeof work->vocabulary ||
        snprintf(work->source, sizeof work->source,
                 "%s/.aot-downloads/%s", prefix, GRANITE_NATIVE_MODEL) >=
                 (int)sizeof work->source) {
        snprintf(error, error_size, "Granite install path is too long or not absolute");
        return -1;
    }
    if (make_directory(prefix, 0755)) return -1;
    if (snprintf(manifest_path, sizeof manifest_path,
                 "%s/models/%s/aot-manifest.json", prefix, GRANITE_ASSET_MODEL) >=
            (int)sizeof manifest_path)
        return -1;
    manifest = read_manifest(manifest_path);
    manifest_ok = manifest &&
                  manifest_matches(manifest, GRANITE_REPOSITORY, GRANITE_REVISION);
    int q4_ok = manifest_ok && qwen_asset_valid(work->q4, 0);
    int vocabulary_ok = manifest_ok && qwen_asset_valid(work->vocabulary, 1);
    if (manifest_ok) {
        const JVal *hash = json_get(manifest, "aot_sha256");
        const JVal *vocab_hash = json_get(manifest, "vocabulary_sha256");
        char digest[65];
        if (!hash || hash->type != J_STR ||
            !q4_ok || sha_file(work->q4, digest) ||
            strcmp(hash->str, digest)) q4_ok = 0;
        if (vocab_hash && (vocab_hash->type != J_STR ||
                           !vocabulary_ok ||
                           sha_file(work->vocabulary, digest) ||
                           strcmp(vocab_hash->str, digest)))
            vocabulary_ok = 0;
    }
    json_free(manifest);
    work->force = force;
    work->make_q4 = force || !q4_ok;
    work->make_vocabulary = force || !vocabulary_ok;
    return 0;
}

static int exact_file(
    const char *path, const char *expected, int vocabulary,
    int aot) {
    char digest[65];
    if (!regular_file(path)) return 0;
    if ((vocabulary || aot) &&
        !qwen_asset_valid(path, vocabulary))
        return 0;
    return !sha_file(path, digest) &&
        !strcmp(digest, expected);
}

static int muse_manifest_complete(const MuseWork *work) {
    JVal *manifest = read_manifest(work->manifest);
    const JVal *aot = manifest ? json_get(
        manifest, "aot_sha256") : NULL;
    const JVal *vision = manifest ? json_get(
        manifest, "vision_sha256") : NULL;
    const JVal *vocab = manifest ? json_get(
        manifest, "vocab_sha256") : NULL;
    const JVal *controls = manifest ? json_get(
        manifest, "controls_sha256") : NULL;
    const JVal *tokenizer = manifest ? json_get(
        manifest, "tokenizer_sha256") : NULL;
    int complete =
        manifest &&
        manifest_matches(manifest, MUSE_REPOSITORY, MUSE_REVISION) &&
        aot && aot->type == J_STR &&
        !strcmp(aot->str, MUSE_TEXT_SHA256) &&
        vision && vision->type == J_STR &&
        !strcmp(vision->str, MUSE_VISION_SHA256) &&
        vocab && vocab->type == J_STR &&
        !strcmp(vocab->str, MUSE_VOCAB_SHA256) &&
        controls && controls->type == J_STR &&
        !strcmp(controls->str, MUSE_CONTROLS_SHA256) &&
        tokenizer && tokenizer->type == J_STR &&
        !strcmp(tokenizer->str, MUSE_TOKENIZER_SHA256) &&
        exact_file(
            work->weights, MUSE_TEXT_SHA256, 0, 1) &&
        exact_file(
            work->vision, MUSE_VISION_SHA256, 0, 1) &&
        exact_file(
            work->vocabulary, MUSE_VOCAB_SHA256, 1, 0) &&
        exact_file(
            work->controls, MUSE_CONTROLS_SHA256, 0, 0) &&
        exact_file(
            work->tokenizer, MUSE_TOKENIZER_SHA256, 0, 0);
    json_free(manifest);
    return complete;
}

static int muse_work_init(
    MuseWork *work, const char *prefix, int force,
    char *error, size_t error_size) {
    memset(work, 0, sizeof *work);
    if (!prefix[0] || prefix[0] != '/' ||
        snprintf(
            work->prefix, sizeof work->prefix,
            "%s", prefix) >= (int)sizeof work->prefix ||
        snprintf(
            work->family, sizeof work->family,
            "%s/bin/%s", prefix, MUSE_MODEL) >=
            (int)sizeof work->family ||
        snprintf(
            work->weights, sizeof work->weights,
            "%s/q4_k/%s", work->family, MUSE_WEIGHTS) >=
            (int)sizeof work->weights ||
        snprintf(
            work->vision, sizeof work->vision,
            "%s/%s", work->family, MUSE_VISION) >=
            (int)sizeof work->vision ||
        snprintf(
            work->vocabulary, sizeof work->vocabulary,
            "%s/%s", work->family, MUSE_VOCAB) >=
            (int)sizeof work->vocabulary ||
        snprintf(
            work->controls, sizeof work->controls,
            "%s/models/%s/%s", prefix, MUSE_MODEL,
            MUSE_CONTROLS) >= (int)sizeof work->controls ||
        snprintf(
            work->tokenizer, sizeof work->tokenizer,
            "%s/models/%s/%s", prefix, MUSE_MODEL,
            MUSE_TOKENIZER) >= (int)sizeof work->tokenizer ||
        snprintf(
            work->manifest, sizeof work->manifest,
            "%s/models/%s/aot-manifest.json", prefix,
            MUSE_MODEL) >= (int)sizeof work->manifest)
        return snprintf(
            error, error_size,
            "Muse install path is too long or not absolute"), -1;
    if (make_directory(prefix, 0755)) return -1;
    work->force = force;
    work->make_weights =
        force ||
        !exact_file(
            work->weights, MUSE_TEXT_SHA256, 0, 1);
    work->make_vision =
        force ||
        !exact_file(
            work->vision, MUSE_VISION_SHA256, 0, 1);
    work->make_vocabulary =
        force ||
        !exact_file(
            work->vocabulary, MUSE_VOCAB_SHA256, 1, 0) ||
        !exact_file(
            work->controls, MUSE_CONTROLS_SHA256, 0, 0) ||
        !exact_file(
            work->tokenizer, MUSE_TOKENIZER_SHA256, 0, 0);
    return 0;
}

static int muse_disk_preflight(
    const MuseWork *work, char *error, size_t error_size) {
    uint64_t needed = 0, available = free_bytes(work->prefix);
    if (work->make_weights)
        needed += MUSE_OFFICIAL_TEXT_AOT_SIZE;
    if (work->make_vision)
        needed += MUSE_OFFICIAL_VISION_AOT_SIZE;
    if (work->make_vocabulary)
        needed += MUSE_OFFICIAL_VOCAB_SIZE +
            MUSE_OFFICIAL_CONTROLS_SIZE +
            MUSE_OFFICIAL_TOKENIZER_SIZE;
    if (needed) needed += DISK_MARGIN;
    if (needed > available)
        return snprintf(
            error, error_size,
            "this install needs about %.1f GiB of free disk under %s "
            "and %.1f GiB is available",
            (double)needed / (1ULL << 30),
            work->prefix,
            (double)available / (1ULL << 30)), -1;
    return 0;
}

static void emit_muse_plan(const MuseWork *work, const char *model) {
    const char *names[] = {
        "metadata", "weights_q4_k", "vision", "vocabulary"
    };
    int wanted[] = {
        1, work->make_weights, work->make_vision,
        work->make_vocabulary
    };
    int any = 0;
    Buf output = {0};
    buf_puts(&output, "{\"event\":\"plan\",\"model\":");
    json_put_str(&output, model);
    buf_puts(&output, ",\"revision\":\"");
    buf_puts(&output, MUSE_REVISION);
    buf_puts(&output, "\",\"precisions\":[\"q4_k\"],\"phases\":[");
    for (size_t index = 0;
         index < sizeof names / sizeof names[0]; index++) {
        if (!wanted[index]) continue;
        if (any) buf_putc(&output, ',');
        json_put_str(&output, names[index]);
        any = 1;
    }
    buf_puts(&output, "]}");
    if (progress_json)
        printf("%s\n", output.p), fflush(stdout);
    buf_free(&output);
}

static int write_muse_manifest(
    const MuseWork *work, char *error, size_t error_size) {
    char temporary[MAX_PATH];
    struct stat information = {0};
    FILE *file;
    if (snprintf(
            temporary, sizeof temporary,
            "%s.tmp", work->manifest) >= (int)sizeof temporary)
        return -1;
    unlink(temporary);
    file = fopen(temporary, "wb");
    if (!file)
        return snprintf(
            error, error_size, "cannot create Muse manifest"), -1;
    int failed =
        fprintf(
            file,
            "{\n"
            "  \"repo_id\":\"%s\",\n"
            "  \"revision\":\"%s\",\n"
            "  \"license\":\"apache-2.0\",\n"
            "  \"license_accepted\":true,\n"
            "  \"installer\":\"ananke-aot-install\",\n"
            "  \"source_file\":\"%s\",\n"
            "  \"source_sha256\":\"%s\",\n"
            "  \"vision_source_file\":\"%s\",\n"
            "  \"vision_source_sha256\":\"%s\",\n"
            "  \"streamed_weights\":true,\n"
            "  \"streamed_tokenizer\":true,\n"
            "  \"streamed_vision\":true,\n"
            "  \"text_assets_only\":false,\n"
            "  \"aot_sha256\":\"%s\",\n",
            MUSE_REPOSITORY, MUSE_REVISION, MUSE_GGUF,
            MUSE_GGUF_SHA256, MUSE_MMPROJ, MUSE_MMPROJ_SHA256,
            MUSE_TEXT_SHA256) < 0;
    failed |= stat(work->weights, &information);
    failed |= fprintf(
        file,
        "  \"aot_bytes\":%" PRIu64 ",\n"
        "  \"vision_sha256\":\"%s\",\n",
        (uint64_t)information.st_size,
        MUSE_VISION_SHA256) < 0;
    failed |= stat(work->vision, &information);
    failed |= fprintf(
        file,
        "  \"vision_bytes\":%" PRIu64 ",\n"
        "  \"vocab_sha256\":\"%s\",\n",
        (uint64_t)information.st_size,
        MUSE_VOCAB_SHA256) < 0;
    failed |= stat(work->vocabulary, &information);
    failed |= fprintf(
        file,
        "  \"vocab_bytes\":%" PRIu64 ",\n"
        "  \"controls_sha256\":\"%s\",\n",
        (uint64_t)information.st_size,
        MUSE_CONTROLS_SHA256) < 0;
    failed |= stat(work->controls, &information);
    failed |= fprintf(
        file,
        "  \"controls_bytes\":%" PRIu64 ",\n"
        "  \"tokenizer_sha256\":\"%s\",\n",
        (uint64_t)information.st_size,
        MUSE_TOKENIZER_SHA256) < 0;
    failed |= stat(work->tokenizer, &information);
    failed |= fprintf(
        file,
        "  \"tokenizer_json_bytes\":%" PRIu64 ",\n"
        "  \"tokenizer\":{\"vocab_size\":202048,"
        "\"ordinary_tokens\":200000,\"control_tokens\":2048,"
        "\"bos_token_id\":200000,\"eos_token_id\":200001,"
        "\"eot_token_id\":200008,\"padding_token_id\":200018},\n"
        "  \"installed\":{\n"
        "    \"q4_k\":{\"path\":\"bin/%s/q4_k/%s\","
        "\"bytes\":",
        (uint64_t)information.st_size,
        MUSE_MODEL, MUSE_WEIGHTS) < 0;
    struct stat weights_info = {0};
    struct stat vision_info = {0};
    struct stat vocabulary_info = {0};
    struct stat controls_info = {0};
    struct stat tokenizer_info = {0};
    failed |= stat(work->weights, &weights_info);
    failed |= stat(work->vision, &vision_info);
    failed |= stat(work->vocabulary, &vocabulary_info);
    failed |= stat(work->controls, &controls_info);
    failed |= stat(work->tokenizer, &tokenizer_info);
    failed |= fprintf(
        file,
        "%" PRIu64 ",\"sha256\":\"%s\"},\n"
        "    \"vocabulary\":{\"path\":\"bin/%s/%s\","
        "\"bytes\":%" PRIu64 ",\"sha256\":\"%s\"},\n"
        "    \"vision\":{\"path\":\"bin/%s/%s\","
        "\"bytes\":%" PRIu64 ",\"sha256\":\"%s\"},\n",
        (uint64_t)weights_info.st_size, MUSE_TEXT_SHA256,
        MUSE_MODEL, MUSE_VOCAB,
        (uint64_t)vocabulary_info.st_size, MUSE_VOCAB_SHA256,
        MUSE_MODEL, MUSE_VISION,
        (uint64_t)vision_info.st_size, MUSE_VISION_SHA256) < 0;
    failed |= fprintf(
        file,
        "    \"controls\":{\"path\":\"models/%s/%s\","
        "\"bytes\":%" PRIu64 ",\"sha256\":\"%s\"},\n"
        "    \"tokenizer\":{\"path\":\"models/%s/%s\","
        "\"bytes\":%" PRIu64 ",\"sha256\":\"%s\"}\n"
        "  }\n}\n",
        MUSE_MODEL, MUSE_CONTROLS,
        (uint64_t)controls_info.st_size,
        MUSE_CONTROLS_SHA256,
        MUSE_MODEL, MUSE_TOKENIZER,
        (uint64_t)tokenizer_info.st_size,
        MUSE_TOKENIZER_SHA256) < 0;
    if (failed || fflush(file) || fsync(fileno(file))) {
        fclose(file);
        unlink(temporary);
        return snprintf(
            error, error_size, "cannot write Muse manifest"), -1;
    }
    if (fclose(file) || cancelled ||
        chmod(temporary, 0644) ||
        rename(temporary, work->manifest)) {
        unlink(temporary);
        return snprintf(
            error, error_size,
            "cannot publish Muse manifest"), -1;
    }
    return 0;
}

static int install_muse(
    MuseWork *work, const char *model, char *error, size_t error_size) {
    Manifest manifest = {0};
    Remote remote = {0};
    Qwen35Source source;
    RemoteFile *weights, *vision;
    int result = -1;
    if (!work->make_weights && !work->make_vision &&
        !work->make_vocabulary &&
        muse_manifest_complete(work)) {
        phase(
            "finish",
            "muse-glimmer-1.5-30b is already installed");
        return 0;
    }
    if (cancelled)
        return snprintf(
            error, error_size, "installation cancelled"), -1;
    if (muse_disk_preflight(work, error, error_size) ||
        invalidate_manifest(
            work->prefix, MUSE_MODEL, error, error_size))
        return -1;
    emit_muse_plan(work, model);
    snprintf(
        remote.base, sizeof remote.base,
        "https://huggingface.co/%s/resolve/%s",
        MUSE_REPOSITORY, MUSE_REVISION);
    if (getenv("HF_TOKEN"))
        snprintf(
            remote.token, sizeof remote.token,
            "%s", getenv("HF_TOKEN"));
    remote.curl = curl_easy_init();
    if (!remote.curl)
        return snprintf(
            error, error_size, "cannot initialize HTTPS"), -1;
    source.context = &remote;
    source.read_range = remote_read;
    phase(
        "metadata",
        "Checking Meta Muse Glimmer 1.5 at the pinned revision");
    if (manifest_load_for(
            &remote, &manifest, MUSE_REPOSITORY, MUSE_REVISION,
            MUSE_MODEL, error, error_size))
        goto done;
    weights = manifest_get(&manifest, MUSE_GGUF);
    vision = manifest_get(&manifest, MUSE_MMPROJ);
    if (!weights || !weights->sha256 ||
        !vision || !vision->sha256 ||
        weights->size != MUSE_GGUF_BYTES ||
        vision->size != MUSE_MMPROJ_BYTES ||
        strcmp(weights->sha256, MUSE_GGUF_SHA256) ||
        strcmp(vision->sha256, MUSE_MMPROJ_SHA256)) {
        snprintf(
            error, error_size,
            "pinned Muse source metadata changed");
        goto done;
    }
    if (work->make_weights) {
        phase(
            "weights_q4_k",
            "Streaming Muse Glimmer 1.5 Q4_K weights");
        if (atomic_muse_weights(
                MUSE_GGUF, MUSE_GGUF_BYTES, work->weights,
                &source, 0, error, error_size))
            goto done;
    }
    if (work->make_vision) {
        phase(
            "vision",
            "Streaming Muse Glimmer 1.5 image projector");
        if (atomic_muse_weights(
                MUSE_MMPROJ, MUSE_MMPROJ_BYTES, work->vision,
                &source, 1, error, error_size))
            goto done;
    }
    if (work->make_vocabulary) {
        phase(
            "vocabulary",
            "Streaming Muse Glimmer 1.5 tokenizer and detokenizer");
        if (atomic_muse_vocabulary(
                MUSE_GGUF, MUSE_GGUF_BYTES,
                work->vocabulary, work->controls, work->tokenizer,
                &source, error, error_size))
            goto done;
    }
    if (cancelled ||
        write_muse_manifest(work, error, error_size))
        goto done;
    phase(
        "finish",
        "Installed muse-glimmer-1.5-30b text, image, and video assets");
    result = 0;
done:
    if (cancelled && !error[0])
        snprintf(
            error, error_size, "installation cancelled");
    curl_easy_cleanup(remote.curl);
    manifest_free(&manifest);
    return result;
}

static void converter_progress(void *opaque, const char *tensor, size_t done, size_t total) {
    char label[512];
    (void)opaque;
    snprintf(label, sizeof label, "tensor %zu/%zu %s", done, total, tensor);
    progress(label, done, total);
}

static int atomic_conversion(int (*convert)(const char *, const char *, const Qwen35Source *,
                                              int, Qwen35Progress, void *, char *, size_t),
                             const char *input, const char *destination, const Qwen35Source *source,
                             int vision, char *error, size_t error_size) {
    char parent[MAX_PATH], temporary[MAX_PATH];
    if (parent_directory(destination, parent, sizeof parent) ||
        make_directory(parent, 0755) ||
        snprintf(temporary, sizeof temporary, "%s.tmp", destination) >= (int)sizeof temporary) return -1;
    unlink(temporary);
    if (convert(input, temporary, source, vision, converter_progress, NULL, error, error_size)) {
        unlink(temporary);
        return -1;
    }
    if (!qwen_asset_valid(temporary, 0)) {
        unlink(temporary);
        return snprintf(error, error_size, "invalid converted AOT output"), -1;
    }
    if (cancelled || chmod(temporary, 0644)) {
        snprintf(error, error_size, "%s", cancelled ? "installation cancelled" : "cannot set output permissions");
        unlink(temporary);
        return -1;
    }
    if (rename(temporary, destination)) {
        snprintf(error, error_size, "cannot finish %s", destination);
        unlink(temporary);
        return -1;
    }
    return 0;
}

static int qwen35_direct_q4(const char *input, const char *output,
                            const Qwen35Source *source, int vision,
                            Qwen35Progress progress, void *progress_context,
                            char *error, size_t error_size) {
    if (vision) return snprintf(
        error, error_size, "direct Q4_K_M conversion is text-only"), -1;
    return qwen35_convert_q4_k_m(
        input, output, source, progress, progress_context, error, error_size);
}

static int atomic_granite_conversion(const char *input, const char *destination,
                                     const Qwen35Source *source,
                                     int quantize, char *error, size_t error_size) {
    char parent[MAX_PATH], temporary[MAX_PATH];
    if (parent_directory(destination, parent, sizeof parent) || make_directory(parent, 0755) ||
        snprintf(temporary, sizeof temporary, "%s.tmp", destination) >= (int)sizeof temporary)
        return -1;
    unlink(temporary);
    int failed = quantize
        ? granite42_convert_q4_k_m(
            input, temporary, source, converter_progress, NULL, error, error_size)
        : granite42_convert(
            input, temporary, source, converter_progress, NULL, error, error_size);
    if (failed) {
        unlink(temporary);
        return -1;
    }
    if (!qwen_asset_valid(temporary, 0)) {
        unlink(temporary);
        return snprintf(error, error_size, "invalid converted Granite AOT output"), -1;
    }
    if (cancelled || chmod(temporary, 0644)) {
        snprintf(error, error_size, "%s", cancelled ?
                 "installation cancelled" : "cannot set output permissions");
        unlink(temporary);
        return -1;
    }
    if (rename(temporary, destination)) {
        unlink(temporary);
        return snprintf(error, error_size, "cannot finish %s", destination), -1;
    }
    return 0;
}

static int atomic_muse_weights(
    const char *input, uint64_t input_size, const char *destination,
    const Qwen35Source *source, int vision,
    char *error, size_t error_size) {
    char parent[MAX_PATH], temporary[MAX_PATH];
    if (parent_directory(destination, parent, sizeof parent) ||
        make_directory(parent, 0755) ||
        snprintf(
            temporary, sizeof temporary,
            "%s.tmp", destination) >= (int)sizeof temporary)
        return -1;
    unlink(temporary);
    int failed = vision
        ? muse_convert_vision(
            input, input_size, temporary, source, 1,
            converter_progress, NULL, error, error_size)
        : muse_convert_text(
            input, input_size, temporary, source, 1,
            converter_progress, NULL, error, error_size);
    if (failed) {
        unlink(temporary);
        return -1;
    }
    if (!qwen_asset_valid(temporary, 0)) {
        unlink(temporary);
        return snprintf(
            error, error_size,
            "invalid converted Muse AOT output"), -1;
    }
    if (cancelled || chmod(temporary, 0644) ||
        rename(temporary, destination)) {
        unlink(temporary);
        return snprintf(
            error, error_size, "%s",
            cancelled
                ? "installation cancelled"
                : "cannot publish converted Muse AOT"), -1;
    }
    return 0;
}

static int atomic_muse_vocabulary(
    const char *input, uint64_t input_size,
    const char *vocabulary, const char *controls, const char *tokenizer,
    const Qwen35Source *source, char *error, size_t error_size) {
    char vocabulary_parent[MAX_PATH], controls_parent[MAX_PATH];
    char tokenizer_parent[MAX_PATH];
    char vocabulary_tmp[MAX_PATH], controls_tmp[MAX_PATH], tokenizer_tmp[MAX_PATH];
    if (parent_directory(
            vocabulary, vocabulary_parent,
            sizeof vocabulary_parent) ||
        parent_directory(
            controls, controls_parent,
            sizeof controls_parent) ||
        parent_directory(
            tokenizer, tokenizer_parent,
            sizeof tokenizer_parent) ||
        make_directory(vocabulary_parent, 0755) ||
        make_directory(controls_parent, 0755) ||
        make_directory(tokenizer_parent, 0755) ||
        snprintf(
            vocabulary_tmp, sizeof vocabulary_tmp,
            "%s.tmp", vocabulary) >= (int)sizeof vocabulary_tmp ||
        snprintf(
            controls_tmp, sizeof controls_tmp,
            "%s.tmp", controls) >= (int)sizeof controls_tmp ||
        snprintf(
            tokenizer_tmp, sizeof tokenizer_tmp,
            "%s.tmp", tokenizer) >= (int)sizeof tokenizer_tmp)
        return -1;
    unlink(vocabulary_tmp);
    unlink(controls_tmp);
    unlink(tokenizer_tmp);
    if (muse_convert_vocabulary(
            input, input_size, vocabulary_tmp, controls_tmp, tokenizer_tmp,
            source, 1, error, error_size)) {
        unlink(vocabulary_tmp);
        unlink(controls_tmp);
        unlink(tokenizer_tmp);
        return -1;
    }
    if (!qwen_asset_valid(vocabulary_tmp, 1) ||
        !regular_file(controls_tmp) ||
        !regular_file(tokenizer_tmp)) {
        unlink(vocabulary_tmp);
        unlink(controls_tmp);
        unlink(tokenizer_tmp);
        return snprintf(
            error, error_size,
            "invalid converted Muse vocabulary output"), -1;
    }
    if (cancelled || chmod(vocabulary_tmp, 0644) ||
        chmod(controls_tmp, 0644) ||
        chmod(tokenizer_tmp, 0644) ||
        rename(vocabulary_tmp, vocabulary)) {
        unlink(vocabulary_tmp);
        unlink(controls_tmp);
        unlink(tokenizer_tmp);
        return snprintf(
            error, error_size, "%s",
            cancelled
                ? "installation cancelled"
                : "cannot publish Muse vocabulary"), -1;
    }
    if (cancelled || rename(controls_tmp, controls)) {
        unlink(controls_tmp);
        unlink(tokenizer_tmp);
        return snprintf(
            error, error_size,
            "cannot publish Muse controls"), -1;
    }
    if (cancelled || rename(tokenizer_tmp, tokenizer)) {
        unlink(tokenizer_tmp);
        return snprintf(
            error, error_size,
            "cannot publish Muse tokenizer"), -1;
    }
    return 0;
}

static int atomic_vocabulary(const char *input, const char *destination,
                             char *error, size_t error_size) {
    char parent[MAX_PATH], temporary[MAX_PATH];
    if (parent_directory(destination, parent, sizeof parent) || make_directory(parent, 0755) ||
        snprintf(temporary, sizeof temporary, "%s.tmp", destination) >= (int)sizeof temporary) return -1;
    unlink(temporary);
    if (qwen35_convert_vocabulary(input, temporary, error, error_size)) {
        unlink(temporary);
        return -1;
    }
    if (!qwen_asset_valid(temporary, 1)) {
        unlink(temporary);
        return snprintf(error, error_size, "invalid converted vocabulary"), -1;
    }
    if (cancelled || chmod(temporary, 0644)) {
        snprintf(error, error_size, "%s", cancelled ? "installation cancelled" : "cannot set output permissions");
        unlink(temporary);
        return -1;
    }
    if (rename(temporary, destination)) {
        unlink(temporary);
        return snprintf(error, error_size, "cannot finish %s", destination), -1;
    }
    return 0;
}

static int download_metadata(Manifest *manifest, Remote *remote, const Work *work,
                             char *error, size_t error_size) {
    const char *index = "model.safetensors.index.json";
    if (make_directory(work->source, 0700)) return snprintf(error, error_size, "cannot create %s", work->source), -1;
    RemoteFile *required = manifest_get(manifest, index);
    char destination[MAX_PATH];
    if (!required) return snprintf(error, error_size, "model does not publish %s", index), -1;
    if (path_join(destination, sizeof destination, work->source, index) ||
        download_file(remote, index, required->size, required->sha256, destination, error, error_size)) return -1;
    for (size_t i = 0; i < sizeof(RUNTIME_FILES) / sizeof(RUNTIME_FILES[0]); i++) {
        char parent[MAX_PATH];
        required = manifest_get(manifest, RUNTIME_FILES[i]);
        if (!required) {
            if (!strcmp(RUNTIME_FILES[i], "config.json") || !strcmp(RUNTIME_FILES[i], "tokenizer.json"))
                return snprintf(error, error_size, "model does not publish %s", RUNTIME_FILES[i]), -1;
            continue;
        }
        if (path_join(destination, sizeof destination, work->source, RUNTIME_FILES[i]) ||
            parent_directory(destination, parent, sizeof parent) || make_directory(parent, 0700))
            return snprintf(error, error_size, "cannot prepare metadata download"), -1;
        if (download_file(remote, RUNTIME_FILES[i], required->size, required->sha256,
                          destination, error, error_size)) return -1;
    }
    return 0;
}

static int download_granite_metadata(Manifest *manifest, Remote *remote,
                                     const GraniteWork *work,
                                     char *error, size_t error_size) {
    const char *index = "model.safetensors.index.json";
    if (make_directory(work->source, 0700))
        return snprintf(error, error_size, "cannot create %s", work->source), -1;
    RemoteFile *required = manifest_get(manifest, index);
    char destination[MAX_PATH];
    if (!required) return snprintf(error, error_size, "model does not publish %s", index), -1;
    if (path_join(destination, sizeof destination, work->source, index) ||
        download_file(remote, index, required->size, required->sha256,
                      destination, error, error_size)) return -1;
    for (size_t i = 0; i < sizeof(GRANITE_RUNTIME_FILES) /
                            sizeof(GRANITE_RUNTIME_FILES[0]); i++) {
        char parent[MAX_PATH];
        required = manifest_get(manifest, GRANITE_RUNTIME_FILES[i]);
        if (!required) {
            if (!strcmp(GRANITE_RUNTIME_FILES[i], "config.json") ||
                !strcmp(GRANITE_RUNTIME_FILES[i], "tokenizer.json"))
                return snprintf(error, error_size, "model does not publish %s",
                                GRANITE_RUNTIME_FILES[i]), -1;
            continue;
        }
        if (path_join(destination, sizeof destination, work->source,
                      GRANITE_RUNTIME_FILES[i]) ||
            parent_directory(destination, parent, sizeof parent) ||
            make_directory(parent, 0700))
            return snprintf(error, error_size, "cannot prepare metadata download"), -1;
        if (download_file(remote, GRANITE_RUNTIME_FILES[i], required->size,
                          required->sha256, destination, error, error_size)) return -1;
    }
    return 0;
}

static int validate_shards(Manifest *manifest, const char *index_path, char *error, size_t error_size) {
    char *text = NULL;
    long file_size;
    size_t size;
    FILE *file = fopen(index_path, "rb");
    JVal *root = NULL;
    const JVal *map;
    if (!file) return snprintf(error, error_size, "cannot open %s", index_path), -1;
    if (fseek(file, 0, SEEK_END) || (file_size = ftell(file)) < 0 ||
        fseek(file, 0, SEEK_SET)) { fclose(file); return -1; }
    size = (size_t)file_size;
    text = malloc(size + 1);
    if (!text || fread(text, 1, size, file) != size) { fclose(file); free(text); return -1; }
    fclose(file);
    text[size] = '\0';
    root = json_parse(text, size);
    map = root ? json_get(root, "weight_map") : NULL;
    if (!map || map->type != J_OBJ || !map->count) {
        snprintf(error, error_size, "model.safetensors.index.json has no weight_map");
        goto fail;
    }
    for (size_t i = 0; i < map->count; i++) {
        RemoteFile *shard;
        if (map->items[i]->type != J_STR) goto fail;
        shard = manifest_get(manifest, map->items[i]->str);
        if (!shard || !shard->sha256 || !shard->size) {
            snprintf(error, error_size, "missing verified LFS metadata for %s", map->items[i]->str);
            goto fail;
        }
    }
    free(text);
    json_free(root);
    return 0;
fail:
    free(text);
    json_free(root);
    return -1;
}

static const char *default_prefix(void) {
    const char *prefix = getenv("MOIRAE_PATH");
    const char *home;
    static char path[MAX_PATH];
    if (prefix && prefix[0]) return prefix;
    home = getenv("MYTH_OF_ER_HOME");
    if (!home || !home[0]) home = getenv("HOME");
    if (!home || snprintf(path, sizeof path, "%s/.moirae", home) >= (int)sizeof path) return NULL;
    return path;
}

static int disk_preflight(const Work *work, char *error, size_t error_size) {
    uint64_t needed = DISK_MARGIN, available = free_bytes(work->prefix);
    if (work->make_fp16) needed += UINT64_C(53801746432);
    if (work->make_q4) needed += UINT64_C(16250716160);
    if (work->make_vision) needed += UINT64_C(925433856);
    if (needed > available) {
        snprintf(error, error_size,
                 "this install needs about %.1f GiB of free disk under %s and %.1f GiB is available",
                 (double)needed / (1024.0 * 1024.0 * 1024.0), work->prefix,
                 (double)available / (1024.0 * 1024.0 * 1024.0));
        return -1;
    }
    return 0;
}

static void emit_plan(const Work *work) {
    Buf out = {0};
    const char *names[] = {
        "metadata", "vocabulary", "weights", "weights_q4_k_m", "vision"};
    int wanted[] = {
        1, work->make_vocabulary, work->make_fp16, work->make_q4, work->make_vision};
    int any = 0;
    buf_printf(&out, "{\"event\":\"plan\",\"model\":\"%s\",\"revision\":\"%s\",\"precisions\":[", MODEL, REVISION);
    if (work->want_fp16) buf_puts(&out, "\"fp16\"");
    if (work->want_q4) {
        if (work->want_fp16) buf_putc(&out, ',');
        buf_puts(&out, "\"q4_k_m\"");
    }
    buf_puts(&out, "],\"phases\":[");
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++) {
        if (!wanted[i]) continue;
        if (any) buf_putc(&out, ',');
        json_put_str(&out, names[i]);
        any = 1;
    }
    buf_puts(&out, "]}");
    if (progress_json) printf("%s\n", out.p), fflush(stdout);
    buf_free(&out);
}

static void cleanup_source(const Work *work) {
    char path[MAX_PATH], part[MAX_PATH];
    for (size_t i = 0; i < sizeof(RUNTIME_FILES) / sizeof(RUNTIME_FILES[0]); i++) {
        if (!path_join(path, sizeof path, work->source, RUNTIME_FILES[i])) {
            unlink(path);
            snprintf(part, sizeof part, "%s.part", path);
            unlink(part);
        }
    }
    if (!path_join(path, sizeof path, work->source, "model.safetensors.index.json")) {
        unlink(path);
        snprintf(part, sizeof part, "%s.part", path);
        unlink(part);
    }
    rmdir(work->source);
    if (snprintf(path, sizeof path, "%s/.aot-downloads", work->prefix) < (int)sizeof path) rmdir(path);
}

static int copy_runtime(const Work *work, char *error, size_t error_size) {
    char model_dir[MAX_PATH], source[MAX_PATH], destination[MAX_PATH], parent[MAX_PATH];
    if (snprintf(model_dir, sizeof model_dir, "%s/models/%s", work->prefix, MODEL) >= (int)sizeof model_dir ||
        make_directory(model_dir, 0755)) return snprintf(error, error_size, "cannot create model metadata directory"), -1;
    for (size_t i = 0; i < sizeof(RUNTIME_FILES) / sizeof(RUNTIME_FILES[0]); i++) {
        if (path_join(source, sizeof source, work->source, RUNTIME_FILES[i]) ||
            path_join(destination, sizeof destination, model_dir, RUNTIME_FILES[i])) return -1;
        if (!regular_file(source)) continue;
        if (parent_directory(destination, parent, sizeof parent) || make_directory(parent, 0755) ||
            copy_file(source, destination))
            return snprintf(error, error_size, "cannot install %s", RUNTIME_FILES[i]), -1;
    }
    return 0;
}

static int copy_granite_runtime(const GraniteWork *work, char *error, size_t error_size) {
    char model_dir[MAX_PATH], source[MAX_PATH], destination[MAX_PATH], parent[MAX_PATH];
    if (snprintf(model_dir, sizeof model_dir, "%s/models/%s",
                 work->prefix, GRANITE_ASSET_MODEL) >= (int)sizeof model_dir ||
        make_directory(model_dir, 0755))
        return snprintf(error, error_size,
                        "cannot create Granite model metadata directory"), -1;
    for (size_t i = 0; i < sizeof(GRANITE_RUNTIME_FILES) /
                            sizeof(GRANITE_RUNTIME_FILES[0]); i++) {
        if (path_join(source, sizeof source, work->source,
                      GRANITE_RUNTIME_FILES[i]) ||
            path_join(destination, sizeof destination, model_dir,
                      GRANITE_RUNTIME_FILES[i]))
            return -1;
        if (!regular_file(source)) continue;
        if (parent_directory(destination, parent, sizeof parent) ||
            make_directory(parent, 0755) ||
            copy_file(source, destination))
            return snprintf(error, error_size, "cannot install %s",
                            GRANITE_RUNTIME_FILES[i]), -1;
    }
    return 0;
}

static void json_string_pair(Buf *out, const char *key, const char *value) {
    json_put_str(out, key);
    buf_putc(out, ':');
    json_put_str(out, value);
}

static int write_manifest(const Work *work, Manifest *manifest, char *error, size_t error_size) {
    Buf out = {0};
    char directory[MAX_PATH], destination[MAX_PATH], temporary[MAX_PATH];
    FILE *file = NULL;
    int result = -1, first = 1;
    const char *installed[][2] = {
        {"fp16", work->fp16}, {"q4_k_m", work->q4}, {"vision", work->vision}, {"vocabulary", work->vocabulary}
    };
    if (snprintf(directory, sizeof directory, "%s/models/%s", work->prefix, MODEL) >= (int)sizeof directory ||
        make_directory(directory, 0755) ||
        snprintf(destination, sizeof destination, "%s/aot-manifest.json", directory) >= (int)sizeof destination ||
        snprintf(temporary, sizeof temporary, "%s.tmp", destination) >= (int)sizeof temporary)
        return snprintf(error, error_size, "cannot prepare installation manifest"), -1;
    buf_puts(&out, "{\n  ");
    json_string_pair(&out, "repo_id", REPOSITORY); buf_puts(&out, ",\n  ");
    json_string_pair(&out, "revision", REVISION); buf_puts(&out, ",\n  ");
    json_string_pair(&out, "license", LICENSE_ID); buf_puts(&out, ",\n  \"license_accepted\": true,\n  ");
    json_string_pair(&out, "installer", "ananke-aot-install"); buf_puts(&out, ",\n  \"streamed_weights\": true,\n  \"source_sha256\": {");
    for (size_t i = 0; i < manifest->count; i++) {
        RemoteFile *item = &manifest->items[i];
        char source_path[MAX_PATH], digest[65];
        const char *recorded = item->sha256;
        int wanted = !strcmp(item->name, "model.safetensors.index.json");
        for (size_t k = 0; !wanted && k < sizeof(RUNTIME_FILES) / sizeof(RUNTIME_FILES[0]); k++)
            wanted = !strcmp(item->name, RUNTIME_FILES[k]);
        if (!wanted) continue;
        if (!first) buf_puts(&out, ", ");
        json_put_str(&out, item->name);
        buf_puts(&out, ": ");
        if (!recorded && !path_join(source_path, sizeof source_path, work->source, item->name) &&
            !sha_file(source_path, digest)) recorded = digest;
        if (recorded) json_put_str(&out, recorded);
        else {
            snprintf(error, error_size, "cannot checksum %s for installation manifest", item->name);
            goto done;
        }
        first = 0;
    }
    first = 1;
    buf_puts(&out, "},\n  \"reported_streamed_sha256\": {");
    first = 1;
    for (size_t i = 0; i < manifest->count; i++) {
        RemoteFile *item = &manifest->items[i];
        if (strlen(item->name) < 12 ||
            strcmp(item->name + strlen(item->name) - 12, ".safetensors") || !item->sha256)
            continue;
        if (!first) buf_puts(&out, ", ");
        json_put_str(&out, item->name);
        buf_puts(&out, ": ");
        json_put_str(&out, item->sha256);
        first = 0;
    }
    buf_puts(&out, "},\n  \"installed\": {");
    first = 1;
    for (size_t i = 0; i < sizeof(installed) / sizeof(installed[0]); i++) {
        struct stat st;
        char digest[65];
        const char *label = installed[i][0], *path = installed[i][1];
        if (stat(path, &st)) continue;
        if (!qwen_asset_valid(path, !strcmp(label, "vocabulary"))) continue;
        if (sha_file(path, digest)) {
            snprintf(error, error_size, "cannot checksum installed %s", label);
            goto done;
        }
        if (!first) buf_puts(&out, ", ");
        json_put_str(&out, label);
        buf_printf(&out, ":{\"path\":");
        json_put_string(&out, path + strlen(work->prefix) + 1, strlen(path) - strlen(work->prefix) - 1);
        buf_printf(&out, ",\"bytes\":%" PRIu64 ",\"sha256\":", (uint64_t)st.st_size);
        json_put_str(&out, digest);
        buf_putc(&out, '}');
        first = 0;
    }
    buf_puts(&out, "}\n}\n");
    JVal *valid = json_parse(out.p, out.n);
    if (!valid) {
        snprintf(error, error_size, "generated installation manifest is invalid");
        goto done;
    }
    json_free(valid);
    file = fopen(temporary, "wb");
    if (!file || fwrite(out.p, 1, out.n, file) != out.n || fflush(file) || fsync(fileno(file))) goto done;
    if (fclose(file)) { file = NULL; goto done; }
    file = NULL;
    if (cancelled || chmod(temporary, 0644)) goto done;
    if (rename(temporary, destination)) goto done;
    result = 0;
done:
    if (file) fclose(file);
    if (result) {
        unlink(temporary);
        if (!error[0]) snprintf(error, error_size, "%s", cancelled ?
                                "installation cancelled" : "cannot write installation manifest");
    }
    buf_free(&out);
    return result;
}

static int write_granite_manifest(const GraniteWork *work, Manifest *manifest,
                                 char *error, size_t error_size) {
    Buf out = {0};
    char directory[MAX_PATH], destination[MAX_PATH], temporary[MAX_PATH];
    char aot_hash[65], vocab_hash[65];
    FILE *file = NULL;
    struct stat q4_stat, vocab_stat;
    int result = -1, first = 1;
    if (snprintf(directory, sizeof directory, "%s/models/%s",
                 work->prefix, GRANITE_ASSET_MODEL) >= (int)sizeof directory ||
        make_directory(directory, 0755) ||
        snprintf(destination, sizeof destination, "%s/aot-manifest.json",
                 directory) >= (int)sizeof destination ||
        snprintf(temporary, sizeof temporary, "%s.tmp",
                 destination) >= (int)sizeof temporary ||
        stat(work->q4, &q4_stat) || stat(work->vocabulary, &vocab_stat) ||
        sha_file(work->q4, aot_hash) || sha_file(work->vocabulary, vocab_hash))
        return snprintf(error, error_size, "cannot prepare Granite manifest"), -1;
    buf_puts(&out, "{\n  ");
    json_string_pair(&out, "repo_id", GRANITE_REPOSITORY); buf_puts(&out, ",\n  ");
    json_string_pair(&out, "revision", GRANITE_REVISION); buf_puts(&out, ",\n  ");
    json_string_pair(&out, "license", LICENSE_ID);
    buf_puts(&out, ",\n  \"license_accepted\": true,\n  ");
    json_string_pair(&out, "installer", "ananke-aot-install");
    buf_puts(&out, ",\n  ");
    json_string_pair(&out, "precision", "q4_k_m");
    buf_puts(&out, ",\n  ");
    json_string_pair(&out, "aot_sha256", aot_hash);
    buf_puts(&out, ",\n  ");
    json_string_pair(&out, "vocabulary_sha256", vocab_hash);
    buf_puts(&out, ",\n  \"streamed_weights\": true,\n  \"source_sha256\": {");
    for (size_t i = 0; i < manifest->count; i++) {
        RemoteFile *item = &manifest->items[i];
        char source_path[MAX_PATH], digest[65];
        const char *recorded = item->sha256;
        int wanted = !strcmp(item->name, "model.safetensors.index.json");
        for (size_t k = 0; !wanted && k < sizeof(GRANITE_RUNTIME_FILES) /
                                           sizeof(GRANITE_RUNTIME_FILES[0]); k++)
            wanted = !strcmp(item->name, GRANITE_RUNTIME_FILES[k]);
        if (!wanted) continue;
        if (!first) buf_puts(&out, ", ");
        json_put_str(&out, item->name);
        buf_puts(&out, ": ");
        if (!recorded &&
            !path_join(source_path, sizeof source_path, work->source, item->name) &&
            !sha_file(source_path, digest)) recorded = digest;
        if (!recorded) {
            snprintf(error, error_size, "cannot checksum %s for Granite manifest",
                     item->name);
            goto done;
        }
        json_put_str(&out, recorded);
        first = 0;
    }
    buf_puts(&out, "},\n  \"reported_streamed_sha256\": {");
    first = 1;
    for (size_t i = 0; i < manifest->count; i++) {
        RemoteFile *item = &manifest->items[i];
        size_t length = strlen(item->name);
        if (length < 12 ||
            strcmp(item->name + length - 12, ".safetensors") ||
            !item->sha256) continue;
        if (!first) buf_puts(&out, ", ");
        json_put_str(&out, item->name);
        buf_puts(&out, ": ");
        json_put_str(&out, item->sha256);
        first = 0;
    }
    buf_puts(&out, "},\n  \"installed\":{\"q4_k_m\":{\"path\":");
    char relative_q4[MAX_PATH], relative_vocab[MAX_PATH];
    size_t prefix_length = strlen(work->prefix);
    if (strncmp(work->q4, work->prefix, prefix_length) ||
        work->q4[prefix_length] != '/' ||
        snprintf(relative_q4, sizeof relative_q4, "%s",
                 work->q4 + prefix_length + 1) >= (int)sizeof relative_q4 ||
        strncmp(work->vocabulary, work->prefix, prefix_length) ||
        work->vocabulary[prefix_length] != '/' ||
        snprintf(relative_vocab, sizeof relative_vocab, "%s",
                 work->vocabulary + prefix_length + 1) >= (int)sizeof relative_vocab) {
        snprintf(error, error_size, "Granite output paths are outside the install prefix");
        goto done;
    }
    json_put_str(&out, relative_q4);
    buf_printf(&out, ",\"bytes\":%" PRIu64 ",\"sha256\":",
               (uint64_t)q4_stat.st_size);
    json_put_str(&out, aot_hash);
    buf_puts(&out, "},\"vocabulary\":{\"path\":");
    json_put_str(&out, relative_vocab);
    buf_printf(&out, ",\"bytes\":%" PRIu64 ",\"sha256\":",
               (uint64_t)vocab_stat.st_size);
    json_put_str(&out, vocab_hash);
    buf_puts(&out, "}}\n}\n");
    JVal *valid = json_parse(out.p, out.n);
    if (!valid) {
        snprintf(error, error_size, "generated Granite manifest is invalid");
        goto done;
    }
    json_free(valid);
    file = fopen(temporary, "wb");
    if (!file || fwrite(out.p, 1, out.n, file) != out.n ||
        fflush(file) || fsync(fileno(file))) goto done;
    if (fclose(file)) { file = NULL; goto done; }
    file = NULL;
    if (cancelled || chmod(temporary, 0644) || rename(temporary, destination))
        goto done;
    result = 0;
done:
    if (file) fclose(file);
    if (result) {
        unlink(temporary);
        if (!error[0]) snprintf(error, error_size, "%s",
                                cancelled ? "installation cancelled" :
                                            "cannot write Granite manifest");
    }
    buf_free(&out);
    return result;
}

static void terminated(int signal_number) {
    (void)signal_number;
    cancelled = 1;
}

typedef struct {
    const char *name;
    const char *sha256;
} MiniLMFile;

static const char *MINILM_REPOSITORY = "sentence-transformers/all-MiniLM-L6-v2";
static const char *MINILM_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41";
static const MiniLMFile MINILM_FILES[] = {
    {"config.json","953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41"},
    {"config_sentence_transformers.json","061ca9d39661d6c6d6de5ba27f79a1cd5770ea247f8d46412a68a498dc5ac9f3"},
    {"sentence_bert_config.json","fc1993fde0a95c24ec6c022539d41cf6e2f7c9721e5415d6fb6897472a9cd4b7"},
    {"modules.json","84e40c8e006c9b1d6c122e02cba9b02458120b5fb0c87b746c41e0207cf642cf"},
    {"1_Pooling/config.json","4be450dde3b0273bb9787637cfbd28fe04a7ba6ab9d36ac48e92b11e350ffc23"},
    {"model.safetensors","53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db"},
    {"tokenizer.json","be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"},
    {"tokenizer_config.json","acb92769e8195aabd29b7b2137a9e6d6e25c476a4f15aa4355c233426c61576b"},
    {"special_tokens_map.json","303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3"},
    {"vocab.txt","07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3"},
    {"README.md","dcd602d2fd35c203a247304a06fec6654a12f7941b739f9221a064fe8dc3b7f0"}
};

static int minilm_complete(const char *prefix, const char *output) {
    char path[MAX_PATH], digest[65];
    if (!regular_file(output) ||
        snprintf(path, sizeof path, "%s/models/all-MiniLM-L6-v2/aot-manifest.json", prefix) >= (int)sizeof path)
        return 0;
    JVal *root = read_manifest(path);
    const JVal *aot = root ? json_get(root, "aot_sha256") : NULL;
    int complete = root && manifest_matches(root, MINILM_REPOSITORY, MINILM_REVISION) &&
                   aot && aot->type == J_STR && !sha_file(output, digest) && !strcmp(aot->str, digest);
    json_free(root);
    for (size_t i = 0; complete && i < sizeof(MINILM_FILES) / sizeof(MINILM_FILES[0]); i++) {
        if (!strcmp(MINILM_FILES[i].name, "model.safetensors")) continue;
        if (snprintf(path, sizeof path, "%s/models/all-MiniLM-L6-v2/%s",
                     prefix, MINILM_FILES[i].name) >= (int)sizeof path ||
            sha_file(path, digest) || strcmp(digest, MINILM_FILES[i].sha256)) complete = 0;
    }
    return complete;
}

static int invalidate_manifest(const char *prefix, const char *model, char *error, size_t error_size) {
    char path[MAX_PATH];
    if (snprintf(path, sizeof path, "%s/models/%s/aot-manifest.json", prefix, model) >= (int)sizeof path)
        return snprintf(error, error_size, "manifest path is too long"), -1;
    if (unlink(path) && errno != ENOENT)
        return snprintf(error, error_size, "cannot invalidate installation manifest: %s", strerror(errno)), -1;
    return 0;
}

static int lock_install(const char *prefix, const char *model, char *error, size_t error_size) {
    char directory[MAX_PATH], path[MAX_PATH];
    if (snprintf(directory, sizeof directory, "%s/models/%s", prefix, model) >= (int)sizeof directory ||
        make_directory(directory, 0755) ||
        snprintf(path, sizeof path, "%s/.install.lock", directory) >= (int)sizeof path)
        return snprintf(error, error_size, "cannot prepare installation lock"), -1;
    int fd = open(path, O_CREAT | O_RDWR | O_CLOEXEC, 0600);
    if (fd < 0) return snprintf(error, error_size, "cannot open installation lock: %s", strerror(errno)), -1;
    if (flock(fd, LOCK_EX | LOCK_NB)) {
        int saved = errno;
        close(fd);
        return snprintf(error, error_size, "cannot lock installation: %s", strerror(saved)), -1;
    }
    return fd;
}

static int install_minilm(const char *prefix, int force, char *error, size_t error_size) {
    Remote remote = {0};
    char source_dir[MAX_PATH], output[MAX_PATH], model_dir[MAX_PATH], temporary[MAX_PATH];
    char weight_dir[MAX_PATH], manifest_path[MAX_PATH], manifest_temp[MAX_PATH], digest[65];
    int result = -1;
    FILE *manifest = NULL;
    if (snprintf(output, sizeof output, "%s/weights/all-MiniLM-L6-v2.aot", prefix) >= (int)sizeof output)
        return snprintf(error, error_size, "MiniLM output path is too long"), -1;
    if (!force && minilm_complete(prefix, output)) {
        phase("finish", "all-MiniLM-L6-v2 is already installed");
        return 0;
    }
    if (cancelled) return snprintf(error, error_size, "installation cancelled"), -1;
    if (invalidate_manifest(prefix, "all-MiniLM-L6-v2", error, error_size)) return -1;
    if (snprintf(source_dir, sizeof source_dir, "%s/.aot-downloads/all-MiniLM-L6-v2", prefix) >= (int)sizeof source_dir ||
        make_directory(source_dir, 0700)) return snprintf(error, error_size, "cannot create MiniLM download directory"), -1;
    if (snprintf(weight_dir, sizeof weight_dir, "%s/weights", prefix) >= (int)sizeof weight_dir ||
        make_directory(weight_dir, 0755)) return snprintf(error, error_size, "cannot prepare MiniLM output"), -1;
    if (progress_json) {
        printf("{\"event\":\"plan\",\"model\":\"all-MiniLM-L6-v2\","
               "\"revision\":\"%s\",\"precisions\":[\"fp32\"],\"phases\":[\"metadata\",\"weights\"]}\n",
               MINILM_REVISION);
        fflush(stdout);
    }
    snprintf(remote.base, sizeof remote.base, "https://huggingface.co/%s/resolve/%s",
             MINILM_REPOSITORY, MINILM_REVISION);
    if (getenv("HF_TOKEN")) snprintf(remote.token, sizeof remote.token, "%s", getenv("HF_TOKEN"));
    remote.curl = curl_easy_init();
    if (!remote.curl) return snprintf(error, error_size, "cannot initialize MiniLM HTTPS"), -1;
    phase("metadata", "Downloading all-MiniLM-L6-v2 metadata");
    for (size_t i = 0; i < sizeof(MINILM_FILES) / sizeof(MINILM_FILES[0]); i++) {
        char destination[MAX_PATH], parent[MAX_PATH];
        if (snprintf(destination, sizeof destination, "%s/%s", source_dir, MINILM_FILES[i].name) >= (int)sizeof destination ||
            parent_directory(destination, parent, sizeof parent) || make_directory(parent, 0700)) {
            snprintf(error, error_size, "cannot prepare MiniLM download path");
            goto done;
        }
        if (download_file(&remote, MINILM_FILES[i].name, 0, MINILM_FILES[i].sha256,
                          destination, error, error_size)) goto done;
    }
    phase("weights", "Converting all-MiniLM-L6-v2 weights");
    if (snprintf(temporary, sizeof temporary, "%s.tmp", output) >= (int)sizeof temporary ||
        minilm_convert(source_dir, temporary, &cancelled, converter_progress, NULL, error, error_size)) {
        if (!error[0]) snprintf(error, error_size, "cannot convert MiniLM");
        goto done;
    }
    if (cancelled || chmod(temporary, 0644) || rename(temporary, output)) {
        unlink(temporary);
        snprintf(error, error_size, "%s", cancelled ? "installation cancelled" : "cannot finish MiniLM AOT output");
        goto done;
    }
    if (snprintf(model_dir, sizeof model_dir, "%s/models/all-MiniLM-L6-v2", prefix) >= (int)sizeof model_dir ||
        make_directory(model_dir, 0755)) {
        snprintf(error, error_size, "cannot create MiniLM metadata directory");
        goto done;
    }
    for (size_t i = 0; i < sizeof(MINILM_FILES) / sizeof(MINILM_FILES[0]); i++) {
        char source[MAX_PATH], destination[MAX_PATH], parent[MAX_PATH];
        if (!strcmp(MINILM_FILES[i].name, "model.safetensors")) continue;
        if (snprintf(source, sizeof source, "%s/%s", source_dir, MINILM_FILES[i].name) >= (int)sizeof source ||
            snprintf(destination, sizeof destination, "%s/%s", model_dir, MINILM_FILES[i].name) >= (int)sizeof destination ||
            parent_directory(destination, parent, sizeof parent) || make_directory(parent, 0755) ||
            copy_file(source, destination)) {
            snprintf(error, error_size, "%s", cancelled ? "installation cancelled" : "cannot install MiniLM runtime metadata");
            goto done;
        }
    }
    if (snprintf(manifest_path, sizeof manifest_path, "%s/aot-manifest.json", model_dir) >= (int)sizeof manifest_path ||
        snprintf(manifest_temp, sizeof manifest_temp, "%s.tmp", manifest_path) >= (int)sizeof manifest_temp ||
        sha_file(output, digest)) {
        snprintf(error, error_size, "%s", cancelled ? "installation cancelled" : "cannot prepare MiniLM manifest");
        goto done;
    }
    manifest = fopen(manifest_temp, "wb");
    if (!manifest || fprintf(manifest,
        "{\n  \"repo_id\":\"%s\",\n  \"revision\":\"%s\",\n"
        "  \"license\":\"apache-2.0\",\n  \"license_accepted\":true,\n"
        "  \"precision\":\"fp32\",\n  \"aot_sha256\":\"%s\",\n"
        "  \"streamed_weights\":false\n}\n", MINILM_REPOSITORY, MINILM_REVISION, digest) < 0 ||
        fflush(manifest) || fsync(fileno(manifest))) {
        snprintf(error, error_size, "cannot write MiniLM manifest");
        if (manifest) fclose(manifest);
        manifest = NULL;
        unlink(manifest_temp);
        goto done;
    }
    if (fclose(manifest)) {
        manifest = NULL;
        unlink(manifest_temp);
        snprintf(error, error_size, "cannot close MiniLM manifest");
        goto done;
    }
    manifest = NULL;
    if (cancelled || chmod(manifest_temp, 0644) || rename(manifest_temp, manifest_path)) {
        unlink(manifest_temp);
        snprintf(error, error_size, "%s", cancelled ? "installation cancelled" : "cannot publish MiniLM manifest");
        goto done;
    }
    result = 0;
    for (size_t i = 0; i < sizeof(MINILM_FILES) / sizeof(MINILM_FILES[0]); i++) {
        char path[MAX_PATH];
        if (snprintf(path, sizeof path, "%s/%s", source_dir, MINILM_FILES[i].name) < (int)sizeof path) unlink(path);
    }
    char pooling_dir[MAX_PATH];
    if (snprintf(pooling_dir, sizeof pooling_dir, "%s/1_Pooling", source_dir) < (int)sizeof pooling_dir)
        rmdir(pooling_dir);
    rmdir(source_dir);
    char downloads[MAX_PATH];
    if (snprintf(downloads, sizeof downloads, "%s/.aot-downloads", prefix) < (int)sizeof downloads) rmdir(downloads);
    phase("finish", "Installed all-MiniLM-L6-v2");
done:
    curl_easy_cleanup(remote.curl);
    return result;
}

static int granite_disk_preflight(const GraniteWork *work, char *error, size_t error_size) {
    uint64_t needed = 0, available = free_bytes(work->prefix);
    if (work->make_q4) {
        needed += UINT64_C(17717919744);
    }
    if (work->make_q4 || work->make_vocabulary) needed += DISK_MARGIN;
    if (needed > available) {
        return snprintf(error, error_size,
                        "this install needs about %.1f GiB of free disk under %s "
                        "and %.1f GiB is available",
                        (double)needed / (1024.0 * 1024.0 * 1024.0),
                        work->prefix,
                        (double)available / (1024.0 * 1024.0 * 1024.0)), -1;
    }
    return 0;
}

static void emit_granite_plan(const GraniteWork *work, const char *model) {
    Buf out = {0};
    const char *phases[3] = {"metadata", "vocabulary", "weights_q4_k_m"};
    int wanted[3] = {1, work->make_vocabulary, work->make_q4};
    int any = 0;
    buf_puts(&out, "{\"event\":\"plan\",\"model\":");
    json_put_str(&out, model);
    buf_printf(&out, ",\"revision\":\"%s\",\"precisions\":[\"q4_k_m\"],\"phases\":[",
               GRANITE_REVISION);
    for (size_t i = 0; i < sizeof(phases) / sizeof(phases[0]); i++) {
        if (!wanted[i]) continue;
        if (any) buf_putc(&out, ',');
        json_put_str(&out, phases[i]);
        any = 1;
    }
    buf_puts(&out, "]}");
    if (progress_json) printf("%s\n", out.p), fflush(stdout);
    buf_free(&out);
}

static void cleanup_granite_source(const GraniteWork *work) {
    char path[MAX_PATH], part[MAX_PATH];
    for (size_t i = 0; i < sizeof(GRANITE_RUNTIME_FILES) /
                            sizeof(GRANITE_RUNTIME_FILES[0]); i++) {
        if (!path_join(path, sizeof path, work->source, GRANITE_RUNTIME_FILES[i])) {
            unlink(path);
            snprintf(part, sizeof part, "%s.part", path);
            unlink(part);
        }
    }
    if (!path_join(path, sizeof path, work->source,
                   "model.safetensors.index.json")) {
        unlink(path);
        snprintf(part, sizeof part, "%s.part", path);
        unlink(part);
    }
    rmdir(work->source);
    if (snprintf(path, sizeof path, "%s/.aot-downloads", work->prefix) <
        (int)sizeof path) rmdir(path);
}

static int install_granite(GraniteWork *work, const char *model,
                           char *error, size_t error_size) {
    Manifest manifest = {0};
    Remote remote = {0};
    Qwen35Source source;
    char index_path[MAX_PATH], tokenizer_path[MAX_PATH];
    int result = -1;
    char message[128];
    if (!work->make_q4 && !work->make_vocabulary &&
        granite_manifest_complete(work)) {
        snprintf(message, sizeof message, "%s is already installed", model);
        phase("finish", message);
        return 0;
    }
    if (cancelled) return snprintf(error, error_size, "installation cancelled"), -1;
    if (granite_disk_preflight(work, error, error_size) ||
        invalidate_manifest(work->prefix, GRANITE_ASSET_MODEL,
                            error, error_size)) return -1;
    emit_granite_plan(work, model);
    snprintf(remote.base, sizeof remote.base,
             "https://huggingface.co/%s/resolve/%s",
             GRANITE_REPOSITORY, GRANITE_REVISION);
    if (getenv("HF_TOKEN"))
        snprintf(remote.token, sizeof remote.token, "%s", getenv("HF_TOKEN"));
    remote.curl = curl_easy_init();
    if (!remote.curl)
        return snprintf(error, error_size, "cannot initialize HTTPS"), -1;
    source.context = &remote;
    source.read_range = remote_read;
    phase("metadata", "Downloading Granite 4.2 30B metadata");
    if (manifest_load_for(&remote, &manifest, GRANITE_REPOSITORY,
                          GRANITE_REVISION, GRANITE_ASSET_MODEL,
                          error, error_size) ||
        download_granite_metadata(&manifest, &remote, work,
                                  error, error_size) ||
        path_join(index_path, sizeof index_path, work->source,
                  "model.safetensors.index.json") ||
        validate_shards(&manifest, index_path, error, error_size) ||
        cancelled) goto done;
    if (work->make_vocabulary) {
        phase("vocabulary", "Converting the Granite vocabulary");
        if (path_join(tokenizer_path, sizeof tokenizer_path,
                      work->source, "tokenizer.json") ||
            atomic_vocabulary(tokenizer_path, work->vocabulary,
                              error, error_size)) goto done;
    }
    if (work->make_q4) {
        phase("weights_q4_k_m", "Streaming Granite 4.2 30B Q4_K_M weights");
        if (atomic_granite_conversion(work->source, work->q4, &source, 1,
                                      error, error_size)) goto done;
    }
    if (cancelled || copy_granite_runtime(work, error, error_size) ||
        cancelled || write_granite_manifest(work, &manifest,
                                            error, error_size)) goto done;
    snprintf(message, sizeof message, "Installed %s", model);
    phase("finish", message);
    result = 0;
done:
    if (cancelled && !error[0])
        snprintf(error, error_size, "installation cancelled");
    curl_easy_cleanup(remote.curl);
    manifest_free(&manifest);
    if (!result) cleanup_granite_source(work);
    return result;
}

static int install_model(Work *work, const char *explicit_quantizer, char *error, size_t error_size) {
    Manifest manifest = {0};
    Remote remote = {0};
    Qwen35Source source;
    char index_path[MAX_PATH], tokenizer_path[MAX_PATH];
    int result = -1;
    (void)explicit_quantizer;
    if (!access(work->temporary_fp16_marker, F_OK) &&
        (work->want_fp16 || (!work->make_q4 && qwen_asset_valid(work->q4, 0)))) {
        if (!work->want_fp16 && unlink(work->fp16) && errno != ENOENT) {
            snprintf(error, error_size, "cannot remove temporary FP16 weights");
            return -1;
        }
        if (unlink(work->temporary_fp16_marker)) {
            snprintf(error, error_size, "cannot remove temporary FP16 marker");
            return -1;
        }
    }
    if (!work->make_fp16 && !work->make_q4 && !work->make_vision && !work->make_vocabulary) {
        if (qwen_metadata_complete(work)) {
            phase("finish", "qwen3.8-27b is already installed");
            return 0;
        }
    }
    if (cancelled) return snprintf(error, error_size, "installation cancelled"), -1;
    if (disk_preflight(work, error, error_size)) return -1;
    if (invalidate_manifest(work->prefix, MODEL, error, error_size)) return -1;
    emit_plan(work);
    snprintf(remote.base, sizeof remote.base, "https://huggingface.co/%s/resolve/%s", REPOSITORY, REVISION);
    if (getenv("HF_TOKEN")) snprintf(remote.token, sizeof remote.token, "%s", getenv("HF_TOKEN"));
    remote.curl = curl_easy_init();
    if (!remote.curl) return snprintf(error, error_size, "cannot initialize HTTPS"), -1;
    source.context = &remote;
    source.read_range = remote_read;
    phase("metadata", "Downloading qwen3.8-27b metadata");
    if (manifest_load(&remote, &manifest, error, error_size) ||
        download_metadata(&manifest, &remote, work, error, error_size) ||
        path_join(index_path, sizeof index_path, work->source, "model.safetensors.index.json") ||
        validate_shards(&manifest, index_path, error, error_size) ||
        cancelled) goto done;
    if (work->make_vocabulary) {
        phase("vocabulary", "Converting the vocabulary");
        if (path_join(tokenizer_path, sizeof tokenizer_path, work->source, "tokenizer.json") ||
            atomic_vocabulary(tokenizer_path, work->vocabulary, error, error_size)) goto done;
    }
    if (work->make_fp16) {
        phase("weights", "Streaming qwen3.8-27b FP16 weights from Qwen/Qwen3.8-27B");
        if (atomic_conversion(qwen35_convert, work->source, work->fp16, &source, 0,
                              error, error_size)) goto done;
    }
    if (work->make_q4) {
        phase("weights_q4_k_m", "Streaming qwen3.8-27b Q4_K_M weights");
        if (atomic_conversion(qwen35_direct_q4, work->source, work->q4, &source, 0,
                              error, error_size)) goto done;
    }
    if (work->make_vision) {
        phase("vision", "Streaming the vision tower");
        if (atomic_conversion(qwen35_convert, work->source, work->vision, &source, 1,
                              error, error_size)) goto done;
    }
    if (!work->keep_fp16 && !access(work->temporary_fp16_marker, F_OK)) {
        char directory[MAX_PATH];
        if (unlink(work->fp16) && errno != ENOENT) {
            snprintf(error, error_size, "cannot remove temporary FP16 weights");
            goto done;
        }
        if (!parent_directory(work->fp16, directory, sizeof directory)) rmdir(directory);
        if (unlink(work->temporary_fp16_marker)) {
            snprintf(error, error_size, "cannot remove temporary FP16 marker");
            goto done;
        }
    }
    if (cancelled || copy_runtime(work, error, error_size) || cancelled ||
        write_manifest(work, &manifest, error, error_size)) goto done;
    phase("finish", "Installed qwen3.8-27b");
    result = 0;
done:
    if (cancelled && !error[0]) snprintf(error, error_size, "installation cancelled");
    curl_easy_cleanup(remote.curl);
    manifest_free(&manifest);
    if (!result) cleanup_source(work);
    return result;
}

static void usage(FILE *file) {
    fprintf(file,
            "usage: ananke-aot-install qwen3.8-27b [--prefix PATH] [--accept-license apache-2.0]\n"
            "       [--precision fp16|q4_k_m]... [--quantizer PATH] [--force] [--progress-json]\n"
            "       ananke-aot-install qwen3.8-27b-512k-q4_k_m|qwen3.8-27b-512k-kivi8-g128-q4_k_m [--prefix PATH]\n"
            "       --accept-license apache-2.0 [--precision q4_k_m] [--quantizer PATH]\n"
            "       [--force] [--progress-json]\n"
            "       ananke-aot-install granite-4.2-30b-512k-q4_k_m|granite-4.2-30b-512k-kivi8-g128-q4_k_m [--prefix PATH]\n"
            "       --accept-license apache-2.0 [--precision q4_k_m] [--quantizer PATH]\n"
            "       [--force] [--progress-json]\n"
            "       ananke-aot-install " MUSE_MODEL "|" MUSE_KIVI_MODEL "|" MUSE_W4A8_MODEL " [--prefix PATH]\n"
            "       --accept-license apache-2.0 [--precision q4_k] [--force] [--progress-json]\n"
            "       ananke-aot-install all-MiniLM-L6-v2 [--prefix PATH] --accept-license apache-2.0 [--force] [--progress-json]\n");
}

int main(int argc, char **argv) {
    const char *prefix = NULL, *quantizer = NULL, *accepted = NULL;
    int fp16 = 0, q4 = 0, force = 0;
    Work work;
    GraniteWork granite;
    MuseWork muse;
    int lock_fd = -1;
    char error[2048] = {0};
    int is_granite = argc >= 2 && (!strcmp(argv[1], GRANITE_NATIVE_MODEL) ||
                                   !strcmp(argv[1], GRANITE_KIVI_MODEL));
    int is_qwen_512k = argc >= 2 && (!strcmp(argv[1], QWEN_512K_NATIVE_MODEL) ||
                                   !strcmp(argv[1], QWEN_512K_KIVI_MODEL));
    int is_muse = argc >= 2 && (!strcmp(argv[1], MUSE_MODEL) || !strcmp(argv[1], MUSE_KIVI_MODEL) ||
                                !strcmp(argv[1], MUSE_W4A8_MODEL));
    for (int i = 2; i < argc; i++)
        if (!strcmp(argv[i], "--progress-json")) progress_json = 1;
    if (argc < 2 || (strcmp(argv[1], MODEL) &&
                     strcmp(argv[1], "all-MiniLM-L6-v2") &&
                     !is_granite && !is_qwen_512k && !is_muse)) {
        usage(stderr);
        return 2;
    }
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--prefix") && i + 1 < argc) prefix = argv[++i];
        else if (!strcmp(argv[i], "--accept-license") && i + 1 < argc) accepted = argv[++i];
        else if (!strcmp(argv[i], "--precision") && i + 1 < argc) {
            const char *precision = argv[++i];
            if (!strcmp(
                    argv[1], "all-MiniLM-L6-v2") &&
                !strcmp(precision, "fp32")) {
            } else if (is_muse && !strcmp(precision, "q4_k")) {
                q4 = 1;
            } else if (is_granite &&
                       !strcmp(precision, "q4_k_m")) {
                q4 = 1;
            } else if (is_qwen_512k &&
                       !strcmp(precision, "q4_k_m")) {
                q4 = 1;
            } else if (is_muse) {
                snprintf(error, sizeof error,
                         "%s comes in q4_k", argv[1]);
                goto fail;
            } else if (is_granite) {
                snprintf(error, sizeof error,
                         "%s comes in q4_k_m", argv[1]);
                goto fail;
            } else if (is_qwen_512k) {
                snprintf(error, sizeof error,
                         "%s comes in q4_k_m", argv[1]);
                goto fail;
            } else if (!strcmp(precision, "fp16")) {
                fp16 = 1;
            } else if (!strcmp(precision, "q4_k_m")) {
                q4 = 1;
            }
            else { snprintf(error, sizeof error, "qwen3.8-27b comes in fp16 and q4_k_m"); goto fail; }
        } else if (!strcmp(argv[i], "--quantizer") && i + 1 < argc) quantizer = argv[++i];
        else if (!strcmp(argv[i], "--force")) force = 1;
        else if (!strcmp(argv[i], "--progress-json")) progress_json = 1;
        else { snprintf(error, sizeof error, "unknown argument: %s", argv[i]); goto fail; }
    }
    if (!fp16 && !q4) {
        if (is_granite || is_qwen_512k || is_muse) q4 = 1;
        else fp16 = 1;
    }
    if (!strcmp(argv[1], "all-MiniLM-L6-v2")) {
        if (!accepted || strcmp(accepted, "apache-2.0")) {
            snprintf(error, sizeof error,
                     "license apache-2.0 not accepted for all-MiniLM-L6-v2; use --accept-license apache-2.0");
            goto fail;
        }
        if (!prefix) prefix = default_prefix();
        if (!prefix || prefix[0] != '/') {
            snprintf(error, sizeof error, "the Moirae prefix must be an absolute path");
            goto fail;
        }
    } else if (!accepted || strcmp(accepted, LICENSE_ID)) {
        snprintf(error, sizeof error,
                 "license apache-2.0 not accepted for %s; use --accept-license apache-2.0",
                 argv[1]);
        goto fail;
    }
    if (strcmp(argv[1], "all-MiniLM-L6-v2")) {
        if (!prefix) prefix = default_prefix();
        if (!prefix || prefix[0] != '/') {
            snprintf(error, sizeof error, "the Moirae prefix must be an absolute path");
            goto fail;
        }
    }
    if (curl_global_init(CURL_GLOBAL_DEFAULT)) {
        snprintf(error, sizeof error, "cannot initialize libcurl");
        goto fail;
    }
    signal(SIGTERM, terminated);
    signal(SIGINT, terminated);
    lock_fd = lock_install(prefix,
                           is_granite ? GRANITE_ASSET_MODEL :
                           is_muse ? MUSE_MODEL :
                           is_qwen_512k ? MODEL : argv[1],
                           error, sizeof error);
    if (lock_fd < 0) goto fail;
    if (strcmp(argv[1], "all-MiniLM-L6-v2") && !is_granite &&
        !is_muse &&
        work_init(&work, prefix, fp16, q4, force, error, sizeof error)) {
        if (!error[0]) snprintf(error, sizeof error, "cannot prepare Qwen installation paths");
        goto fail;
    }
    if (is_granite &&
        granite_work_init(&granite, prefix, force, error, sizeof error)) {
        if (!error[0]) snprintf(error, sizeof error,
                                "cannot prepare Granite installation paths");
        goto fail;
    }
    if (is_muse &&
        muse_work_init(
            &muse, prefix, force, error, sizeof error)) {
        if (!error[0]) snprintf(
            error, sizeof error,
            "cannot prepare Muse installation paths");
        goto fail;
    }
    if (!strcmp(argv[1], "all-MiniLM-L6-v2")) {
        if (!accepted || strcmp(accepted, "apache-2.0")) {
            snprintf(error, sizeof error,
                     "license apache-2.0 not accepted for all-MiniLM-L6-v2; use --accept-license apache-2.0");
            goto fail;
        }
        if (!prefix) prefix = default_prefix();
        if (!prefix || prefix[0] != '/') {
            snprintf(error, sizeof error, "the Moirae prefix must be an absolute path");
            goto fail;
        }
        if (install_minilm(prefix, force, error, sizeof error)) goto fail;
    } else if (is_granite) {
        if (install_granite(&granite, argv[1], error, sizeof error)) goto fail;
    } else if (is_muse) {
        if (install_muse(&muse, argv[1], error, sizeof error)) goto fail;
    } else if (install_model(&work, quantizer, error, sizeof error)) goto fail;
    event("done", NULL, NULL, NULL, 0, 0);
    close(lock_fd);
    curl_global_cleanup();
    return 0;
fail:
    if (cancelled) snprintf(error, sizeof error, "installation cancelled");
    else if (!error[0]) snprintf(error, sizeof error, "installation failed");
    if (progress_json) event("error", NULL, error, NULL, 0, 0);
    else fprintf(stderr, "ananke-aot-install: %s\n", error);
    if (lock_fd >= 0) close(lock_fd);
    curl_global_cleanup();
    return 1;
}

