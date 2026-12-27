#define _POSIX_C_SOURCE 200809L
#define _DARWIN_C_SOURCE
#include "ananke_dashboard.h"
#include "disk.h"
#include "json.h"
#include "utf8.h"

#include <CommonCrypto/CommonDigest.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <zlib.h>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

#define RECENT_SECONDS 600
#define MAX_ARCHIVE_FILES 200000
#define ARCHIVE_SUFFIX ".tar.gz"
#define ARCHIVE_MANIFEST "archive.json"
#define BLOCK_SIZE 512

typedef struct {
    char id[17];
    char *path;
    uint64_t bytes;
    uint64_t cache;
    time_t used;
    char *status;
    int pending;
    char (*engines)[17];
    size_t engine_count;
    size_t engine_capacity;
    int conversation;
} Group;

typedef struct {
    char id[17];
    char *path;
    uint64_t bytes;
    uint64_t cache;
    time_t used;
    int claimed;
} Engine;

typedef struct {
    char *source;
    char *archive;
    uint64_t bytes;
    char digest[65];
} Member;

typedef struct {
    Member *items;
    size_t count;
    size_t capacity;
} Members;

typedef struct {
    Group *items;
    size_t count;
    size_t capacity;
    Engine *engines;
    size_t engine_count;
    size_t engine_capacity;
    uint64_t archives;
    uint64_t total;
    uint64_t cache;
} Scan;

static void disk_error(char *error, size_t size, const char *format, ...) {
    va_list arguments;
    if (!error || !size) return;
    va_start(arguments, format);
    vsnprintf(error, size, format, arguments);
    va_end(arguments);
}

static char *dup_path(const char *left, const char *right) {
    size_t a = strlen(left), b = strlen(right);
    char *value = malloc(a + b + 2);
    if (!value) return NULL;
    memcpy(value, left, a);
    value[a] = '/';
    memcpy(value + a + 1, right, b + 1);
    return value;
}

static int session_id(const char *name, char uppercase[17]) {
    if (strlen(name) != 16) return 0;
    for (size_t i = 0; i < 16; ++i) {
        unsigned char c = (unsigned char)name[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'))) return 0;
        uppercase[i] = (char)(c >= 'a' && c <= 'f' ? c - 'a' + 'A' : c);
    }
    uppercase[16] = '\0';
    return 1;
}

static uint64_t allocated(const struct stat *metadata) {
    if (metadata->st_blocks <= 0) return 0;
    return (uint64_t)metadata->st_blocks * 512;
}

static int tree_size(const char *path, uint64_t *size, time_t *newest) {
    DIR *directory = opendir(path);
    if (!directory) return -1;
    struct dirent *entry;
    *size = 0;
    *newest = 0;
    while ((entry = readdir(directory))) {
        if (!strcmp(entry->d_name, ".") || !strcmp(entry->d_name, "..")) continue;
        char *child = dup_path(path, entry->d_name);
        struct stat metadata;
        if (!child) { closedir(directory); return -1; }
        if (lstat(child, &metadata)) { free(child); continue; }
        if (S_ISDIR(metadata.st_mode)) {
            uint64_t nested;
            time_t modified;
            if (tree_size(child, &nested, &modified) == 0) {
                *size += nested;
                if (modified > *newest) *newest = modified;
            }
        } else {
            *size += allocated(&metadata);
            if (metadata.st_mtime > *newest) *newest = metadata.st_mtime;
        }
        free(child);
    }
    closedir(directory);
    return 0;
}

static int cache_size(const char *path, const char *name, uint64_t *size) {
    char *file = dup_path(path, name);
    struct stat metadata;
    *size = 0;
    if (!file) return -1;
    if (lstat(file, &metadata) == 0 && S_ISREG(metadata.st_mode)) *size = allocated(&metadata);
    free(file);
    return 0;
}

static int grow(void **items, size_t *capacity, size_t count, size_t size) {
    if (count < *capacity) return 0;
    size_t next = *capacity ? *capacity * 2 : 16;
    void *grown = realloc(*items, next * size);
    if (!grown) return -1;
    *items = grown;
    *capacity = next;
    return 0;
}

static void free_group(Group *group) {
    free(group->path);
    free(group->status);
    free(group->engines);
}

static void free_scan(Scan *scan) {
    for (size_t i = 0; i < scan->count; ++i) free_group(&scan->items[i]);
    for (size_t i = 0; i < scan->engine_count; ++i) free(scan->engines[i].path);
    free(scan->items);
    free(scan->engines);
    memset(scan, 0, sizeof *scan);
}

static char *read_file(const char *path, size_t limit) {
    int descriptor = open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
    struct stat metadata;
    char *data = NULL;
    size_t used = 0;
    if (descriptor < 0) return NULL;
    if (fstat(descriptor, &metadata) || !S_ISREG(metadata.st_mode) || metadata.st_size < 0 ||
        (uint64_t)metadata.st_size > limit) goto done;
    data = malloc((size_t)metadata.st_size + 1);
    if (!data) goto done;
    while (used < (size_t)metadata.st_size) {
        ssize_t count = read(descriptor, data + used, (size_t)metadata.st_size - used);
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) { free(data); data = NULL; goto done; }
        used += (size_t)count;
    }
    data[used] = '\0';
done:
    close(descriptor);
    return data;
}

static int compare_group(const void *left, const void *right) {
    const Group *a = left, *b = right;
    return a->used < b->used ? -1 : a->used > b->used ? 1 : strcmp(a->id, b->id);
}

static Engine *find_engine(Scan *scan, const char *id) {
    for (size_t i = 0; i < scan->engine_count; ++i)
        if (!strcmp(scan->engines[i].id, id)) return &scan->engines[i];
    return NULL;
}

static int scan_engines(Scan *scan, const char *root) {
    char *sessions = dup_path(root, "session");
    DIR *directory = sessions ? opendir(sessions) : NULL;
    struct dirent *entry;
    free(sessions);
    if (!directory) return 0;
    sessions = dup_path(root, "session");
    while ((entry = readdir(directory))) {
        char upper[17];
        char *path = NULL;
        struct stat metadata;
        if (!session_id(entry->d_name, upper)) continue;
        path = sessions ? dup_path(sessions, entry->d_name) : NULL;
        if (!path || lstat(path, &metadata) || !S_ISDIR(metadata.st_mode)) { free(path); continue; }
        if (grow((void **)&scan->engines, &scan->engine_capacity, scan->engine_count, sizeof *scan->engines)) {
            free(path); closedir(directory); free(sessions); return -1;
        }
        Engine *engine = &scan->engines[scan->engine_count++];
        memset(engine, 0, sizeof *engine);
        memcpy(engine->id, upper, sizeof upper);
        engine->path = path;
        if (tree_size(path, &engine->bytes, &engine->used)) engine->bytes = engine->used = 0;
        uint64_t attention = 0, state = 0;
        if (cache_size(path, "attention.kv", &attention) || cache_size(path, "mamba.state", &state)) {
            closedir(directory); free(sessions); return -1;
        }
        engine->cache = attention + state;
    }
    closedir(directory);
    free(sessions);
    return 0;
}

static int scan_conversations(Scan *scan, const char *root) {
    char *sessions = dup_path(root, "session");
    DIR *directory = sessions ? opendir(sessions) : NULL;
    struct dirent *entry;
    if (!directory) { free(sessions); return 0; }
    while ((entry = readdir(directory))) {
        char upper[17];
        char *path = NULL, *record_path = NULL, *record = NULL;
        struct stat metadata;
        JVal *parsed = NULL;
        if (!session_id(entry->d_name, upper)) continue;
        path = dup_path(sessions, entry->d_name);
        if (!path || lstat(path, &metadata) || !S_ISDIR(metadata.st_mode)) { free(path); continue; }
        record_path = dup_path(path, "conversation.json");
        record = record_path ? read_file(record_path, 8 * 1024 * 1024) : NULL;
        free(record_path);
        if (!record) { free(path); continue; }
        parsed = json_parse_str(record);
        free(record);
        if (!parsed || parsed->type != J_OBJ) { json_free(parsed); free(path); continue; }
        if (grow((void **)&scan->items, &scan->capacity, scan->count, sizeof *scan->items)) {
            json_free(parsed); free(path); closedir(directory); free(sessions); return -1;
        }
        Group *group = &scan->items[scan->count++];
        memset(group, 0, sizeof *group);
        memcpy(group->id, upper, sizeof upper);
        group->path = path;
        group->conversation = 1;
        const char *status = json_str(json_get(parsed, "status"));
        group->status = status ? strdup(status) : NULL;
        group->pending = json_get(parsed, "pending") && json_get(parsed, "pending")->type == J_BOOL &&
                         json_get(parsed, "pending")->boolean;
        tree_size(path, &group->bytes, &group->used);
        const JVal *links = json_get(parsed, "links");
        if (links && links->type == J_ARR) {
            for (size_t i = 0; i < links->count; ++i) {
                const char *id = json_str(json_get(links->items[i], "id"));
                char normalized[17];
                Engine *engine = id && session_id(id, normalized) ? find_engine(scan, normalized) : NULL;
                if (!engine || engine->claimed) continue;
                if (grow((void **)&group->engines, &group->engine_capacity, group->engine_count, 17)) {
                    json_free(parsed); free(path); closedir(directory); free(sessions); return -1;
                }
                engine->claimed = 1;
                memcpy(group->engines[group->engine_count++], normalized, 17);
                group->bytes += engine->bytes;
                group->cache += engine->cache;
                if (engine->used > group->used) group->used = engine->used;
            }
        }
        json_free(parsed);
    }
    closedir(directory);
    free(sessions);
    return 0;
}

static int scan_archive_bytes(Scan *scan, const char *home, const char *name) {
    size_t a = strlen(home) + strlen(name) + 16;
    char *directory = malloc(a);
    if (!directory) return -1;
    snprintf(directory, a, "%s/archive/%s", home, name);
    DIR *entries = opendir(directory);
    struct dirent *entry;
    if (!entries) { free(directory); return 0; }
    while ((entry = readdir(entries))) {
        char *path = dup_path(directory, entry->d_name);
        struct stat metadata;
        if (path && !lstat(path, &metadata) && S_ISREG(metadata.st_mode)) scan->archives += allocated(&metadata);
        free(path);
    }
    closedir(entries);
    free(directory);
    return 0;
}

static int scan_installation(Scan *scan, const char *home, const char *name,
                             const char *moirae, const char *moirai) {
    memset(scan, 0, sizeof *scan);
    if (scan_engines(scan, moirae) || scan_conversations(scan, moirai) || scan_archive_bytes(scan, home, name))
        return -1;
    for (size_t i = 0; i < scan->engine_count; ++i) {
        Engine *engine = &scan->engines[i];
        if (engine->claimed) continue;
        if (grow((void **)&scan->items, &scan->capacity, scan->count, sizeof *scan->items)) return -1;
        Group *group = &scan->items[scan->count++];
        memset(group, 0, sizeof *group);
        memcpy(group->id, engine->id, 17);
        group->path = strdup(engine->path);
        group->bytes = engine->bytes;
        group->cache = engine->cache;
        group->used = engine->used;
        if (grow((void **)&group->engines, &group->engine_capacity, group->engine_count, 17)) return -1;
        memcpy(group->engines[0], engine->id, 17);
        group->engine_count = 1;
    }
    qsort(scan->items, scan->count, sizeof *scan->items, compare_group);
    for (size_t i = 0; i < scan->count; ++i) {
        scan->total += scan->items[i].bytes;
        scan->cache += scan->items[i].cache;
    }
    scan->total += scan->archives;
    return 0;
}

static int locked(const char *path, const char *name) {
    char *file = dup_path(path, name);
    int descriptor = file ? open(file, O_RDWR | O_NOFOLLOW) : -1;
    free(file);
    if (descriptor < 0) return 0;
    int result = flock(descriptor, LOCK_EX | LOCK_NB) != 0 && errno == EWOULDBLOCK;
    close(descriptor);
    return result;
}

static const char *busy_reason(Group *group, Scan *scan, time_t now) {
    if (group->conversation && locked(group->path, "conversation.lock"))
        return "a gateway has the conversation open";
    for (size_t i = 0; i < group->engine_count; ++i) {
        Engine *engine = find_engine(scan, group->engines[i]);
        if (engine && locked(engine->path, "backend.lock")) return "a backend runs on its engine session";
    }
    if (now - group->used < RECENT_SECONDS) return "it was used in the last 10 minutes";
    return NULL;
}

static const char *archive_reason(Group *group) {
    if (!group->conversation) return "an engine session no conversation links to";
    if (!group->status || strcmp(group->status, "clean")) return "it is not closed cleanly";
    if (group->pending) return "it has an unfinished turn";
    return NULL;
}

static int append_json_id(char **text, const char *id) {
    size_t used = *text ? strlen(*text) : 0;
    char *next = realloc(*text, used + strlen(id) + 5);
    if (!next) return -1;
    char *cursor = next + used;
    if (used) *cursor++ = ',';
    *cursor++ = '"';
    memcpy(cursor, id, 16);
    cursor += 16;
    *cursor++ = '"';
    *cursor = '\0';
    *text = next;
    return 0;
}

static int append_skip(char **text, const char *id, const char *reason) {
    size_t old = *text ? strlen(*text) : 0;
    size_t capacity = old + strlen(id) + strlen(reason) * 6 + 24;
    char *next = malloc(capacity);
    if (!next) return -1;
    size_t used = old;
    if (used) memcpy(next, *text, used), next[used++] = ',';
    used += (size_t)snprintf(next + used, capacity - used, "\"%.16s\":\"", id);
    for (const unsigned char *cursor = (const unsigned char *)reason; *cursor; ++cursor) {
        if (*cursor == '"' || *cursor == '\\') {
            next[used++] = '\\';
            next[used++] = (char)*cursor;
        } else if (*cursor < 0x20) used += (size_t)snprintf(next + used, capacity - used, "\\u%04x", *cursor);
        else next[used++] = (char)*cursor;
    }
    next[used++] = '"';
    next[used] = '\0';
    free(*text);
    *text = next;
    return 0;
}

static int remove_group_caches(Group *group, Scan *scan, uint64_t *freed) {
    *freed = 0;
    for (size_t i = 0; i < group->engine_count; ++i) {
        Engine *engine = find_engine(scan, group->engines[i]);
        if (!engine) continue;
        for (size_t j = 0; j < 2; ++j) {
            const char *name = j ? "mamba.state" : "attention.kv";
            char *path = dup_path(engine->path, name);
            struct stat metadata;
            if (!path) return -1;
            if (!lstat(path, &metadata) && S_ISREG(metadata.st_mode)) {
                uint64_t size = allocated(&metadata);
                if (unlink(path)) { free(path); return -1; }
                *freed += size;
            }
            free(path);
        }
    }
    return 0;
}

static void hex_digest(CC_SHA256_CTX *context, char result[65]) {
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, context);
    for (size_t i = 0; i < sizeof digest; ++i) snprintf(result + i * 2, 3, "%02x", digest[i]);
}

static int digest_file(const char *path, uint64_t *bytes, char result[65]) {
    unsigned char block[65536];
    CC_SHA256_CTX context;
    int descriptor = open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
    ssize_t count;
    *bytes = 0;
    if (descriptor < 0) return -1;
    CC_SHA256_Init(&context);
    while ((count = read(descriptor, block, sizeof block)) != 0) {
        if (count < 0 && errno == EINTR) continue;
        if (count < 0) { close(descriptor); return -1; }
        CC_SHA256_Update(&context, block, (CC_LONG)count);
        *bytes += (uint64_t)count;
    }
    close(descriptor);
    hex_digest(&context, result);
    return 0;
}

static void free_members(Members *members) {
    for (size_t i = 0; i < members->count; ++i) {
        free(members->items[i].source);
        free(members->items[i].archive);
    }
    free(members->items);
    memset(members, 0, sizeof *members);
}

static int add_member(Members *members, const char *source, const char *archive) {
    if (!dashboard_utf8((const unsigned char *)archive, strlen(archive))) return -1;
    if (members->count >= MAX_ARCHIVE_FILES ||
        grow((void **)&members->items, &members->capacity, members->count, sizeof *members->items))
        return -1;
    Member *member = &members->items[members->count++];
    memset(member, 0, sizeof *member);
    member->source = strdup(source);
    member->archive = strdup(archive);
    if (!member->source || !member->archive) return -1;
    return digest_file(source, &member->bytes, member->digest);
}

static int collect_members_root(Members *members, const char *root, const char *prefix,
                                int exclude_caches) {
    DIR *directory = opendir(root);
    struct dirent *entry;
    if (!directory) return -1;
    while ((entry = readdir(directory))) {
        if (!strcmp(entry->d_name, ".") || !strcmp(entry->d_name, "..")) continue;
        char *source = dup_path(root, entry->d_name);
        char *archive = dup_path(prefix, entry->d_name);
        struct stat metadata;
        if (!source || !archive) { free(source); free(archive); closedir(directory); return -1; }
        if (lstat(source, &metadata)) { free(source); free(archive); continue; }
        if (S_ISDIR(metadata.st_mode)) {
            int failed = collect_members_root(members, source, archive, exclude_caches);
            free(source); free(archive);
            if (failed) { closedir(directory); return -1; }
        } else if (S_ISREG(metadata.st_mode)) {
            if (exclude_caches &&
                (!strcmp(entry->d_name, "attention.kv") || !strcmp(entry->d_name, "mamba.state"))) {
                free(source); free(archive); continue;
            }
            if (add_member(members, source, archive)) {
                free(source); free(archive); closedir(directory); return -1;
            }
            free(source); free(archive);
        } else {
            free(source); free(archive);
        }
    }
    closedir(directory);
    return 0;
}

static int collect_members(Members *members, Group *group, Scan *scan) {
    if (group->conversation) {
        char prefix[64];
        snprintf(prefix, sizeof prefix, "moirai/%s", group->id);
        if (collect_members_root(members, group->path, prefix, 0)) return -1;
    }
    for (size_t i = 0; i < group->engine_count; ++i) {
        Engine *engine = find_engine(scan, group->engines[i]);
        char prefix[64];
        if (!engine) continue;
        snprintf(prefix, sizeof prefix, "moirae/%s", engine->id);
        if (collect_members_root(members, engine->path, prefix, 1)) return -1;
    }
    return 0;
}

static int tar_oct(char *field, size_t size, uint64_t value) {
    char format[24];
    int length = snprintf(format, sizeof format, "%0*llo", (int)size - 1, (unsigned long long)value);
    if (length != (int)size - 1) return -1;
    memcpy(field, format, size - 1);
    field[size - 1] = '\0';
    return 0;
}

static int tar_header(char header[512], const char *name, uint64_t bytes, mode_t mode, time_t modified) {
    memset(header, 0, 512);
    size_t name_len = strlen(name);
    const char *slash = name_len > 100 ? strrchr(name, '/') : NULL;
    if (name_len <= 100) memcpy(header, name, name_len);
    else {
        size_t prefix = slash ? (size_t)(slash - name) : 0;
        size_t base_len = slash ? strlen(slash + 1) : 0;
        if (!prefix || prefix > 155 || base_len > 100) return -1;
        memcpy(header + 345, name, prefix);
        memcpy(header, slash + 1, base_len);
    }
    if (tar_oct(header + 100, 8, mode & 0777) || tar_oct(header + 108, 8, 0) ||
        tar_oct(header + 116, 8, 0) || tar_oct(header + 124, 12, bytes) ||
        tar_oct(header + 136, 12, modified < 0 ? 0 : (uint64_t)modified)) return -1;
    memset(header + 148, ' ', 8);
    header[156] = '0';
    memcpy(header + 257, "ustar", 5);
    memcpy(header + 263, "00", 2);
    unsigned checksum = 0;
    for (size_t i = 0; i < 512; ++i) checksum += (unsigned char)header[i];
    snprintf(header + 148, 7, "%06o", checksum);
    header[154] = '\0';
    header[155] = ' ';
    return 0;
}

static int gzip_write(gzFile gzip, const void *data, size_t size) {
    const char *cursor = data;
    while (size) {
        unsigned chunk = size > INT_MAX ? INT_MAX : (unsigned)size;
        int wrote = gzwrite(gzip, cursor, chunk);
        if (wrote <= 0) return -1;
        cursor += wrote;
        size -= (size_t)wrote;
    }
    return 0;
}

static int write_member(gzFile gzip, const char *name, const char *source, size_t bytes) {
    char header[512], padding[512] = {0};
    unsigned char block[65536];
    struct stat metadata;
    int descriptor = open(source, O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
    if (descriptor < 0 || fstat(descriptor, &metadata) || !S_ISREG(metadata.st_mode) ||
        tar_header(header, name, bytes, metadata.st_mode, metadata.st_mtime) ||
        gzip_write(gzip, header, sizeof header)) {
        if (descriptor >= 0) close(descriptor);
        return -1;
    }
    while (bytes) {
        size_t want = bytes < sizeof block ? bytes : sizeof block;
        ssize_t count = read(descriptor, block, want);
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0 || gzip_write(gzip, block, (size_t)count)) { close(descriptor); return -1; }
        bytes -= (size_t)count;
    }
    close(descriptor);
    struct stat now;
    if (stat(source, &now) || now.st_size != metadata.st_size) return -1;
    size_t pad = (512 - (metadata.st_size % 512)) % 512;
    return pad ? gzip_write(gzip, padding, pad) : 0;
}

static int write_bytes(gzFile gzip, const char *name, const char *data, size_t bytes) {
    char header[512], padding[512] = {0};
    if (tar_header(header, name, bytes, 0600, time(NULL)) ||
        gzip_write(gzip, header, sizeof header) || gzip_write(gzip, data, bytes)) return -1;
    size_t pad = (512 - (bytes % 512)) % 512;
    return pad ? gzip_write(gzip, padding, pad) : 0;
}

static uint64_t tar_number(const char *field, size_t size) {
    uint64_t value = 0;
    int begun = 0;
    for (size_t i = 0; i < size; ++i) {
        unsigned char c = (unsigned char)field[i];
        if (c == ' ' || !c) {
            if (begun) break;
            continue;
        }
        begun = 1;
        if (c < '0' || c > '7') return UINT64_MAX;
        value = value * 8 + (uint64_t)(c - '0');
    }
    return value;
}

static int gzip_read_exact(gzFile gzip, void *data, size_t size) {
    char *cursor = data;
    while (size) {
        unsigned chunk = size > INT_MAX ? INT_MAX : (unsigned)size;
        int count = gzread(gzip, cursor, chunk);
        if (count <= 0) return -1;
        cursor += count;
        size -= (size_t)count;
    }
    return 0;
}

static int digest_archive_member(gzFile gzip, uint64_t bytes, char digest[65], size_t padding) {
    unsigned char block[65536];
    CC_SHA256_CTX context;
    CC_SHA256_Init(&context);
    while (bytes) {
        size_t want = bytes < sizeof block ? (size_t)bytes : sizeof block;
        if (gzip_read_exact(gzip, block, want)) return -1;
        CC_SHA256_Update(&context, block, (CC_LONG)want);
        bytes -= want;
    }
    hex_digest(&context, digest);
    if (padding && gzip_read_exact(gzip, block, padding)) return -1;
    return 0;
}

static int verify_archive(const char *path, Members *members, const char *manifest) {
    gzFile gzip = gzopen(path, "rb");
    char header[512], name[257], digest[65], padding[512];
    int verified = 0;
    if (!gzip) return -1;
    while (!gzip_read_exact(gzip, header, sizeof header)) {
        int zero = 1;
        for (size_t i = 0; i < sizeof header; ++i) if (header[i]) zero = 0;
        if (zero) break;
        size_t prefix = strnlen(header + 345, 155);
        size_t base = strnlen(header, 100);
        if (prefix) snprintf(name, sizeof name, "%.*s/%.*s", (int)prefix, header + 345, (int)base, header);
        else snprintf(name, sizeof name, "%.*s", (int)base, header);
        uint64_t bytes = tar_number(header + 124, 12);
        if (bytes == UINT64_MAX || bytes > SIZE_MAX) goto failed;
        size_t pad = (size_t)((512 - (bytes % 512)) % 512);
        if (!strcmp(name, ARCHIVE_MANIFEST)) {
            char *actual = malloc((size_t)bytes + 1);
            if (!actual) goto failed;
            if (gzip_read_exact(gzip, actual, (size_t)bytes)) { free(actual); goto failed; }
            actual[bytes] = '\0';
            int match = strlen(manifest) == bytes && !memcmp(actual, manifest, (size_t)bytes);
            free(actual);
            if (!match || (pad && gzip_read_exact(gzip, padding, pad))) goto failed;
            verified |= 1;
            continue;
        }
        Member *member = NULL;
        for (size_t i = 0; i < members->count; ++i)
            if (!strcmp(members->items[i].archive, name)) { member = &members->items[i]; break; }
        if (!member || bytes != member->bytes ||
            digest_archive_member(gzip, bytes, digest, pad) || strcmp(digest, member->digest)) goto failed;
        ++verified;
    }
    gzclose(gzip);
    return verified == (int)members->count + 1 ? 0 : -1;
failed:
    gzclose(gzip);
    return -1;
}

static void manifest_string(FILE *stream, const char *text) {
    fputc('"', stream);
    for (const unsigned char *cursor = (const unsigned char *)text; *cursor; ++cursor) {
        if (*cursor == '"' || *cursor == '\\') fprintf(stream, "\\%c", *cursor);
        else if (*cursor < 0x20) fprintf(stream, "\\u%04x", *cursor);
        else fputc(*cursor, stream);
    }
    fputc('"', stream);
}

static char *manifest_json(Group *group, Members *members) {
    char *manifest = NULL;
    size_t used = 0;
    FILE *stream = open_memstream(&manifest, &used);
    if (!stream) return NULL;
    fputs("{\"format\":\"ananke-session-archive\",\"version\":1,\"id\":", stream);
    manifest_string(stream, group->id);
    fputs(",\"engines\":[", stream);
    for (size_t i = 0; i < group->engine_count; ++i) {
        if (i) fputc(',', stream);
        manifest_string(stream, group->engines[i]);
    }
    fprintf(stream, "],\"created\":%ld,\"files\":{", time(NULL));
    for (size_t i = 0; i < members->count; ++i) {
        if (i) fputc(',', stream);
        manifest_string(stream, members->items[i].archive);
        fprintf(stream, ":{\"sha256\":\"%s\",\"bytes\":%llu}",
                members->items[i].digest, (unsigned long long)members->items[i].bytes);
    }
    fputs("}}", stream);
    if (fclose(stream)) { free(manifest); return NULL; }
    return manifest;
}

static int mkdir_private_path(const char *path) {
    char *copy = strdup(path), *cursor;
    if (!copy) return -1;
    for (cursor = copy + 1; *cursor; ++cursor) {
        if (*cursor != '/') continue;
        *cursor = '\0';
        if (mkdir(copy, 0700) && errno != EEXIST) { free(copy); return -1; }
        *cursor = '/';
    }
    if (mkdir(copy, 0700) && errno != EEXIST) { free(copy); return -1; }
    free(copy);
    return 0;
}

static uint64_t file_allocated(const char *path) {
    struct stat metadata;
    return lstat(path, &metadata) ? 0 : allocated(&metadata);
}

static int lock_group(Group *group, Scan *scan, int *descriptors, int *count) {
    const char **names = calloc(group->engine_count + 1, sizeof *names);
    char **paths = calloc(group->engine_count + 1, sizeof *paths);
    size_t number = 0;
    if (!names || !paths) { free(names); free(paths); return -1; }
    if (group->conversation) { paths[number] = group->path; names[number++] = "conversation.lock"; }
    for (size_t i = 0; i < group->engine_count; ++i) {
        Engine *engine = find_engine(scan, group->engines[i]);
        if (engine) { paths[number] = engine->path; names[number++] = "backend.lock"; }
    }
    for (size_t i = 0; i < number; ++i) {
        char *lock = dup_path(paths[i], names[i]);
        if (!lock) { free(names); free(paths); return -1; }
        int descriptor = open(lock, O_RDWR | O_CREAT | O_NOFOLLOW, 0600);
        free(lock);
        if (descriptor < 0 || flock(descriptor, LOCK_EX | LOCK_NB)) {
            if (descriptor >= 0) close(descriptor);
            free(names);
            free(paths);
            return -1;
        }
        descriptors[(*count)++] = descriptor;
    }
    free(names);
    free(paths);
    return 0;
}

static int remove_directory(const char *path) {
    DIR *directory = opendir(path);
    struct dirent *entry;
    if (!directory) return unlink(path) == 0 ? 0 : -1;
    while ((entry = readdir(directory))) {
        if (!strcmp(entry->d_name, ".") || !strcmp(entry->d_name, "..")) continue;
        char *child = dup_path(path, entry->d_name);
        struct stat metadata;
        if (!child) { closedir(directory); return -1; }
        if (!lstat(child, &metadata) && S_ISDIR(metadata.st_mode)) remove_directory(child);
        else unlink(child);
        free(child);
    }
    closedir(directory);
    return rmdir(path);
}

static int archive_group(const char *home, const char *name, Group *group, Scan *scan,
                         uint64_t *kept, char *error, size_t error_size) {
    Members members = {0};
    char *archive_dir = NULL, *target = NULL, *temporary = NULL, *manifest = NULL;
    int descriptor = -1, *locks = calloc(group->engine_count + 1, sizeof *locks);
    int locked_count = 0, status = -1;
    gzFile gzip = NULL;
    if (!locks) {
        disk_error(error, error_size, "cannot allocate archive locks");
        goto done;
    }
    if (lock_group(group, scan, locks, &locked_count)) {
        disk_error(error, error_size, "in use");
        goto done;
    }
    if (collect_members(&members, group, scan)) {
        disk_error(error, error_size, "cannot collect session files");
        goto done;
    }
    size_t length = strlen(home) + strlen(name) + strlen(group->id) + 32;
    archive_dir = malloc(length);
    target = malloc(length);
    temporary = malloc(length);
    if (!archive_dir || !target || !temporary) goto memory;
    snprintf(archive_dir, length, "%s/archive/%s", home, name);
    snprintf(target, length, "%s/%s%s", archive_dir, group->id, ARCHIVE_SUFFIX);
    snprintf(temporary, length, "%s/.archive-%s-XXXXXX", archive_dir, group->id);
    if (mkdir_private_path(archive_dir)) {
        disk_error(error, error_size, "cannot create archive directory: %s", strerror(errno));
        goto done;
    }
    if (access(target, F_OK) == 0) {
        disk_error(error, error_size, "%s already exists", target);
        goto done;
    }
    descriptor = mkstemp(temporary);
    if (descriptor < 0 || fchmod(descriptor, 0600) || close(descriptor) || !(gzip = gzopen(temporary, "wb"))) {
        disk_error(error, error_size, "cannot create archive: %s", strerror(errno));
        goto done;
    }
    descriptor = -1;
    manifest = manifest_json(group, &members);
    if (!manifest || write_bytes(gzip, ARCHIVE_MANIFEST, manifest, strlen(manifest))) {
        disk_error(error, error_size, "cannot write archive manifest");
        goto done;
    }
    for (size_t i = 0; i < members.count; ++i) {
        if (write_member(gzip, members.items[i].archive, members.items[i].source,
                         (size_t)members.items[i].bytes)) {
            disk_error(error, error_size, "cannot write %s to archive", members.items[i].archive);
            goto done;
        }
    }
    char end[1024] = {0};
    if (gzip_write(gzip, end, sizeof end) || gzclose(gzip)) {
        gzip = NULL;
        disk_error(error, error_size, "cannot finish archive");
        goto done;
    }
    gzip = NULL;
    descriptor = open(temporary, O_RDONLY);
    if (descriptor < 0 || fsync(descriptor)) {
        disk_error(error, error_size, "cannot sync archive");
        goto done;
    }
    close(descriptor);
    descriptor = -1;
    if (verify_archive(temporary, &members, manifest)) {
        disk_error(error, error_size, "archive does not read back as written");
        goto done;
    }
    if (rename(temporary, target)) {
        disk_error(error, error_size, "cannot publish archive: %s", strerror(errno));
        goto done;
    }
    free(temporary);
    temporary = NULL;
    if (group->conversation && remove_directory(group->path)) {
        disk_error(error, error_size, "archive was written but cannot remove session directory");
        goto done;
    }
    for (size_t i = 0; i < group->engine_count; ++i) {
        Engine *engine = find_engine(scan, group->engines[i]);
        if (engine && remove_directory(engine->path)) {
            disk_error(error, error_size, "archive was written but cannot remove engine directory");
            goto done;
        }
    }
    *kept = file_allocated(target);
    status = 0;
    goto done;
memory:
    disk_error(error, error_size, "cannot allocate archive operation");
done:
    if (gzip) gzclose(gzip);
    if (descriptor >= 0) close(descriptor);
    if (temporary) unlink(temporary);
    free(manifest);
    free(temporary);
    free(archive_dir);
    free(target);
    free_members(&members);
    for (int i = 0; i < locked_count; ++i) close(locks[i]);
    free(locks);
    return status;
}

int ananke_dashboard_disk_collect(const char *home, const char *name,
                                  const char *moirae, const char *moirai,
                                  uint64_t quota, int dry_run,
                                  AnankeDiskResult *result,
                                  char *error, size_t error_size) {
    Scan scan = {0};
    uint64_t total;
    time_t now = time(NULL);
    memset(result, 0, sizeof *result);
    if (!home || !*home || !name || !*name || !moirae || !moirai || !quota) {
        disk_error(error, error_size, "disk collection requires a positive quota and installation paths");
        return -1;
    }
    if (scan_installation(&scan, home, name, moirae, moirai)) {
        disk_error(error, error_size, "cannot scan installation disk usage: %s", strerror(errno));
        free_scan(&scan);
        return -1;
    }
    result->before = result->after = scan.total;
    result->quota = quota;
    result->cache = scan.cache;
    total = scan.total;
    for (size_t i = 0; i < scan.count && total > quota; ++i) {
        Group *group = &scan.items[i];
        const char *busy;
        uint64_t freed = group->cache;
        if (!group->cache) continue;
        busy = busy_reason(group, &scan, now);
        if (busy && strcmp(busy, "it was used in the last 10 minutes")) {
            if (append_skip(&result->skipped, group->id, busy)) goto memory;
            continue;
        }
        if (!dry_run && remove_group_caches(group, &scan, &freed)) {
            disk_error(error, error_size, "cannot remove caches for %s: %s", group->id, strerror(errno));
            goto failed;
        }
        total -= freed;
        group->bytes -= freed;
        group->cache = 0;
        result->cache -= freed;
        if (append_json_id(&result->caches, group->id)) goto memory;
    }
    for (size_t i = 0; i < scan.count && total > quota; ++i) {
        Group *group = &scan.items[i];
        const char *reason = busy_reason(group, &scan, now);
        if (!reason) reason = archive_reason(group);
        if (reason) {
            if (append_skip(&result->skipped, group->id, reason)) goto memory;
            continue;
        }
        uint64_t kept = 0;
        if (dry_run) {
            total -= group->bytes;
        } else {
            char archive_error[512] = "";
            if (archive_group(home, name, group, &scan, &kept, archive_error, sizeof archive_error)) {
                if (append_skip(&result->skipped, group->id, archive_error)) goto memory;
                continue;
            }
            total -= group->bytes > kept ? group->bytes - kept : 0;
            result->cache -= group->cache;
        }
        if (append_json_id(&result->archived, group->id)) goto memory;
    }
    result->after = total;
    free_scan(&scan);
    return 0;
memory:
    disk_error(error, error_size, "cannot allocate disk collection result");
failed:
    free_scan(&scan);
    ananke_dashboard_disk_free(result);
    return -1;
}

uint64_t ananke_dashboard_kv_limit(const AnankeDiskResult *result) {
    uint64_t other = result->after > result->cache ? result->after - result->cache : 0;
    return result->quota > other ? result->quota - other : 1;
}

void ananke_dashboard_disk_free(AnankeDiskResult *result) {
    free(result->caches);
    free(result->archived);
    free(result->skipped);
    memset(result, 0, sizeof *result);
}

int ananke_dashboard_disk_collect_json(const char *home, const char *name,
                                       const char *moirae, const char *moirai,
                                       double quota_gib, char **reply,
                                       char *error, size_t error_size) {
    AnankeDiskResult result;
    if (!isfinite(quota_gib) || quota_gib <= 0 || quota_gib > 1000000) {
        disk_error(error, error_size, "disk quota must be greater than zero and at most 1000000 GiB");
        return -1;
    }
    uint64_t quota = (uint64_t)(quota_gib * 1024.0 * 1024.0 * 1024.0);
    char *json = NULL;
    if (ananke_dashboard_disk_collect(home, name, moirae, moirai, quota, 0, &result,
                                      error, error_size)) return -1;
    int length = snprintf(NULL, 0,
        "{\"quota\":%llu,\"before\":%llu,\"after\":%llu,\"caches\":[%s],"
        "\"archived\":[%s],\"skipped\":{%s},\"over\":%llu}",
        (unsigned long long)result.quota, (unsigned long long)result.before,
        (unsigned long long)result.after, result.caches ? result.caches : "",
        result.archived ? result.archived : "", result.skipped ? result.skipped : "",
        (unsigned long long)(result.after > result.quota ? result.after - result.quota : 0));
    if (length < 0 || !(json = malloc((size_t)length + 1))) {
        disk_error(error, error_size, "cannot allocate disk collection JSON");
        ananke_dashboard_disk_free(&result);
        return -1;
    }
    snprintf(json, (size_t)length + 1,
        "{\"quota\":%llu,\"before\":%llu,\"after\":%llu,\"caches\":[%s],"
        "\"archived\":[%s],\"skipped\":{%s},\"over\":%llu}",
        (unsigned long long)result.quota, (unsigned long long)result.before,
        (unsigned long long)result.after, result.caches ? result.caches : "",
        result.archived ? result.archived : "", result.skipped ? result.skipped : "",
        (unsigned long long)(result.after > result.quota ? result.after - result.quota : 0));
    ananke_dashboard_disk_free(&result);
    *reply = json;
    return 0;
}

int ananke_dashboard_disk_report_json(const char *home, const char *name,
                                      const char *moirae, const char *moirai,
                                      unsigned long long quota, char **reply,
                                      char *error, size_t error_size) {
    Scan scan = {0};
    size_t conversations = 0;
    int archived = 0;
    char archive_directory[PATH_MAX];
    if (scan_installation(&scan, home, name, moirae, moirai)) {
        disk_error(error, error_size, "cannot scan installation disk usage");
        return -1;
    }
    for (size_t i = 0; i < scan.count; ++i)
        if (scan.items[i].conversation) ++conversations;
    snprintf(archive_directory, sizeof archive_directory, "%s/archive/%s", home, name);
    DIR *directory = opendir(archive_directory);
    if (directory) {
        struct dirent *entry;
        while ((entry = readdir(directory))) {
            size_t dlen = strlen(entry->d_name);
            if (dlen > 7 && !strcmp(entry->d_name + dlen - 7, ".tar.gz")) ++archived;
        }
        closedir(directory);
    }
    int length = snprintf(NULL, 0,
        "{\"name\":\"%s\",\"quota_bytes\":%llu,\"total\":%llu,\"caches\":%llu,"
        "\"archives\":%llu,\"conversations\":%lu,\"engine_sessions\":%lu,"
        "\"archived\":%d,\"over\":%llu}",
        name, quota, (unsigned long long)scan.total, (unsigned long long)scan.cache,
        (unsigned long long)scan.archives, (unsigned long)conversations,
        (unsigned long)scan.engine_count, archived,
        (unsigned long long)(quota && scan.total > quota ? scan.total - quota : 0));
    *reply = length >= 0 ? malloc((size_t)length + 1) : NULL;
    if (!*reply) { free_scan(&scan); return -1; }
    snprintf(*reply, (size_t)length + 1,
        "{\"name\":\"%s\",\"quota_bytes\":%llu,\"total\":%llu,\"caches\":%llu,"
        "\"archives\":%llu,\"conversations\":%lu,\"engine_sessions\":%lu,"
        "\"archived\":%d,\"over\":%llu}",
        name, quota, (unsigned long long)scan.total, (unsigned long long)scan.cache,
        (unsigned long long)scan.archives, (unsigned long)conversations,
        (unsigned long)scan.engine_count, archived,
        (unsigned long long)(quota && scan.total > quota ? scan.total - quota : 0));
    free_scan(&scan);
    return 0;
}
