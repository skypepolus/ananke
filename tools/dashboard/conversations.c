#define _POSIX_C_SOURCE 200809L
#define _DARWIN_C_SOURCE
#include "ananke_dashboard.h"
#include "conversations.h"
#include "buf.h"
#include "utf8.h"
#include "json.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdbool.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

#define MAX_RECORD (32u * 1024u * 1024u)
#define MAX_PROMPT (64u * 1024u)

typedef struct {
    char id[17];
    char *record;
    JVal *value;
    double modified;
    int active;
} Conversation;

static void failure(char *error, size_t size, const char *format, ...) {
    va_list arguments;
    if (!error || !size) return;
    va_start(arguments, format);
    vsnprintf(error, size, format, arguments);
    va_end(arguments);
}

int ananke_dashboard_session_id(const char *text, char normalized[17]) {
    if (!text || strlen(text) != 16) return 0;
    for (size_t i = 0; i < 16; ++i) {
        unsigned char c = (unsigned char)text[i];
        if (!isxdigit(c)) return 0;
        normalized[i] = (char)(c >= 'a' && c <= 'f' ? c - 'a' + 'A' : c);
    }
    normalized[16] = '\0';
    return 1;
}

static char *join_path(const char *left, const char *right) {
    size_t a = strlen(left), b = strlen(right);
    char *path = malloc(a + b + 2);
    if (!path) return NULL;
    memcpy(path, left, a);
    path[a] = '/';
    memcpy(path + a + 1, right, b + 1);
    return path;
}

static char *read_private_json(const char *path) {
    int descriptor = open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
    struct stat metadata;
    char *contents = NULL;
    size_t used = 0;
    if (descriptor < 0 || fstat(descriptor, &metadata) || !S_ISREG(metadata.st_mode) ||
        metadata.st_size < 0 || (uint64_t)metadata.st_size > MAX_RECORD) {
        if (descriptor >= 0) close(descriptor);
        return NULL;
    }
    contents = malloc((size_t)metadata.st_size + 1);
    if (!contents) { close(descriptor); return NULL; }
    while (used < (size_t)metadata.st_size) {
        ssize_t count = read(descriptor, contents + used, (size_t)metadata.st_size - used);
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) { free(contents); close(descriptor); return NULL; }
        used += (size_t)count;
    }
    close(descriptor);
    if (!dashboard_utf8((const unsigned char *)contents, used)) { free(contents); return NULL; }
    contents[used] = '\0';
    return contents;
}

static JVal *read_record(const char *path, char **contents, double *modified) {
    struct stat metadata;
    char *text = read_private_json(path);
    JVal *value = text ? json_parse(text, strlen(text)) : NULL;
    const JVal *messages = json_get(value, "messages");
    if (!value || value->type != J_OBJ || !messages || messages->type != J_ARR ||
        stat(path, &metadata)) {
        free(text);
        json_free(value);
        return NULL;
    }
    *contents = text;
    if (modified) {
#ifdef __APPLE__
        *modified = (double)metadata.st_mtimespec.tv_sec +
                    (double)metadata.st_mtimespec.tv_nsec / 1000000000.0;
#else
        *modified = (double)metadata.st_mtim.tv_sec +
                    (double)metadata.st_mtim.tv_nsec / 1000000000.0;
#endif
    }
    return value;
}

static int locked(const char *directory) {
    char *path = join_path(directory, "conversation.lock");
    int descriptor = path ? open(path, O_RDWR | O_NOFOLLOW) : -1;
    free(path);
    if (descriptor < 0) return 0;
    int busy = flock(descriptor, LOCK_EX | LOCK_NB) != 0 && errno == EWOULDBLOCK;
    close(descriptor);
    return busy;
}

static const char *blocker(const JVal *data) {
    const char *status = json_str(json_get(data, "status"));
    if (!status || strcmp(status, "clean")) return "it is not closed (a gateway has it open, or it ended uncleanly)";
    const JVal *pending = json_get(data, "pending");
    if (pending && pending->type == J_BOOL && pending->boolean) return "it has an unfinished turn";
    const JVal *complete = json_get(data, "complete");
    if (complete && complete->type == J_BOOL && !complete->boolean) return "it is a legacy conversation";
    const JVal *replayable = json_get(data, "replayable");
    if (replayable && replayable->type == J_BOOL && !replayable->boolean)
        return "it cannot be replayed, so a new prompt could not reach the model";
    const JVal *messages = json_get(data, "messages");
    for (size_t i = 0; messages && i < messages->count; ++i) {
        const JVal *message = messages->items[i];
        if (!message || message->type != J_OBJ) return "its record is malformed";
        const JVal *events = json_get(message, "tool_events");
        if (events && events->type == J_ARR && events->count) return "it holds tool calls, which a replay cannot reproduce";
        const JVal *controls = json_get(message, "controls");
        if (controls && controls->type == J_ARR) for (size_t j = 0; j < controls->count; ++j) {
            const char *control = json_str(controls->items[j]);
            if (!control) continue;
            if (strcmp(control, "think") && strcmp(control, "/think") &&
                strcmp(control, "<think>") && strcmp(control, "</think>"))
                return "it holds model-specific control tokens, which a replay cannot reproduce";
        }
    }
    return "";
}

static const JVal *last_identity(const JVal *data) {
    const JVal *links = json_get(data, "links");
    if (!links || links->type != J_ARR) return NULL;
    for (size_t i = links->count; i; --i) {
        const JVal *identity = json_get(links->items[i - 1], "identity");
        if (identity && identity->type == J_OBJ) return identity;
    }
    return NULL;
}

static const char *system_prompt(const JVal *data) {
    const JVal *messages = json_get(data, "messages");
    if (messages && messages->count) {
        const JVal *first = messages->items[0];
        const char *role = json_str(json_get(first, "role"));
        const char *content = json_str(json_get(first, "content"));
        if (role && !strcmp(role, "system") && content) return content;
    }
    return "";
}

static int utf8_code(const unsigned char *text, unsigned *code, size_t *width) {
    unsigned char c = text[0];
    if (c < 0x80) { *code = c; *width = 1; return 0; }
    if (c >= 0xc2 && c <= 0xdf) { *code = c & 0x1f; *width = 2; }
    else if (c >= 0xe0 && c <= 0xef) { *code = c & 0x0f; *width = 3; }
    else if (c >= 0xf0 && c <= 0xf4) { *code = c & 7; *width = 4; }
    else return -1;
    for (size_t i = 1; i < *width; ++i) {
        if ((text[i] & 0xc0) != 0x80) return -1;
        *code = (*code << 6) | (text[i] & 0x3f);
    }
    return 0;
}

static int image_marker(const unsigned char *text, const char **replacement, size_t *length) {
    unsigned code;
    size_t width;
    if (utf8_code(text, &code, &width) || code != 0xe002) return 0;
    const unsigned char *cursor = text + width;
    if (!((*cursor >= '0' && *cursor <= '9') || (*cursor >= 'a' && *cursor <= 'f') || *cursor == 'v'))
        return 0;
    *replacement = *cursor == 'v' ? "[video]" : "[picture]";
    for (size_t i = 1; i < 32; ++i) {
        unsigned char c = cursor[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return 0;
    }
    cursor += 32;
    if (utf8_code(cursor, &code, &width) || code != 0xe003) return 0;
    *length = (size_t)(cursor + width - text);
    return 1;
}

static int readable_title(const JVal *data, char *output, size_t size) {
    const char *source = json_str(json_get(data, "title"));
    if (!source || !*source) {
        const JVal *messages = json_get(data, "messages");
        for (size_t i = 0; messages && i < messages->count; ++i) {
            const JVal *message = messages->items[i];
            const char *role = json_str(json_get(message, "role"));
            if (role && !strcmp(role, "user")) {
                source = json_str(json_get(message, "content"));
                if (source && *source) break;
            }
        }
    }
    if (!source) source = "";
    size_t used = 0, characters = 0;
    int space = 0;
    for (const unsigned char *cursor = (const unsigned char *)source;
         *cursor && used + 1 < size && characters < 60;) {
        const char *replacement;
        size_t consumed;
        if (image_marker(cursor, &replacement, &consumed)) {
            if (space && used + 1 < size) {
                output[used++] = ' ';
                ++characters;
                space = 1;
            }
            if (used + strlen(replacement) >= size) break;
            memcpy(output + used, replacement, strlen(replacement));
            used += strlen(replacement);
            characters += strlen(replacement);
            cursor += consumed;
            space = 0;
            continue;
        }
        unsigned code;
        size_t width;
        if (utf8_code(cursor, &code, &width)) break;
        int unprintable = code < 0x20 || (code >= 0x7f && code <= 0x9f) ||
            (code >= 0x200b && code <= 0x200f) || (code >= 0x2028 && code <= 0x202e) ||
            (code >= 0xe000 && code <= 0xf8ff) || (code >= 0xfff9 && code <= 0xfffc);
        if (unprintable) { cursor += width; continue; }
        if (code <= 0x20 || (code >= 0x80 && code <= 0x85)) {
            space = used != 0;
            cursor += width;
            continue;
        }
        if (space && used + 1 < size && characters < 60) {
            output[used++] = ' ';
            ++characters;
            space = 0;
        }
        if (used + width >= size || characters >= 60) break;
        memcpy(output + used, cursor, width);
        used += width;
        ++characters;
        cursor += width;
    }
    output[used] = '\0';
    return 0;
}

static int compare_newest(const void *left, const void *right) {
    const Conversation *a = left, *b = right;
    if (a->modified > b->modified) return -1;
    if (a->modified < b->modified) return 1;
    return strcmp(a->id, b->id);
}

static void free_conversations(Conversation *items, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        free(items[i].record);
        json_free(items[i].value);
    }
    free(items);
}

char *ananke_dashboard_conversations(const char *moirai, size_t limit,
                                    char *error, size_t error_size) {
    char *root = join_path(moirai, "session");
    struct dirent **entries = NULL;
    Conversation *items = NULL;
    size_t count = 0;
    int found = root ? scandir(root, &entries, NULL, alphasort) : -1;
    Buf output = {0};
    if (error && error_size) error[0] = '\0';
    if (found < 0) { free(root); return strdup("[]"); }
    for (int i = 0; i < found; ++i) {
        char id[17], *directory = NULL, *record = NULL;
        struct stat metadata;
        if (!ananke_dashboard_session_id(entries[i]->d_name, id) ||
            !(directory = join_path(root, entries[i]->d_name)) ||
            lstat(directory, &metadata) || !S_ISDIR(metadata.st_mode) ||
            !(record = join_path(directory, "conversation.json"))) {
            free(directory); free(record); free(entries[i]); continue;
        }
        char *contents = NULL;
        double modified;
        JVal *value = read_record(record, &contents, &modified);
        free(record);
        if (value) {
            Conversation *grown = realloc(items, (count + 1) * sizeof *items);
            if (!grown) { json_free(value); free(contents); free(directory); goto memory; }
            items = grown;
            memset(&items[count], 0, sizeof items[count]);
            memcpy(items[count].id, id, 17);
            items[count].record = contents;
            items[count].value = value;
            items[count].modified = modified;
            items[count].active = locked(directory);
            ++count;
        } else free(contents);
        free(directory);
        free(entries[i]);
    }
    free(entries);
    qsort(items, count, sizeof *items, compare_newest);
    buf_puts(&output, "[");
    size_t shown = limit && count > limit ? limit : count;
    for (size_t i = 0; i < shown; ++i) {
        char title[241], id_json[64], system_text[481];
        const char *system = system_prompt(items[i].value);
        const char *reason = items[i].active ? "a gateway has it open" : blocker(items[i].value);
        const JVal *identity = last_identity(items[i].value);
        const char *model = json_str(json_get(identity, "model"));
        readable_title(items[i].value, title, sizeof title);
        snprintf(id_json, sizeof id_json, "%.16s", items[i].id);
        size_t system_length = 0, chars = 0;
        for (const unsigned char *cursor = (const unsigned char *)system; *cursor && chars < 120;) {
            unsigned code;
            size_t width;
            if (utf8_code(cursor, &code, &width) || system_length + width >= sizeof system_text) break;
            memcpy(system_text + system_length, cursor, width);
            system_length += width;
            ++chars;
            cursor += width;
        }
        system_text[system_length] = '\0';
        if (i) buf_puts(&output, ",");
        buf_puts(&output, "{\"id\":");
        json_put_string(&output, id_json, strlen(id_json));
        buf_puts(&output, ",\"title\":");
        json_put_string(&output, title, strlen(title));
        buf_puts(&output, ",\"modified\":");
        char number[64];
        snprintf(number, sizeof number, "%.9f", items[i].modified);
        buf_puts(&output, number);
        buf_puts(&output, ",\"model\":");
        json_put_string(&output, model ? model : "", strlen(model ? model : ""));
        buf_puts(&output, ",\"messages\":");
        snprintf(number, sizeof number, "%lu", (unsigned long)json_get(items[i].value, "messages")->count);
        buf_puts(&output, number);
        buf_puts(&output, ",\"active\":");
        buf_puts(&output, items[i].active ? "true" : "false");
        buf_puts(&output, ",\"system\":");
        json_put_string(&output, system_text, strlen(system_text));
        buf_puts(&output, ",\"editable\":");
        buf_puts(&output, *reason ? "false" : "true");
        buf_puts(&output, ",\"reason\":");
        json_put_string(&output, reason, strlen(reason));
        buf_puts(&output, "}");
    }
    buf_puts(&output, "]");
    free_conversations(items, count);
    free(root);
    return output.p;
memory:
    free(root);
    failure(error, error_size, "cannot allocate conversation list");
    for (int i = 0; i < found; ++i) if (entries[i]) free(entries[i]);
    free(entries);
    free_conversations(items, count);
    buf_free(&output);
    return NULL;
}

char *ananke_dashboard_session_prompt(const char *moirai, const char *id,
                                     char *error, size_t error_size) {
    char normalized[17], *root = join_path(moirai, "session"), *directory = NULL, *record = NULL, *contents = NULL;
    if (!ananke_dashboard_session_id(id, normalized)) {
        failure(error, error_size, "a conversation ID is 16 hexadecimal digits");
        free(root);
        return NULL;
    }
    directory = root ? join_path(root, normalized) : NULL;
    record = directory ? join_path(directory, "conversation.json") : NULL;
    JVal *value = record ? read_record(record, &contents, NULL) : NULL;
    if (!value) failure(error, error_size, "no conversation %s", normalized);
    char *result = value ? strdup(system_prompt(value)) : NULL;
    json_free(value);
    free(contents);
    free(record);
    free(directory);
    free(root);
    return result;
}

static int private_lock(const char *path, int operation, int *descriptor) {
    struct stat metadata;
    *descriptor = open(path, O_RDWR | O_CREAT | O_NOFOLLOW, 0600);
    if (*descriptor < 0 || fstat(*descriptor, &metadata) ||
        !S_ISREG(metadata.st_mode) || metadata.st_uid != getuid() ||
        (metadata.st_mode & 077)) return -1;
    if (flock(*descriptor, operation | LOCK_NB)) return -1;
    return 0;
}

static int save_record(const char *directory, const char *json) {
    char *target = join_path(directory, "conversation.json");
    int descriptor, directory_descriptor;
    if (!target) return -1;
    char *template = join_path(directory, ".conversation-XXXXXX");
    descriptor = template ? mkstemp(template) : -1;
    if (descriptor < 0 || fchmod(descriptor, 0600)) {
        if (descriptor >= 0) close(descriptor);
        if (template) unlink(template);
        free(target); free(template);
        return -1;
    }
    size_t used = 0, total = strlen(json);
    while (used < total) {
        ssize_t count = write(descriptor, json + used, total - used);
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) { close(descriptor); unlink(template); free(target); free(template); return -1; }
        used += (size_t)count;
    }
    if (fsync(descriptor) || close(descriptor) || rename(template, target)) {
        unlink(template); free(target); free(template); return -1;
    }
    free(template);
    directory_descriptor = open(directory, O_RDONLY);
    int result = directory_descriptor < 0 || fsync(directory_descriptor);
    if (directory_descriptor >= 0) close(directory_descriptor);
    free(target);
    return result ? -1 : 0;
}

static JVal *system_message(const char *text) {
    Buf json = {0};
    buf_puts(&json, "{\"role\":\"system\",\"content\":");
    json_put_string(&json, text, strlen(text));
    buf_puts(&json, "}");
    JVal *message = json_parse(json.p, json.n);
    buf_free(&json);
    return message;
}

int ananke_dashboard_session_prompt_set(const char *moirai, const char *id,
                                        const char *text, char *error,
                                        size_t error_size) {
    char normalized[17], *root = NULL, *directory = NULL, *record = NULL, *contents = NULL;
    char *maintenance = NULL, *conversation_lock = NULL, *updated = NULL;
    int root_descriptor = -1, conversation_descriptor = -1;
    JVal *value = NULL;
    if (strlen(text) > MAX_PROMPT || !dashboard_utf8((const unsigned char *)text, strlen(text))) {
        failure(error, error_size, "a system prompt is valid UTF-8 and at most 65536 bytes");
        return -1;
    }
    if (!ananke_dashboard_session_id(id, normalized)) {
        failure(error, error_size, "a conversation ID is 16 hexadecimal digits");
        return -1;
    }
    root = join_path(moirai, "session");
    directory = root ? join_path(root, normalized) : NULL;
    record = directory ? join_path(directory, "conversation.json") : NULL;
    maintenance = root ? join_path(root, ".maintenance.lock") : NULL;
    conversation_lock = directory ? join_path(directory, "conversation.lock") : NULL;
    if (!maintenance || !conversation_lock ||
        private_lock(maintenance, LOCK_SH, &root_descriptor) ||
        private_lock(conversation_lock, LOCK_EX, &conversation_descriptor)) {
        failure(error, error_size, "a gateway or maintenance run has the conversation open");
        goto failed;
    }
    value = record ? read_record(record, &contents, NULL) : NULL;
    if (!value) {
        failure(error, error_size, "no conversation %s", normalized);
        goto failed;
    }
    const char *reason = blocker(value);
    if (*reason) {
        failure(error, error_size, "conversation %s cannot be edited: %s", normalized, reason);
        goto failed;
    }
    const char *system = system_prompt(value);
    char *trimmed = strdup(text);
    if (!trimmed) goto memory;
    char *cursor = trimmed + strlen(trimmed);
    while (cursor > trimmed && strchr(" \t\r\n", cursor[-1])) *--cursor = '\0';
    int remove = !*trimmed;
    free(trimmed);
    if (remove && !*system) {
        failure(error, error_size, "system prompt unchanged");
        goto unchanged;
    }
    if (!remove && !strcmp(system, text)) {
        failure(error, error_size, "system prompt unchanged");
        goto unchanged;
    }
    JVal *messages = (JVal *)json_get(value, "messages");
    const char *first_role = messages->count ? json_str(json_get(messages->items[0], "role")) : NULL;
    int has = first_role && !strcmp(first_role, "system");
    if (remove) {
        if (has) {
            json_free(messages->items[0]);
            memmove(messages->items, messages->items + 1, (messages->count - 1) * sizeof *messages->items);
            --messages->count;
        }
    } else if (has) {
        JVal *replacement = system_message(text);
        if (!replacement) goto memory;
        json_free(messages->items[0]);
        messages->items[0] = replacement;
    } else {
        JVal *message = system_message(text);
        if (!message) goto memory;
        JVal **grown = realloc(messages->items, (messages->count + 1) * sizeof *grown);
        if (!grown) { json_free(message); goto memory; }
        messages->items = grown;
        memmove(messages->items + 1, messages->items, messages->count * sizeof *messages->items);
        messages->items[0] = message;
        ++messages->count;
    }
    JVal *links = (JVal *)json_get(value, "links");
    if (links && links->type == J_ARR) for (size_t i = 0; i < links->count; ++i) {
        JVal *link = links->items[i];
        if (!link || link->type != J_OBJ) continue;
        for (size_t j = 0; j < link->count; ++j)
            if (!strcmp(link->keys[j], "revision") || !strcmp(link->keys[j], "digest"))
                link->items[j]->type = J_NULL;
    }
    Buf serialized = {0};
    json_put_canonical(&serialized, value);
    updated = serialized.p;
    if (!updated || save_record(directory, updated)) {
        buf_free(&serialized);
        failure(error, error_size, "cannot save conversation %s: %s", normalized,
                errno ? strerror(errno) : "write failed");
        goto failed;
    }
    buf_free(&serialized);
    json_free(value);
    free(contents);
    free(record);
    free(directory);
    free(root);
    free(maintenance);
    free(conversation_lock);
    if (root_descriptor >= 0) close(root_descriptor);
    if (conversation_descriptor >= 0) close(conversation_descriptor);
    return 1;
memory:
    failure(error, error_size, "cannot allocate conversation update");
failed:
    json_free(value);
    free(contents);
    free(record);
    free(directory);
    free(root);
    free(maintenance);
    free(conversation_lock);
    if (root_descriptor >= 0) close(root_descriptor);
    if (conversation_descriptor >= 0) close(conversation_descriptor);
    return -1;
unchanged:
    json_free(value);
    free(contents);
    free(record);
    free(directory);
    free(root);
    free(maintenance);
    free(conversation_lock);
    if (root_descriptor >= 0) close(root_descriptor);
    if (conversation_descriptor >= 0) close(conversation_descriptor);
    return 0;
}
