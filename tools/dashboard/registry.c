#define _POSIX_C_SOURCE 200809L
#define _DARWIN_C_SOURCE
#include "ananke_dashboard.h"
#include "json.h"
#include "utf8.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

#define REGISTRY_LIMIT 65536

static void registry_error(char *error, size_t size, const char *message) {
    if (error && size) snprintf(error, size, "%s", message);
}

static char *trim(char *text) {
    while (*text == ' ' || *text == '\t' || *text == '\r') ++text;
    char *end = text + strlen(text);
    while (end > text && (end[-1] == ' ' || end[-1] == '\t' || end[-1] == '\r')) *--end = '\0';
    return text;
}

static int valid_name(const char *name) {
    if (!name || !*name || strlen(name) > 64 || !strcasecmp(name, "default")) return 0;
    for (size_t i = 0; name[i]; ++i) {
        unsigned char c = (unsigned char)name[i];
        int alnum = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
        if (!alnum && (!i || (c != '.' && c != '_' && c != '-'))) return 0;
    }
    return 1;
}

static int registry_utf8(char *out, unsigned code, size_t *used) {
    if (!code || code > 0x10ffff || (code >= 0xd800 && code <= 0xdfff)) return -1;
    if (code < 0x80) out[(*used)++] = (char)code;
    else if (code < 0x800) {
        out[(*used)++] = (char)(0xc0 | (code >> 6));
        out[(*used)++] = (char)(0x80 | (code & 0x3f));
    } else if (code < 0x10000) {
        out[(*used)++] = (char)(0xe0 | (code >> 12));
        out[(*used)++] = (char)(0x80 | ((code >> 6) & 0x3f));
        out[(*used)++] = (char)(0x80 | (code & 0x3f));
    } else {
        out[(*used)++] = (char)(0xf0 | (code >> 18));
        out[(*used)++] = (char)(0x80 | ((code >> 12) & 0x3f));
        out[(*used)++] = (char)(0x80 | ((code >> 6) & 0x3f));
        out[(*used)++] = (char)(0x80 | (code & 0x3f));
    }
    return 0;
}

static char *registry_string(char *text) {
    char quote = *text;
    if (quote != '"' && quote != '\'') return NULL;
    char *end = text + 1;
    while (*end && *end != quote) {
        if (quote == '"' && *end == '\\' && end[1]) {
            if (end[1] == '/') return NULL;
            ++end;
        }
        ++end;
    }
    if (*end != quote) return NULL;
    char *tail = trim(end + 1);
    if (*tail && *tail != '#') return NULL;
    if (quote == '\'') {
        *end = '\0';
        return strdup(text + 1);
    }
    size_t capacity = (size_t)(end - text) + 1, used = 0;
    char *result = malloc(capacity);
    if (!result) return NULL;
    for (char *cursor = text + 1; cursor < end; ++cursor) {
        if (*cursor != '\\') {
            result[used++] = *cursor;
            continue;
        }
        char escape = *++cursor;
        switch (escape) {
            case '\\': case '"': result[used++] = escape; break;
            case 'n': result[used++] = '\n'; break;
            case 't': result[used++] = '\t'; break;
            case 'r': result[used++] = '\r'; break;
            case 'b': result[used++] = '\b'; break;
            case 'f': result[used++] = '\f'; break;
            case 'u':
            case 'U': {
                size_t digits = escape == 'u' ? 4 : 8;
                unsigned code = 0;
                if ((size_t)(end - cursor) <= digits) { free(result); return NULL; }
                for (size_t i = 0; i < digits; ++i) {
                    unsigned char c = (unsigned char)cursor[1 + i];
                    if (!isxdigit(c)) { free(result); return NULL; }
                    code = code * 16 + (c <= '9' ? c - '0' :
                                       c <= 'F' ? c - 'A' + 10 : c - 'a' + 10);
                }
                cursor += digits;
                if (registry_utf8(result, code, &used)) { free(result); return NULL; }
                break;
            }
            default:
                free(result);
                return NULL;
        }
    }
    result[used] = '\0';
    return result;
}

static char *read_registration(const char *path) {
    int fd = open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
    struct stat metadata;
    char *contents = NULL;
    size_t used = 0;
    if (fd < 0 || fstat(fd, &metadata) || !S_ISREG(metadata.st_mode) ||
        metadata.st_size < 0 || metadata.st_size > REGISTRY_LIMIT) {
        if (fd >= 0) close(fd);
        return NULL;
    }
    contents = malloc((size_t)metadata.st_size + 1);
    if (!contents) { close(fd); return NULL; }
    while (used < (size_t)metadata.st_size) {
        ssize_t count = read(fd, contents + used, (size_t)metadata.st_size - used);
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) { free(contents); close(fd); return NULL; }
        used += (size_t)count;
    }
    close(fd);
    if (!dashboard_utf8((const unsigned char *)contents, used)) { free(contents); return NULL; }
    contents[used] = '\0';
    return contents;
}

static char *parse_key(char *text) {
    char *key = trim(text);
    if (*key == '"' && strlen(key) >= 2 && key[strlen(key) - 1] == '"') {
        key[strlen(key) - 1] = '\0';
        return key + 1;
    }
    for (char *cursor = key; *cursor; ++cursor)
        if (!isalnum((unsigned char)*cursor) && *cursor != '_' && *cursor != '-') return NULL;
    return key;
}

static int truthy(char *value) {
    value = trim(value);
    char *comment = strchr(value, '#');
    if (comment) *comment = '\0';
    value = trim(value);
    if (!strcmp(value, "false")) return 0;
    if (!strcmp(value, "true")) return 1;
    if (*value == '"' || *value == '\'') return 1;
    return strcmp(value, "") != 0 && strcmp(value, "0") != 0 && strcmp(value, "0.0") != 0;
}

static char *parse_root_value(char *value) {
    char *text = trim(value);
    if (*text == '"' || *text == '\'') return registry_string(text);
    char *comment = strchr(text, '#');
    if (comment) *comment = '\0';
    return strdup(trim(text));
}

static const char *valid_value(const char *text, const char *end) {
    while (text < end && (*text == ' ' || *text == '\t')) ++text;
    if (text >= end) return NULL;
    if (*text == '"' || *text == '\'') {
        char quote = *text++;
        int closed = 0;
        while (text < end) {
            if (*text == '\\' && quote == '"') {
                if (++text >= end) return NULL;
                if (*text != '\\' && *text != '"' && *text != 'n' && *text != 't' &&
                    *text != 'r' && *text != 'b' && *text != 'f' && *text != 'u' &&
                    *text != 'U') return NULL;
                if ((*text == 'u' && end - text < 5) || (*text == 'U' && end - text < 9)) return NULL;
                if (*text == 'u' || *text == 'U') {
                    size_t digits = *text == 'u' ? 4 : 8;
                    for (size_t i = 1; i <= digits; ++i)
                        if (!isxdigit((unsigned char)text[i])) return NULL;
                    text += digits;
                }
            } else if (*text == quote) {
                ++text;
                closed = 1;
                break;
            }
            ++text;
        }
        if (!closed) return NULL;
    } else if (*text == '[') {
        ++text;
        while (text < end && (*text == ' ' || *text == '\t')) ++text;
        if (text < end && *text == ']') ++text;
        else for (;;) {
            const char *next = valid_value(text, end);
            if (!next) return NULL;
            text = next;
            while (text < end && (*text == ' ' || *text == '\t')) ++text;
            if (text < end && *text == ']') { ++text; break; }
            if (text >= end || *text++ != ',') return NULL;
        }
    } else {
        char word[128], normalized[128];
        size_t used = 0;
        while (text < end && !isspace((unsigned char)*text) && *text != ',' && *text != ']' &&
               *text != '#') word[used++] = *text++;
        if (!used || used >= sizeof word) return NULL;
        word[used] = '\0';
        if (strcmp(word, "true") && strcmp(word, "false")) {
            char *tail = NULL;
            size_t normalized_length = 0;
            for (size_t i = 0; i < used; ++i)
                if (word[i] != '_') normalized[normalized_length++] = word[i];
            normalized[normalized_length] = '\0';
            (void)strtoll(normalized, &tail,
                          normalized[0] == '0' && normalized[1] ? 0 : 10);
            if (!tail || *tail) {
                (void)strtod(normalized, &tail);
                if (!tail || *tail) return NULL;
            }
        }
    }
    while (text < end && (*text == ' ' || *text == '\t')) ++text;
    return text;
}

static int valid_line_value(char *value) {
    char *comment = NULL;
    int quote = 0;
    for (char *cursor = value; *cursor; ++cursor) {
        if (*cursor == '\\' && quote == '"') ++cursor;
        else if (*cursor == '"' || *cursor == '\'') quote ^= 1;
        else if (*cursor == '#' && !quote) { comment = cursor; break; }
    }
    const char *end = comment ? comment : value + strlen(value);
    const char *parsed = valid_value(value, end);
    return parsed == end;
}

static int parse_registration(const char *path, const char *stem, AnankeDashboardSandbox *sandbox) {
    char *contents = read_registration(path), *cursor, *next;
    int in_table = 0;
    if (!contents) return -1;
    memset(sandbox, 0, sizeof *sandbox);
    sandbox->attached = 1;
    sandbox->name = strdup(stem);
    sandbox->path = strdup("");
    sandbox->created = strdup("");
    sandbox->cloned_from = strdup("");
    if (!sandbox->name || !sandbox->path || !sandbox->created || !sandbox->cloned_from) goto failed;
    for (cursor = contents; cursor && *cursor; cursor = next) {
        next = strchr(cursor, '\n');
        if (next) *next++ = '\0';
        char *line = trim(cursor);
        if (!*line || *line == '#') continue;
        if (*line == '[') {
            in_table = 1;
            char *close = strrchr(line, ']');
            if (!close || close[1] != '\0' || close != line + strlen(line) - 1 ||
                !line[1] || line[1] == '[') goto failed;
            continue;
        }
        char *equals = strchr(line, '=');
        if (!equals) goto failed;
        *equals++ = '\0';
        char *key = parse_key(line);
        char *value = trim(equals);
        if (!key || !*value || !valid_line_value(value)) goto failed;
        if (in_table) {
            if (*value == '"' || *value == '\'') {
                char *ignored = registry_string(value);
                if (!ignored) goto failed;
                free(ignored);
            }
            continue;
        }
        if (!strcmp(key, "name") || !strcmp(key, "path") || !strcmp(key, "created") ||
            !strcmp(key, "cloned_from")) {
            char *parsed = parse_root_value(value);
            char **target = !strcmp(key, "name") ? &sandbox->name :
                            !strcmp(key, "path") ? &sandbox->path :
                            !strcmp(key, "created") ? &sandbox->created : &sandbox->cloned_from;
            if (!parsed) goto failed;
            free(*target);
            *target = parsed;
        } else if (!strcmp(key, "attached")) {
            sandbox->attached = truthy(value);
        } else {
            if (*value == '"' || *value == '\'') {
                char *ignored = registry_string(value);
                if (!ignored) goto failed;
                free(ignored);
            }
        }
    }
    if (!*sandbox->name) {
        free(sandbox->name);
        sandbox->name = strdup(stem);
        if (!sandbox->name) goto failed;
    }
    free(contents);
    return 0;
failed:
    free(contents);
    free(sandbox->name);
    free(sandbox->path);
    free(sandbox->created);
    free(sandbox->cloned_from);
    memset(sandbox, 0, sizeof *sandbox);
    return -1;
}

void ananke_dashboard_sandboxes_free(AnankeDashboardSandbox *sandboxes, size_t count) {
    if (!sandboxes) return;
    for (size_t i = 0; i < count; ++i) {
        free(sandboxes[i].name);
        free(sandboxes[i].path);
        free(sandboxes[i].created);
        free(sandboxes[i].cloned_from);
    }
    free(sandboxes);
}

int ananke_dashboard_sandboxes(const char *home, AnankeDashboardSandbox **sandboxes,
                               size_t *count, char *error, size_t error_size) {
    struct dirent **entries = NULL;
    int found, capacity = 0;
    if (error && error_size) error[0] = '\0';
    *sandboxes = NULL;
    *count = 0;
    if (!home || !*home) {
        registry_error(error, error_size, "a registry home is required");
        return -1;
    }
    found = scandir(home, &entries, NULL, alphasort);
    if (found < 0) {
        if (errno == ENOENT) return 0;
        if (error && error_size) snprintf(error, error_size, "cannot scan sandbox registry: %s", strerror(errno));
        return -1;
    }
    int i;
    for (i = 0; i < found; ++i) {
        const char *filename = entries[i]->d_name;
        size_t length = strlen(filename);
        if (length <= 5 || strcmp(filename + length - 5, ".toml")) goto next;
        char path[PATH_MAX], stem[128];
        int n = snprintf(path, sizeof path, "%s/%s", home, filename);
        size_t stem_length = length - 5;
        if (n < 0 || (size_t)n >= sizeof path || stem_length >= sizeof stem) goto next;
        memcpy(stem, filename, stem_length);
        stem[stem_length] = '\0';
        AnankeDashboardSandbox item;
        if (parse_registration(path, stem, &item)) goto next;
        int duplicate = 0;
        for (size_t j = 0; j < *count; ++j)
            if (!strcmp((*sandboxes)[j].name, item.name)) duplicate = 1;
        if (duplicate) {
            free(item.name);
            free(item.path);
            free(item.created);
            free(item.cloned_from);
            goto next;
        }
        if ((size_t)capacity == *count) {
            size_t next_capacity = capacity ? (size_t)capacity * 2 : 8;
            AnankeDashboardSandbox *grown = realloc(*sandboxes, next_capacity * sizeof **sandboxes);
            if (!grown) {
                free(item.name);
                free(item.path);
                free(item.created);
                free(item.cloned_from);
                goto failed;
            }
            *sandboxes = grown;
            capacity = (int)next_capacity;
        }
        (*sandboxes)[(*count)++] = item;
next:
        free(entries[i]);
    }
    free(entries);
    return 0;
failed:
    for (++i; i < found; ++i) free(entries[i]);
    free(entries);
    ananke_dashboard_sandboxes_free(*sandboxes, *count);
    *sandboxes = NULL;
    *count = 0;
    registry_error(error, error_size, "cannot allocate sandbox registry");
    return -1;
}

char *ananke_dashboard_sandbox_root(const char *home, const char *name, int *attached,
                                    char *error, size_t error_size) {
    AnankeDashboardSandbox *sandboxes = NULL;
    size_t count = 0;
    char *root = NULL;
    if (!home || !*home || !valid_name(name) || !attached) {
        registry_error(error, error_size, "valid sandbox name, registry home and attached output are required");
        return NULL;
    }
    if (ananke_dashboard_sandboxes(home, &sandboxes, &count, error, error_size)) return NULL;
    for (size_t i = 0; i < count; ++i) {
        if (strcmp(sandboxes[i].name, name)) continue;
        if (sandboxes[i].path[0] != '/') {
            if (error && error_size) snprintf(error, error_size, "sandbox %s has a non-absolute path", name);
            break;
        }
        root = strdup(sandboxes[i].path);
        *attached = sandboxes[i].attached;
        break;
    }
    if (!root && (!error || !*error)) {
        if (error && error_size) snprintf(error, error_size, "no sandbox named %s is registered", name);
    }
    ananke_dashboard_sandboxes_free(sandboxes, count);
    return root;
}
