#define _POSIX_C_SOURCE 200809L
#define _DARWIN_C_SOURCE
#include "ananke_dashboard.h"
#include "json.h"
#include "utf8.h"

#include <ctype.h>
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

static char *registry_string(char *text) {
    char quote = *text;
    if (quote != '"' && quote != '\'') return NULL;
    char *end = text + 1;
    while (*end && *end != quote) {
        if (quote == '"' && *end == '\\' && end[1]) {
            if (end[1] == '/') return NULL;
            if (end[1] == 'u' && strlen(end + 2) >= 4 &&
                (end[2] == 'd' || end[2] == 'D') &&
                ((end[3] >= '8' && end[3] <= '9') ||
                 (end[3] >= 'a' && end[3] <= 'f') ||
                 (end[3] >= 'A' && end[3] <= 'F'))) return NULL;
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
    JVal *value = json_parse(text, (size_t)(end - text + 1));
    if (!value || value->type != J_STR || strlen(value->str) != value->len) {
        json_free(value);
        return NULL;
    }
    char *result = strdup(value->str);
    json_free(value);
    return result;
}

char *ananke_dashboard_sandbox_root(const char *home, const char *name, int *attached,
                                    char *error, size_t error_size) {
    char file[PATH_MAX];
    char *root = NULL, *registered_name = NULL, *contents = NULL;
    int fd = -1, state = 1, seen_path = 0, seen_name = 0, seen_attached = 0;
    int seen_created = 0, seen_cloned = 0;
    size_t used = 0;
    if (error && error_size) error[0] = '\0';
    if (!home || !*home || !valid_name(name) || !attached) {
        registry_error(error, error_size, "valid sandbox name, registry home and attached output are required");
        return NULL;
    }
    int n = snprintf(file, sizeof file, "%s/%s.toml", home, name);
    if (n < 0 || (size_t)n >= sizeof file) {
        registry_error(error, error_size, "sandbox registration path is too long");
        return NULL;
    }
    fd = open(file, O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) {
        if (error && error_size)
            snprintf(error, error_size, "cannot read registration for %s: %s", name, strerror(errno));
        return NULL;
    }
    struct stat st;
    if (fstat(fd, &st) || !S_ISREG(st.st_mode)) {
        registry_error(error, error_size, "sandbox registration is not a readable regular file");
        goto failed;
    }
    contents = malloc(REGISTRY_LIMIT + 2);
    if (!contents) {
        registry_error(error, error_size, "cannot allocate sandbox registration");
        goto failed;
    }
    while (used < REGISTRY_LIMIT + 1) {
        ssize_t got = read(fd, contents + used, REGISTRY_LIMIT + 1 - used);
        if (got < 0 && errno == EINTR) continue;
        if (got < 0) {
            if (error && error_size) snprintf(error, error_size, "cannot read registration: %s", strerror(errno));
            goto failed;
        }
        if (!got) break;
        used += (size_t)got;
    }
    if (used > REGISTRY_LIMIT || !dashboard_utf8((const unsigned char *)contents, used)) {
        registry_error(error, error_size, "invalid or oversized sandbox registration");
        goto failed;
    }
    contents[used] = '\0';
    char *save = NULL;
    for (char *line = strtok_r(contents, "\n", &save); line; line = strtok_r(NULL, "\n", &save)) {
        char *key = trim(line);
        if (!*key || *key == '#') continue;
        char *equals = strchr(key, '=');
        if (!equals || *key == '[') {
            registry_error(error, error_size, "unsupported sandbox registration format");
            goto failed;
        }
        *equals++ = '\0';
        key = trim(key);
        if (*key == '"' && strlen(key) >= 2 && key[strlen(key) - 1] == '"') {
            key[strlen(key) - 1] = '\0';
            ++key;
        }
        char *value = trim(equals);
        if (!strcmp(key, "path")) {
            if (seen_path++ || !(root = registry_string(value))) goto malformed;
        } else if (!strcmp(key, "name")) {
            if (seen_name++ || !(registered_name = registry_string(value))) goto malformed;
        } else if (!strcmp(key, "attached")) {
            if (seen_attached++) goto malformed;
            char *comment = strchr(value, '#');
            if (comment) *comment = '\0';
            value = trim(value);
            if (!strcmp(value, "true")) state = 1;
            else if (!strcmp(value, "false")) state = 0;
            else goto malformed;
        } else if (!strcmp(key, "created") || !strcmp(key, "cloned_from")) {
            int *seen = !strcmp(key, "created") ? &seen_created : &seen_cloned;
            if ((*seen)++) goto malformed;
            char *ignored = registry_string(value);
            if (!ignored) goto malformed;
            free(ignored);
        } else {
            registry_error(error, error_size, "unsupported sandbox registration field");
            goto failed;
        }
    }
    if (!root || root[0] != '/' || (registered_name && strcmp(name, registered_name))) goto malformed;
    *attached = state;
    free(registered_name);
    free(contents);
    close(fd);
    return root;
malformed:
    registry_error(error, error_size, "invalid sandbox registration");
failed:
    free(registered_name);
    free(root);
    free(contents);
    if (fd >= 0) close(fd);
    return NULL;
}
