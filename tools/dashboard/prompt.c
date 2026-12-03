#define _POSIX_C_SOURCE 200809L
#define _DARWIN_C_SOURCE
#include "ananke_dashboard.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

#define PROMPT_LIMIT 65536

static void prompt_error(char *error, size_t size, const char *message) {
    if (error && size) snprintf(error, size, "%s", message);
}

static int prompt_system_error(char *error, size_t size, const char *what) {
    if (error && size) snprintf(error, size, "%s: %s", what, strerror(errno));
    return -1;
}

static int prompt_name_valid(const char *name) {
    size_t length;
    if (!name || !(length = strlen(name)) || length > 64) return 0;
    for (size_t i = 0; i < length; ++i) {
        unsigned char c = (unsigned char)name[i];
        int alnum = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
        if (!alnum && (!i || (c != '_' && c != '-' && c != '.'))) return 0;
    }
    return 1;
}

static int prompt_paths(const char *home, const char *name, char *directory, char *path,
                        char *error, size_t size) {
    int a, b;
    char cwd[PATH_MAX];
    if (!home || !*home || !prompt_name_valid(name)) {
        prompt_error(error, size, "an Ananke home and valid installation name are required");
        return -1;
    }
    if (home[0] == '/') a = snprintf(directory, PATH_MAX, "%s/settings", home);
    else {
        if (!getcwd(cwd, sizeof cwd)) return prompt_system_error(error, size, "cannot resolve Ananke home");
        a = snprintf(directory, PATH_MAX, "%s/%s/settings", cwd, home);
    }
    b = snprintf(path, PATH_MAX, "%s/%s.system.txt", directory, name);
    if (a < 0 || a >= PATH_MAX || b < 0 || b >= PATH_MAX) {
        prompt_error(error, size, "prompt path is too long");
        return -1;
    }
    return 0;
}

static int prompt_utf8(const unsigned char *text, size_t length) {
    for (size_t i = 0; i < length;) {
        unsigned char c = text[i++];
        if (!c) return 0;
        if (c < 0x80) continue;
        unsigned code, minimum;
        size_t remaining;
        if (c >= 0xc2 && c <= 0xdf) { code = c & 0x1f; remaining = 1; minimum = 0x80; }
        else if (c >= 0xe0 && c <= 0xef) { code = c & 0x0f; remaining = 2; minimum = 0x800; }
        else if (c >= 0xf0 && c <= 0xf4) { code = c & 0x07; remaining = 3; minimum = 0x10000; }
        else return 0;
        if (remaining > length - i) return 0;
        while (remaining--) {
            unsigned char next = text[i++];
            if ((next & 0xc0) != 0x80) return 0;
            code = (code << 6) | (next & 0x3f);
        }
        if (code < minimum || code > 0x10ffff || (code >= 0xd800 && code <= 0xdfff)) return 0;
    }
    return 1;
}

char *ananke_dashboard_prompt_get(const char *home, const char *name,
                                  char *error, size_t error_size) {
    char directory[PATH_MAX], path[PATH_MAX];
    char *text = NULL;
    int fd;
    size_t used = 0;
    if (error && error_size) error[0] = '\0';
    if (prompt_paths(home, name, directory, path, error, error_size)) return NULL;
    fd = open(path, O_RDONLY | O_NOFOLLOW);
    if (fd < 0) {
        if (errno == ENOENT) {
            text = strdup("");
            if (!text) prompt_system_error(error, error_size, "cannot allocate prompt");
            return text;
        }
        prompt_system_error(error, error_size, "cannot read system prompt");
        return NULL;
    }
    struct stat st;
    if (fstat(fd, &st)) {
        prompt_system_error(error, error_size, "cannot read system prompt");
        goto failed;
    }
    if (!S_ISREG(st.st_mode)) {
        prompt_error(error, error_size, "system prompt is not a regular file");
        goto failed;
    }
    text = malloc(PROMPT_LIMIT + 2);
    if (!text) {
        prompt_system_error(error, error_size, "cannot allocate prompt");
        goto failed;
    }
    while (used < PROMPT_LIMIT + 1) {
        ssize_t n = read(fd, text + used, PROMPT_LIMIT + 1 - used);
        if (n < 0 && errno == EINTR) continue;
        if (n < 0) {
            prompt_system_error(error, error_size, "cannot read system prompt");
            goto failed;
        }
        if (!n) break;
        used += (size_t)n;
    }
    if (used > PROMPT_LIMIT || !prompt_utf8((const unsigned char *)text, used)) {
        prompt_error(error, error_size, "system prompt must be valid UTF-8 and at most 65536 bytes");
        goto failed;
    }
    text[used] = '\0';
    if (close(fd)) {
        prompt_system_error(error, error_size, "cannot close system prompt");
        free(text);
        return NULL;
    }
    return text;
failed:
    close(fd);
    free(text);
    return NULL;
}

static int prompt_mkdir(const char *path, char *error, size_t size) {
    struct stat st;
    char copy[PATH_MAX];
    if (strlen(path) >= sizeof copy) {
        prompt_error(error, size, "settings directory path is too long");
        return -1;
    }
    strcpy(copy, path);
    for (char *cursor = copy + 1;; ++cursor) {
        if (*cursor != '/' && *cursor != '\0') continue;
        char separator = *cursor;
        *cursor = '\0';
        if (mkdir(copy, 0700) && (errno != EEXIST || stat(copy, &st) || !S_ISDIR(st.st_mode))) {
            if (errno == EEXIST) errno = ENOTDIR;
            return prompt_system_error(error, size, "cannot create settings directory");
        }
        *cursor = separator;
        if (!separator) break;
    }
    return 0;
}

int ananke_dashboard_prompt_set(const char *home, const char *name, const char *text,
                                char *error, size_t error_size) {
    char directory[PATH_MAX], path[PATH_MAX], temporary[PATH_MAX];
    size_t length, offset = 0;
    int fd = -1, result = -1, blank = 1;
    if (error && error_size) error[0] = '\0';
    if (prompt_paths(home, name, directory, path, error, error_size)) return -1;
    if (!text) {
        prompt_error(error, error_size, "system prompt must be text");
        return -1;
    }
    length = strlen(text);
    if (length > PROMPT_LIMIT || !prompt_utf8((const unsigned char *)text, length)) {
        prompt_error(error, error_size, "system prompt must be valid UTF-8 and at most 65536 bytes");
        return -1;
    }
    for (size_t i = 0; i < length; ++i)
        if (text[i] != ' ' && text[i] != '\t' && text[i] != '\r' && text[i] != '\n') { blank = 0; break; }
    if (blank) {
        if (unlink(path) && errno != ENOENT) return prompt_system_error(error, error_size, "cannot clear system prompt");
        return 0;
    }
    if (prompt_mkdir(directory, error, error_size)) return -1;
    int n = snprintf(temporary, sizeof temporary, "%s/.prompt-XXXXXX", directory);
    if (n < 0 || (size_t)n >= sizeof temporary) {
        prompt_error(error, error_size, "temporary prompt path is too long");
        return -1;
    }
    fd = mkstemp(temporary);
    if (fd < 0) return prompt_system_error(error, error_size, "cannot create temporary prompt");
    if (fchmod(fd, 0600)) {
        prompt_system_error(error, error_size, "cannot protect system prompt");
        goto done;
    }
    while (offset < length) {
        ssize_t wrote = write(fd, text + offset, length - offset);
        if (wrote < 0 && errno == EINTR) continue;
        if (wrote <= 0) {
            if (!wrote) errno = EIO;
            prompt_system_error(error, error_size, "cannot write system prompt");
            goto done;
        }
        offset += (size_t)wrote;
    }
    if (fsync(fd)) {
        prompt_system_error(error, error_size, "cannot sync system prompt");
        goto done;
    }
    if (close(fd)) {
        fd = -1;
        prompt_system_error(error, error_size, "cannot close system prompt");
        goto done;
    }
    fd = -1;
    if (rename(temporary, path)) {
        prompt_system_error(error, error_size, "cannot replace system prompt");
        goto done;
    }
    result = 1;
done:
    if (fd >= 0) close(fd);
    if (result < 0) unlink(temporary);
    return result;
}
