#define _POSIX_C_SOURCE 200809L
#define _DARWIN_C_SOURCE
#include "ananke_dashboard.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

static void fail(char *error, size_t size, const char *format, const char *value) {
    if (error && size) snprintf(error, size, format, value);
}

static char *join(const char *left, const char *right) {
    size_t a = strlen(left), b = strlen(right);
    char *path = malloc(a + b + 2);
    if (!path) return NULL;
    memcpy(path, left, a);
    path[a] = '/';
    memcpy(path + a + 1, right, b + 1);
    return path;
}

static int mkdir_path(const char *path) {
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

static int empty_or_absent(const char *path) {
    DIR *directory = opendir(path);
    if (!directory) return errno == ENOENT;
    int empty = 1;
    struct dirent *entry;
    while ((entry = readdir(directory))) {
        if (strcmp(entry->d_name, ".") && strcmp(entry->d_name, "..")) { empty = 0; break; }
    }
    closedir(directory);
    return empty;
}

static int copy_file(const char *source, const char *target) {
    struct stat metadata;
    unsigned char block[1024 * 1024];
    int from = open(source, O_RDONLY | O_NOFOLLOW), to = -1;
    if (from < 0 || fstat(from, &metadata) || !S_ISREG(metadata.st_mode)) goto failed;
    to = open(target, O_WRONLY | O_CREAT | O_EXCL, metadata.st_mode & 0777);
    if (to < 0) goto failed;
    ssize_t count;
    while ((count = read(from, block, sizeof block)) > 0) {
        size_t written = 0;
        while (written < (size_t)count) {
            ssize_t n = write(to, block + written, (size_t)count - written);
            if (n <= 0) goto failed;
            written += (size_t)n;
        }
    }
    if (count < 0 || fsync(to) || close(to) || close(from)) { to = from = -1; goto failed; }
    return 0;
failed:
    if (to >= 0) close(to);
    if (from >= 0) close(from);
    if (target) unlink(target);
    return -1;
}

static int copy_optional(const char *source, const char *target) {
    struct stat metadata;
    if (lstat(source, &metadata)) return errno == ENOENT ? 0 : -1;
    return copy_file(source, target);
}

static int is_aot(const char *name, off_t size) {
    size_t length = strlen(name);
    return size >= 256LL * 1024 * 1024 ||
           (length >= 8 && !strcmp(name + length - 8, "_aot.bin")) ||
           (length >= 4 && !strcmp(name + length - 4, ".aot"));
}

static int clone_tree_files(const char *source, const char *target, int *copied, int *linked) {
    DIR *directory = opendir(source);
    struct dirent *entry;
    if (!directory) return errno == ENOENT ? 0 : -1;
    if (mkdir_path(target)) { closedir(directory); return -1; }
    while ((entry = readdir(directory))) {
        if (!strcmp(entry->d_name, ".") || !strcmp(entry->d_name, "..") ||
            !strcmp(entry->d_name, ".DS_Store")) continue;
        char *from = join(source, entry->d_name), *to = join(target, entry->d_name);
        struct stat metadata;
        if (!from || !to || lstat(from, &metadata)) { free(from); free(to); closedir(directory); return -1; }
        if (S_ISDIR(metadata.st_mode)) {
            if (clone_tree_files(from, to, copied, linked)) { free(from); free(to); closedir(directory); return -1; }
        } else if (S_ISREG(metadata.st_mode) || S_ISLNK(metadata.st_mode)) {
            if (stat(from, &metadata)) { free(from); free(to); continue; }
            if (is_aot(entry->d_name, metadata.st_size)) {
                char resolved[PATH_MAX];
                if (!realpath(from, resolved) || symlink(resolved, to)) { free(from); free(to); closedir(directory); return -1; }
                ++*linked;
            } else {
                if (copy_file(from, to)) { free(from); free(to); closedir(directory); return -1; }
                ++*copied;
            }
        }
        free(from);
        free(to);
    }
    closedir(directory);
    return 0;
}

static int remove_tree(const char *path) {
    DIR *directory = opendir(path);
    if (!directory) return unlink(path);
    struct dirent *entry;
    while ((entry = readdir(directory))) {
        if (!strcmp(entry->d_name, ".") || !strcmp(entry->d_name, "..")) continue;
        char *child = join(path, entry->d_name);
        struct stat metadata;
        if (child && !lstat(child, &metadata) && S_ISDIR(metadata.st_mode)) remove_tree(child);
        else if (child) unlink(child);
        free(child);
    }
    closedir(directory);
    return rmdir(path);
}

int ananke_dashboard_clone(const char *home, const char *name,
                           const char *destination,
                           const char *source_moirae, const char *source_moirai,
                           char *error, size_t error_size) {
    char marker[PATH_MAX], registration[PATH_MAX];
    char *source_bin = NULL, *target_bin = NULL;
    int copied = 0, linked = 0;
    if (!destination || destination[0] != '/') {
        fail(error, error_size, "%s", "the destination must be an absolute path");
        return -1;
    }
    if (!empty_or_absent(destination)) {
        fail(error, error_size, "%s exists and is not empty", destination);
        return -1;
    }
    if (strlen(destination) + strlen("/moirae/session/0123456789ABCDEF/backend.sock") > 103) {
        fail(error, error_size, "%s", "the path is too long for the engines' sockets");
        return -1;
    }
    if (mkdir_path(destination)) goto system_failure;
    for (int i = 0; i < 2; ++i) {
        const char *source = i ? source_moirai : source_moirae;
        const char *tree = i ? "moirai" : "moirae";
        char *tree_root = join(destination, tree), *session = join(tree_root, "session");
        free(source_bin); free(target_bin);
        source_bin = join(source, "bin");
        target_bin = join(tree_root, "bin");
        if (!tree_root || !session || !source_bin || !target_bin ||
            mkdir_path(session) || chmod(session, 0700) ||
            clone_tree_files(source_bin, target_bin, &copied, &linked)) {
            free(tree_root); free(session); goto failure;
        }
        if (!i) {
            char *source_weights = join(source, "weights"), *target_weights = join(tree_root, "weights");
            if (clone_tree_files(source_weights, target_weights, &copied, &linked)) {
                free(source_weights); free(target_weights); free(tree_root); free(session);
                goto failure;
            }
            free(source_weights); free(target_weights);
        }
        free(tree_root);
        free(session);
    }
    snprintf(marker, sizeof marker, "%s/ananke-sandbox.toml", destination);
    FILE *file = fopen(marker, "w");
    if (!file) goto system_failure;
    fprintf(file, "name = \"%s\"\ncreated = \"\"\ncloned_from = \"default\"\n", name);
    if (fclose(file)) goto system_failure;
    char source_settings[PATH_MAX], target_settings[PATH_MAX], settings_dir[PATH_MAX];
    snprintf(settings_dir, sizeof settings_dir, "%s/settings", home);
    if (mkdir_path(settings_dir)) goto system_failure;
    snprintf(source_settings, sizeof source_settings, "%s/settings/default.toml", home);
    snprintf(target_settings, sizeof target_settings, "%s/settings/%s.toml", home, name);
    if (copy_optional(source_settings, target_settings)) goto system_failure;
    snprintf(source_settings, sizeof source_settings, "%s/settings/default.system.txt", home);
    snprintf(target_settings, sizeof target_settings, "%s/settings/%s.system.txt", home, name);
    if (copy_optional(source_settings, target_settings)) goto system_failure;
    snprintf(registration, sizeof registration, "%s/%s.toml", home, name);
    if (mkdir_path(home)) goto system_failure;
    file = fopen(registration, "w");
    if (!file) goto system_failure;
    fprintf(file, "name = \"%s\"\npath = \"%s\"\nattached = true\n"
                  "created = \"\"\ncloned_from = \"default\"\n", name, destination);
    if (fclose(file)) goto system_failure;
    (void)copied;
    (void)linked;
    free(source_bin); free(target_bin);
    return 0;
system_failure:
    fail(error, error_size, "%s", strerror(errno));
failure:
    remove_tree(destination);
    free(source_bin); free(target_bin);
    return -1;
}
