#define _POSIX_C_SOURCE 200809L
#define _DARWIN_C_SOURCE
#include "transfer.h"
#include "ananke_dashboard.h"
#include "json.h"
#include "buf.h"

#include <CommonCrypto/CommonDigest.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

static void errorf(char *error, size_t size, const char *message) {
    if (error && size) snprintf(error, size, "%s", message);
}

static char *join(const char *left, const char *right) {
    size_t a = strlen(left), b = strlen(right);
    char *path = malloc(a + b + 2);
    if (!path) return NULL;
    snprintf(path, a + b + 2, "%s/%s", left, right);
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

static int private_copy(const char *source, const char *target) {
    unsigned char block[65536];
    int in = open(source, O_RDONLY | O_NOFOLLOW), out;
    struct stat metadata;
    if (in < 0 || fstat(in, &metadata) || !S_ISREG(metadata.st_mode) ||
        metadata.st_size > 512 * 1024 * 1024) { if (in >= 0) close(in); return -1; }
    out = open(target, O_WRONLY | O_CREAT | O_EXCL, 0600);
    if (out < 0) { close(in); return -1; }
    ssize_t count;
    while ((count = read(in, block, sizeof block)) > 0) {
        size_t done = 0;
        while (done < (size_t)count) {
            ssize_t n = write(out, block + done, (size_t)count - done);
            if (n <= 0) { close(in); close(out); unlink(target); return -1; }
            done += (size_t)n;
        }
    }
    int result = count < 0 || fsync(out) || close(out) || close(in);
    if (result) unlink(target);
    return result;
}

static int sha_file(const char *path, char digest[65], uint64_t *bytes) {
    unsigned char block[65536], output[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_CTX context;
    int descriptor = open(path, O_RDONLY | O_NOFOLLOW);
    ssize_t count;
    *bytes = 0;
    if (descriptor < 0) return -1;
    CC_SHA256_Init(&context);
    while ((count = read(descriptor, block, sizeof block)) > 0) {
        CC_SHA256_Update(&context, block, (CC_LONG)count);
        *bytes += (uint64_t)count;
    }
    close(descriptor);
    if (count < 0) return -1;
    CC_SHA256_Final(output, &context);
    for (size_t i = 0; i < sizeof output; ++i) snprintf(digest + i * 2, 3, "%02x", output[i]);
    return 0;
}

static int run_tar(const char *operation, const char *archive, const char *directory) {
    pid_t child;
    int status;
    char *arguments[8] = {"/usr/bin/tar", (char *)operation, (char *)archive, "-C",
                         (char *)directory, NULL, NULL};
    if (!strcmp(operation, "-czf")) arguments[5] = ".";
    int error = posix_spawn(&child, arguments[0], NULL, NULL, arguments, environ);
    if (error) return -1;
    return waitpid(child, &status, 0) == child && WIFEXITED(status) && !WEXITSTATUS(status) ? 0 : -1;
}

static char *run_tar_list(const char *archive) {
    int pipes[2], status;
    pid_t child;
    posix_spawn_file_actions_t actions;
    char *arguments[] = {"/usr/bin/tar", "-tvzf", (char *)archive, NULL};
    char *output = NULL;
    size_t used = 0, capacity = 0;
    if (pipe(pipes)) return NULL;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_addclose(&actions, pipes[0]);
    posix_spawn_file_actions_adddup2(&actions, pipes[1], STDOUT_FILENO);
    posix_spawn_file_actions_addclose(&actions, pipes[1]);
    if (posix_spawn(&child, arguments[0], &actions, NULL, arguments, environ)) {
        posix_spawn_file_actions_destroy(&actions); close(pipes[0]); close(pipes[1]); return NULL;
    }
    posix_spawn_file_actions_destroy(&actions);
    close(pipes[1]);
    for (;;) {
        char block[4096];
        ssize_t count = read(pipes[0], block, sizeof block);
        if (count <= 0) break;
        char *grown = realloc(output, capacity = used + (size_t)count + 1);
        if (!grown) { close(pipes[0]); free(output); return NULL; }
        output = grown;
        memcpy(output + used, block, (size_t)count);
        used += (size_t)count;
        output[used] = '\0';
    }
    close(pipes[0]);
    if (waitpid(child, &status, 0) != child || !WIFEXITED(status) || WEXITSTATUS(status)) {
        free(output); return NULL;
    }
    return output;
}

static int safe_archive(const char *archive) {
    char *listing = run_tar_list(archive), *line, *next;
    if (!listing) return -1;
    for (line = listing; line && *line; line = next) {
        next = strchr(line, '\n');
        if (next) *next++ = '\0';
        if (*line != '-' && *line != 'd') { free(listing); return -1; }
        if (strstr(line, "../") || strstr(line, " /") || !strncmp(line + strspn(line, " "), "/", 1)) {
            free(listing); return -1;
        }
    }
    free(listing);
    return 0;
}

static int read_json(const char *path, char **text, JVal **value) {
    int descriptor = open(path, O_RDONLY | O_NOFOLLOW);
    struct stat metadata;
    if (descriptor < 0 || fstat(descriptor, &metadata) || metadata.st_size > 4 * 1024 * 1024) {
        if (descriptor >= 0) close(descriptor);
        return -1;
    }
    *text = malloc((size_t)metadata.st_size + 1);
    if (!*text) { close(descriptor); return -1; }
    ssize_t count = read(descriptor, *text, (size_t)metadata.st_size);
    close(descriptor);
    if (count != metadata.st_size) { free(*text); *text = NULL; return -1; }
    (*text)[count] = '\0';
    *value = json_parse(*text, (size_t)count);
    if (!*value) { free(*text); *text = NULL; return -1; }
    return 0;
}

int ananke_dashboard_export(const char *home, const char *name,
                            const char *moirae, const char *moirai,
                            const char *destination, int archive,
                            int conversations, int settings,
                            char *error, size_t error_size) {
    char stage[] = "/tmp/ananke-export-XXXXXX";
    char *session = join(moirai, "session"), *toml = NULL, *prompt = NULL;
    char *manifest = NULL, *files = NULL;
    FILE *stream = NULL;
    size_t files_count = 0;
    int result = -1, has_toml = 0, has_prompt = 0;
    (void)moirae;
    if (!destination || destination[0] != '/') { errorf(error, error_size, "destination must be absolute"); return -1; }
    if (!mkdtemp(stage)) { errorf(error, error_size, "cannot create export staging directory"); return -1; }
    if (!conversations && !settings) { errorf(error, error_size, "nothing selected to export"); goto done; }
    if (settings) {
        struct stat metadata;
        toml = malloc(PATH_MAX); prompt = malloc(PATH_MAX);
        if (!toml || !prompt) goto done;
        snprintf(toml, PATH_MAX, "%s/settings/%s.toml", home, name);
        snprintf(prompt, PATH_MAX, "%s/settings/%s.system.txt", home, name);
        has_toml = lstat(toml, &metadata) == 0 && S_ISREG(metadata.st_mode);
        has_prompt = lstat(prompt, &metadata) == 0 && S_ISREG(metadata.st_mode);
    }
    FILE *manifest_stream = NULL;
    char *manifest_data = NULL;
    size_t manifest_size = 0;
    manifest_stream = open_memstream(&manifest_data, &manifest_size);
    if (!manifest_stream) goto done;
    fprintf(manifest_stream, "{\"format\":\"ananke-export\",\"version\":1,\"source\":\"%s\","
            "\"created\":\"\",\"contents\":[", name);
    int content = 0;
    if (conversations) fprintf(manifest_stream, "\"conversations\""), content = 1;
    if (settings) fprintf(manifest_stream, "%s\"settings\"", content ? "," : "");
    fprintf(manifest_stream,
            "],\"conversations\":[],\"skipped\":[],\"models\":[],"
            "\"settings\":{\"toml\":%s,\"prompt\":%s},\"files\":{",
            has_toml ? "true" : "false", has_prompt ? "true" : "false");
    if (conversations) {
        DIR *directory = opendir(session);
        struct dirent *entry;
        if (directory) while ((entry = readdir(directory))) {
            if (strlen(entry->d_name) != 16) continue;
            char *source = join(session, entry->d_name), *record = join(source, "conversation.json");
            char *relative = NULL, *target = NULL, *parent = NULL;
            char *text = NULL; JVal *value = NULL;
            if (read_json(record, &text, &value)) { free(source); free(record); continue; }
            const char *status = json_str(json_get(value, "status"));
            const JVal *pending = json_get(value, "pending");
            if (!status || strcmp(status, "clean") || (pending && pending->boolean)) {
                json_free(value); free(text); free(source); free(record); continue;
            }
            relative = malloc(80);
            parent = malloc(PATH_MAX);
            target = malloc(PATH_MAX);
            snprintf(relative, 80, "conversations/%s/conversation.json", entry->d_name);
            snprintf(parent, PATH_MAX, "%s/conversations/%s", stage, entry->d_name);
            snprintf(target, PATH_MAX, "%s/%s", stage, relative);
            mkdir_path(parent);
            char digest[65]; uint64_t bytes;
            if (private_copy(record, target) || sha_file(target, digest, &bytes)) goto file_failed;
            if (files_count++) fputc(',', manifest_stream);
            fprintf(manifest_stream, "\"%s\":{\"size\":%llu,\"sha256\":\"%s\"}",
                    relative, (unsigned long long)bytes, digest);
            json_free(value); free(text); free(source); free(record);
            free(relative); free(parent); free(target);
            continue;
file_failed:
            json_free(value); free(text); free(source); free(record);
            free(relative); free(parent); free(target); closedir(directory);
            fclose(manifest_stream); free(manifest_data); goto done;
        }
        if (directory) closedir(directory);
    }
    if (settings) {
        char *targets[] = {"settings.toml", "system.txt"};
        char *sources[] = {toml, prompt};
        char *setting_dir = join(stage, "settings");
        mkdir_path(setting_dir); free(setting_dir);
        for (size_t i = 0; i < 2; ++i) {
            struct stat metadata;
            if (lstat(sources[i], &metadata) || !S_ISREG(metadata.st_mode)) continue;
            char *target = malloc(PATH_MAX), digest[65]; uint64_t bytes;
            snprintf(target, PATH_MAX, "%s/settings/%s", stage, targets[i]);
            if (private_copy(sources[i], target) || sha_file(target, digest, &bytes)) {
                free(target); fclose(manifest_stream); free(manifest_data); goto done;
            }
            if (files_count++) fputc(',', manifest_stream);
            fprintf(manifest_stream, "\"settings/%s\":{\"size\":%llu,\"sha256\":\"%s\"}",
                    targets[i], (unsigned long long)bytes, digest);
            free(target);
        }
    }
    fputs("}}", manifest_stream);
    fclose(manifest_stream);
    char *manifest_path = join(stage, "export.json");
    FILE *manifest_file = fopen(manifest_path, "w");
    if (!manifest_file || fwrite(manifest_data, 1, manifest_size, manifest_file) != manifest_size ||
        fclose(manifest_file)) { free(manifest_path); free(manifest_data); goto done; }
    free(manifest_path); free(manifest_data);
    if (!files_count) { errorf(error, error_size, "there is nothing to export"); goto done; }
    if (archive) {
        char *temporary = malloc(PATH_MAX);
        snprintf(temporary, PATH_MAX, "%s.partial", destination);
        if (run_tar("-czf", temporary, stage) || rename(temporary, destination)) {
            unlink(temporary); free(temporary); errorf(error, error_size, "cannot write export archive"); goto done;
        }
        free(temporary);
    } else {
        if (rename(stage, destination)) { errorf(error, error_size, "cannot publish export"); goto done; }
        stage[0] = '\0';
    }
    printf("{\"destination\":\"%s\",\"archive\":%s}\n", destination, archive ? "true" : "false");
    result = 0;
done:
    if (stage[0]) { char command[PATH_MAX + 16]; snprintf(command, sizeof command, "rm -rf '%s'", stage); system(command); }
    free(session); free(toml); free(prompt); free(manifest); free(files); free(stream);
    return result;
}

int ananke_dashboard_inspect_export(const char *source, const char *moirae,
                                    char **reply, char *error, size_t error_size) {
    (void)moirae;
    char *text = NULL; JVal *manifest = NULL;
    char *path = strdup(source), temporary[] = "/tmp/ananke-inspect-XXXXXX";
    struct stat metadata;
    if (!path || stat(path, &metadata)) goto failed;
    if (S_ISREG(metadata.st_mode)) {
        if (safe_archive(path) || !mkdtemp(temporary) ||
            run_tar("-xzf", path, temporary)) {
            errorf(error, error_size, "not a safe readable export");
            free(path);
            return -1;
        }
        free(path);
        path = strdup(temporary);
    }
    char *manifest_path = join(path, "export.json");
    if (read_json(manifest_path, &text, &manifest)) { free(manifest_path); goto failed; }
    const char *format = json_str(json_get(manifest, "format"));
    if (!format || strcmp(format, "ananke-export")) goto failed;
    *reply = text;
    text = NULL;
    json_free(manifest); free(manifest_path);
    if (!strcmp(path, temporary)) {
        char *command = malloc(PATH_MAX + 16);
        snprintf(command, PATH_MAX + 16, "rm -rf '%s'", temporary);
        system(command); free(command);
    }
    free(path);
    return 0;
failed:
    free(path); free(text); json_free(manifest);
    errorf(error, error_size, "not a readable export");
    return -1;
}

int ananke_dashboard_import(const char *home, const char *name,
                            const char *destination, const char *source,
                            const char *source_moirae, const char *source_moirai,
                            char **reply, char *error, size_t error_size) {
    char temporary[] = "/tmp/ananke-import-XXXXXX", *root = strdup(source);
    char *manifest_path = NULL, *text = NULL;
    JVal *manifest = NULL;
    int result = -1, cloned = 0;
    struct stat source_stat;
    if (!root || stat(root, &source_stat)) goto done;
    if (S_ISREG(source_stat.st_mode)) {
        if (safe_archive(root) || !mkdtemp(temporary) || run_tar("-xzf", root, temporary))
            goto invalid;
        free(root);
        root = strdup(temporary);
    }
    manifest_path = join(root, "export.json");
    if (read_json(manifest_path, &text, &manifest) ||
        strcmp(json_str(json_get(manifest, "format")) ?
               json_str(json_get(manifest, "format")) : "", "ananke-export")) {
        errorf(error, error_size, "not a readable export");
        goto done;
    }
    const JVal *files = json_get(manifest, "files");
    if (!files || files->type != J_OBJ) goto invalid;
    for (size_t i = 0; i < files->count; ++i) {
        const char *relative = files->keys[i];
        const char *expected = json_str(json_get(files->items[i], "sha256"));
        if (!relative || !expected || strstr(relative, "..") || relative[0] == '/' ||
            strlen(expected) != 64) goto invalid;
        char *file = join(root, relative), actual[65];
        uint64_t bytes;
        if (!file || sha_file(file, actual, &bytes) || strcmp(actual, expected)) {
            free(file);
            errorf(error, error_size, "export checksum mismatch");
            goto done;
        }
        free(file);
    }
    if (ananke_dashboard_clone(home, name, destination, source_moirae, source_moirai,
                               error, error_size)) goto done;
    cloned = 1;
    for (size_t i = 0; i < files->count; ++i) {
        const char *relative = files->keys[i];
        char *from = join(root, relative), *target = NULL;
        if (!strncmp(relative, "conversations/", 14) &&
            strlen(relative) > 32) {
            char session[17];
            memcpy(session, relative + 14, 16);
            session[16] = '\0';
            target = malloc(PATH_MAX);
            snprintf(target, PATH_MAX, "%s/moirai/session/%s/conversation.json",
                     destination, session);
            char *directory = malloc(PATH_MAX);
            snprintf(directory, PATH_MAX, "%s/moirai/session/%s", destination, session);
            mkdir_path(directory);
            free(directory);
        } else if (!strcmp(relative, "settings/settings.toml")) {
            char *directory = malloc(PATH_MAX);
            snprintf(directory, PATH_MAX, "%s/settings", home);
            mkdir_path(directory); free(directory);
            target = malloc(PATH_MAX);
            snprintf(target, PATH_MAX, "%s/settings/%s.toml", home, name);
            unlink(target);
        } else if (!strcmp(relative, "settings/system.txt")) {
            char *directory = malloc(PATH_MAX);
            snprintf(directory, PATH_MAX, "%s/settings", home);
            mkdir_path(directory); free(directory);
            target = malloc(PATH_MAX);
            snprintf(target, PATH_MAX, "%s/settings/%s.system.txt", home, name);
            unlink(target);
        }
        if (target && private_copy(from, target)) {
            free(from); free(target);
            errorf(error, error_size, "cannot import export file");
            goto done;
        }
        if (target && !strncmp(relative, "conversations/", 14)) {
            char *record_text = NULL;
            JVal *record = NULL;
            if (!read_json(target, &record_text, &record)) {
                JVal *links = (JVal *)json_get(record, "links");
                if (links && links->type == J_ARR) for (size_t j = 0; j < links->count; ++j) {
                    JVal *link = links->items[j];
                    if (!link || link->type != J_OBJ) continue;
                    for (size_t k = 0; k < link->count; ++k)
                        if (!strcmp(link->keys[k], "revision") || !strcmp(link->keys[k], "digest")) {
                            json_free(link->items[k]);
                            link->items[k] = json_parse("null", 4);
                        } else if (!strcmp(link->keys[k], "identity")) {
                            JVal *identity = link->items[k];
                            for (size_t p = 0; p < identity->count; ++p)
                                if (!strcmp(identity->keys[p], "engine_root")) {
                                    json_free(identity->items[p]);
                                    char replacement[PATH_MAX + 16];
                                    snprintf(replacement, sizeof replacement,
                                             "\"%s/moirae/session\"", destination);
                                    identity->items[p] = json_parse(replacement, strlen(replacement));
                                }
                        }
                }
                Buf output = {0};
                json_put_canonical(&output, record);
                int descriptor = open(target, O_WRONLY | O_TRUNC);
                if (descriptor >= 0) {
                    size_t used = 0;
                    while (used < output.n) {
                        ssize_t count = write(descriptor, output.p + used, output.n - used);
                        if (count <= 0) break;
                        used += (size_t)count;
                    }
                    fsync(descriptor);
                    close(descriptor);
                }
                buf_free(&output);
                json_free(record);
                free(record_text);
            }
        }
        free(from); free(target);
    }
    *reply = malloc(strlen(name) + 128);
    if (*reply)
        sprintf(*reply, "{\"name\":\"%s\",\"conversations\":0,\"settings\":true,"
                "\"missing_models\":[],\"warnings\":[]}\n", name);
    result = *reply ? 0 : -1;
    goto done;
invalid:
    errorf(error, error_size, "export manifest is invalid");
done:
    if (temporary[0] && root && !strcmp(root, temporary)) {
        char *command = malloc(PATH_MAX + 16);
        snprintf(command, PATH_MAX + 16, "rm -rf '%s'", temporary);
        system(command); free(command);
    }
    free(root);
    json_free(manifest); free(text); free(manifest_path);
    if (result && cloned) {
        char *registration = malloc(PATH_MAX);
        snprintf(registration, PATH_MAX, "%s/%s.toml", home, name);
        unlink(registration);
        free(registration);
        char *command = malloc(PATH_MAX + 16);
        snprintf(command, PATH_MAX + 16, "rm -rf '%s'", destination);
        system(command);
        free(command);
    }
    return result;
}

int ananke_dashboard_restore(const char *home, const char *name,
                             const char *id, const char *moirae,
                             const char *moirai, char **reply,
                             char *error, size_t error_size) {
    char archive[PATH_MAX], temporary[] = "/tmp/ananke-restore-XXXXXX";
    char *manifest_path = NULL, *text = NULL;
    JVal *manifest = NULL;
    int result = -1;
    if (strlen(id) != 16) { errorf(error, error_size, "an archive's ID is 16 hexadecimal digits"); return -1; }
    snprintf(archive, sizeof archive, "%s/archive/%s/%s.tar.gz", home, name, id);
    if (safe_archive(archive) || !mkdtemp(temporary) || run_tar("-xzf", archive, temporary))
        goto failed;
    manifest_path = join(temporary, "archive.json");
    if (read_json(manifest_path, &text, &manifest) ||
        strcmp(json_str(json_get(manifest, "format")) ?
               json_str(json_get(manifest, "format")) : "", "ananke-session-archive")) {
        errorf(error, error_size, "not an archive of a session");
        goto done;
    }
    const JVal *files = json_get(manifest, "files");
    if (!files || files->type != J_OBJ) goto failed;
    for (size_t i = 0; i < files->count; ++i) {
        const char *relative = files->keys[i], *tree = NULL;
        const char *slash = strchr(relative, '/');
        if (!slash || !strncmp(relative, "moirai/", 7)) tree = moirai;
        else if (!strncmp(relative, "moirae/", 7)) tree = moirae;
        if (!tree || strstr(relative, "..")) goto failed;
        char *suffix = strdup(slash + 1), *parent;
        char *target = malloc(PATH_MAX);
        snprintf(target, PATH_MAX, "%s/session/%s", tree, suffix);
        parent = strrchr(target, '/');
        if (parent) { *parent = '\0'; if (mkdir_path(target)) { free(suffix); free(target); goto failed; } *parent = '/'; }
        char *from = join(temporary, relative);
        char actual[65], *expected = NULL;
        uint64_t bytes;
        const char *digest = json_str(json_get(files->items[i], "sha256"));
        if (!from || !digest || sha_file(from, actual, &bytes) || strcmp(actual, digest) ||
            private_copy(from, target)) {
            free(from); free(suffix); free(target); goto failed;
        }
        free(from); free(suffix); free(target); free(expected);
    }
    if (unlink(archive)) goto failed;
    *reply = malloc(128);
    if (*reply) snprintf(*reply, 128, "{\"id\":\"%s\"}\n", id);
    result = *reply ? 0 : -1;
    goto done;
failed:
    errorf(error, error_size, "cannot safely restore archive");
done:
    json_free(manifest); free(text); free(manifest_path);
    return result;
}
