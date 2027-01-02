#define _POSIX_C_SOURCE 200809L
#define _DARWIN_C_SOURCE

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <signal.h>
#include <spawn.h>
#include <sys/spawn.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/file.h>
#include <sys/types.h>
#include <sys/un.h>
#include <sys/statvfs.h>
#include <sys/wait.h>
#include <arpa/inet.h>
#include <netinet/in.h>
#include <stdint.h>
#include <time.h>
#include <unistd.h>
#include <poll.h>

#include "ananke_dashboard.h"
#include "json.h"
#include "muse_install.h"
#include "transfer.h"
#include "disk.h"

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

#define ADMIN_MAX_PROMPT 65536
#define REGISTRY_LIMIT 65536

extern char **environ;

typedef struct {
    char *suite_home;
    char *moirae;
    char *moirai;
    char *ananke;
    char *name;
    char *sandbox_root;
    bool attached;
} AdminPaths;

typedef struct {
    bool managed;
    bool clock_on;
    bool timers_on;
    bool reflection_on;
    bool tool_calls;
    long idle;
    bool stop_on_tool_call;
    bool stop_on_every_turn;
    double quota;
    bool quota_seen;
    long proxy_port;
    bool proteus;
    uint64_t kv_limit;
} AdminSettings;

typedef struct {
    pid_t pid;
    pid_t parent;
    char *command;
    char *socket;
    char *model;
    char *precision;
    char *default_model;
    char *host;
    int port;
    long rss;
    char *elapsed;
    bool gateway;
    bool proxy;
} AdminProcess;

typedef struct {
    AdminProcess *items;
    size_t count;
} AdminProcesses;

typedef struct {
    char *text;
    size_t length;
    size_t capacity;
} AdminBuffer;

static bool admin_settings_load(const AdminPaths *paths, AdminSettings *settings);
static bool admin_parse_nonnegative(const char *text, long maximum, long *number);
static char *admin_trim(char *text);
static bool admin_executable(const char *path);
static bool admin_processes_scan(const AdminPaths *paths, AdminProcesses *processes);
static void admin_processes_free(AdminProcesses *processes);
static bool admin_ends_with(const char *text, const char *suffix);
static bool admin_program_is(const char *command, const char *name);
static char *admin_process_environment(pid_t pid);
static bool admin_environment_owns(const char *environment, const AdminPaths *paths);
static char *admin_proteus_path(const AdminPaths *paths);
static bool admin_readable_file(const char *path);

static char *admin_strdup(const char *text) {
    char *copy;
    size_t length = text ? strlen(text) : 0;
    copy = malloc(length + 1);
    if (!copy) return NULL;
    if (text) memcpy(copy, text, length);
    copy[length] = '\0';
    return copy;
}

static const char *admin_process_kind(const char *command) {
    if (admin_program_is(command, "moirai")) return "gateway";
    if (admin_program_is(command, "moirai-proxy")) return "proxy";
    const char *space = command;
    while (*space && !isspace((unsigned char)*space)) ++space;
    size_t length = (size_t)(space - command);
    char *base = strndup(command, length), *slash;
    if (!base) return NULL;
    slash = strrchr(base, '/');
    const char *program = slash ? slash + 1 : base;
    const char *result = NULL;
    if (!strcmp(program, "er-state-worker") ||
        !strcmp(program, "er-native-client") ||
        !strcmp(program, "er-proxy-client")) result = "worker";
    const char *suffixes[] = {"_backend", "_input_frontend", "_output_frontend",
                              "_session_create", "_shutdown"};
    for (size_t i = 0; i < sizeof suffixes / sizeof suffixes[0] && !result; ++i) {
        size_t a = strlen(program), b = strlen(suffixes[i]);
        if (a > b && !strcmp(program + a - b, suffixes[i])) result = "engine";
    }
    if (!result && !strncmp(program, "moirai-", 7)) result = "mcp";
    free(base);
    return result;
}

static bool admin_managed_program(const char *command) {
    const char *space = command;
    while (*space && !isspace((unsigned char)*space)) ++space;
    size_t length = (size_t)(space - command);
    char program[PATH_MAX];
    if (!length || length >= sizeof program) return false;
    memcpy(program, command, length);
    program[length] = '\0';
    const char *base = strrchr(program, '/');
    base = base ? base + 1 : program;
    if (!strcmp(base, "er-state-worker") ||
        !strcmp(base, "er-native-client") ||
        !strcmp(base, "er-proxy-client")) return true;
    const char *suffixes[] = {"_backend", "_input_frontend", "_output_frontend",
                              "_session_create", "_shutdown"};
    for (size_t i = 0; i < sizeof suffixes / sizeof suffixes[0]; ++i)
        if (admin_ends_with(base, suffixes[i])) return true;
    return !strncmp(base, "moirai-", 7);
}

static size_t admin_busy_processes(const AdminPaths *paths) {
    char command[256], line[8192];
    size_t count = 0;
    snprintf(command, sizeof command, "ps -U %ld -o pid=,command=", (long)getuid());
    FILE *file = popen(command, "r");
    if (!file) return SIZE_MAX;
    while (fgets(line, sizeof line, file)) {
        char *start = admin_trim(line), *end;
        long pid = strtol(start, &end, 10);
        if (pid <= 0 || end == start) continue;
        start = admin_trim(end);
        if (!admin_program_is(start, "moirai") && !admin_program_is(start, "moirai-proxy") &&
            !admin_managed_program(start)) continue;
        char *environment = admin_process_environment((pid_t)pid);
        if (environment && admin_environment_owns(environment, paths)) ++count;
        free(environment);
    }
    pclose(file);
    return count;
}

static char *admin_format(const char *format, ...) {
    va_list arguments;
    va_list copy;
    int needed;
    char *result;
    va_start(arguments, format);
    va_copy(copy, arguments);
    needed = vsnprintf(NULL, 0, format, copy);
    va_end(copy);
    if (needed < 0) {
        va_end(arguments);
        return NULL;
    }
    result = malloc((size_t)needed + 1);
    if (result) vsnprintf(result, (size_t)needed + 1, format, arguments);
    va_end(arguments);
    return result;
}

static void admin_error(const char *format, ...) {
    va_list arguments;
    fprintf(stderr, "ananke-admin: ");
    va_start(arguments, format);
    vfprintf(stderr, format, arguments);
    va_end(arguments);
    fputc('\n', stderr);
}

static bool admin_buffer_add(AdminBuffer *buffer, const char *text, size_t length) {
    char *next;
    size_t needed;
    if (length > SIZE_MAX - buffer->length - 1) return false;
    needed = buffer->length + length + 1;
    if (needed > buffer->capacity) {
        size_t capacity = buffer->capacity ? buffer->capacity : 256;
        while (capacity < needed) {
            if (capacity > SIZE_MAX / 2) return false;
            capacity *= 2;
        }

        next = realloc(buffer->text, capacity);
        if (!next) return false;
        buffer->text = next;
        buffer->capacity = capacity;
    }
    if (length) memcpy(buffer->text + buffer->length, text, length);
    buffer->length += length;
    buffer->text[buffer->length] = '\0';
    return true;
}

static bool admin_buffer_json_string(AdminBuffer *buffer, const char *text) {
    if (!admin_buffer_add(buffer, "\"", 1)) return false;
    for (const unsigned char *cursor = (const unsigned char *)(text ? text : ""); *cursor; ++cursor) {
        char escape[7];
        size_t n = 0;
        if (*cursor == '"' || *cursor == '\\') {
            escape[0] = '\\'; escape[1] = (char)*cursor; n = 2;
        } else if (*cursor < 0x20) {
            n = (size_t)snprintf(escape, sizeof escape, "\\u%04x", *cursor);
        }
        if (n ? !admin_buffer_add(buffer, escape, n) :
            !admin_buffer_add(buffer, (const char *)cursor, 1)) return false;
    }
    return admin_buffer_add(buffer, "\"", 1);
}

static bool admin_buffer_string(AdminBuffer *buffer, const char *text) {
    return admin_buffer_add(buffer, text, strlen(text));
}

static void admin_buffer_free(AdminBuffer *buffer) {
    free(buffer->text);
    buffer->text = NULL;
    buffer->length = buffer->capacity = 0;
}

static char *admin_read_file(const char *path, size_t limit) {
    FILE *file;
    AdminBuffer buffer = {0};
    char block[4096];
    size_t length;
    file = fopen(path, "rb");
    if (!file) return NULL;
    while ((length = fread(block, 1, sizeof(block), file)) != 0) {
        if (limit && buffer.length + length > limit) {
            fclose(file);
            admin_buffer_free(&buffer);
            errno = EFBIG;
            return NULL;
        }
        if (!admin_buffer_add(&buffer, block, length)) {
            fclose(file);
            admin_buffer_free(&buffer);
            return NULL;
        }
    }
    if (ferror(file)) {
        fclose(file);
        admin_buffer_free(&buffer);
        return NULL;
    }
    fclose(file);
    if (!buffer.text && !admin_buffer_string(&buffer, "")) return NULL;
    return buffer.text;
}

static bool admin_write_private(const char *path, const char *contents) {
    char *temporary = admin_format("%s.tmp", path);
    int descriptor;
    size_t total = strlen(contents), done = 0;
    if (!temporary) return false;
    descriptor = open(temporary, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (descriptor < 0) {
        free(temporary);
        return false;
    }
    while (done < total) {
        ssize_t written = write(descriptor, contents + done, total - done);
        if (written <= 0) {
            close(descriptor);
            unlink(temporary);
            free(temporary);
            return false;
        }
        done += (size_t)written;
    }
    if (fsync(descriptor) != 0 || close(descriptor) != 0) {
        unlink(temporary);
        free(temporary);
        return false;
    }
    if (rename(temporary, path) != 0) {
        unlink(temporary);
        free(temporary);
        return false;
    }
    free(temporary);
    return true;
}

static bool admin_mkdir_private(const char *path) {
    if (mkdir(path, 0700) == 0 || errno == EEXIST) {
        if (chmod(path, 0700) != 0) return false;
        return true;
    }
    return false;
}

static char *admin_replace_toml_section(const char *contents, const char *section,
                                        const char *body) {
    AdminBuffer output = {0};
    const char *cursor = contents, *line;
    char heading[128];
    size_t heading_length = (size_t)snprintf(heading, sizeof heading, "[%s]", section);
    while (*cursor) {
        line = cursor;
        const char *next = strchr(cursor, '\n');
        size_t length = next ? (size_t)(next - cursor) : strlen(cursor);
        if (length == heading_length && !memcmp(cursor, heading, length)) {
            cursor = next ? next + 1 : cursor + length;
            while (*cursor) {
                const char *following = strchr(cursor, '\n');
                size_t size = following ? (size_t)(following - cursor) : strlen(cursor);
                if (size && cursor[0] == '[') break;
                cursor = following ? following + 1 : cursor + size;
            }
            continue;
        }
        if (!admin_buffer_add(&output, line, length) ||
            !admin_buffer_string(&output, "\n")) {
            admin_buffer_free(&output);
            return NULL;
        }
        cursor = next ? next + 1 : cursor + length;
    }
    if (output.length && output.text[output.length - 1] != '\n' &&
        !admin_buffer_string(&output, "\n")) {
        admin_buffer_free(&output);
        return NULL;
    }
    if (!admin_buffer_string(&output, heading) ||
        !admin_buffer_string(&output, "\n") ||
        !admin_buffer_string(&output, body) ||
        !admin_buffer_string(&output, "\n")) {
        admin_buffer_free(&output);
        return NULL;
    }
    return output.text;
}

static bool admin_settings_write_section(const AdminPaths *paths, const char *section,
                                         const char *body) {
    char *directory = admin_format("%s/settings", paths->ananke);
    char *path = admin_format("%s/settings/%s.toml", paths->ananke, paths->name);
    char *contents = path ? admin_read_file(path, 8 * 1024 * 1024) : NULL;
    bool missing = path && !contents && errno == ENOENT;
    char *empty = NULL, *updated = NULL;
    bool result = false;
    if (!directory || !path || !admin_mkdir_private(paths->ananke) ||
        !admin_mkdir_private(directory)) goto done;
    if (!contents) {
        if (!missing) goto done;
        empty = admin_strdup("");
        contents = empty;
    }
    updated = admin_replace_toml_section(contents, section, body);
    if (!updated) goto done;
    result = admin_write_private(path, updated);
done:
    free(updated);
    free(contents);
    free(directory);
    free(path);
    return result;
}

static int admin_settings_mutation(const AdminPaths *paths, const char *operation,
                                   const char *value, const char *server, bool force) {
    AdminSettings settings;
    AdminBuffer body = {0};
    char number[128];
    const char *section = NULL;
    if (!admin_settings_load(paths, &settings)) {
        admin_error("cannot read settings");
        return 1;
    }
    if (!strcmp(operation, "proxy")) {
        long port;
        if (!admin_parse_nonnegative(value, 65535, &port)) {
            admin_error("the proxy port is from 0 to 65535");
            return 2;
        }
        section = "proxy";
        snprintf(number, sizeof number, "port = %ld", port);
    } else if (!strcmp(operation, "idle-suspend")) {
        long seconds;
        if (!admin_parse_nonnegative(value, 86400, &seconds)) {
            admin_error("idle suspend is 0 to 86400 whole seconds");
            return 2;
        }
        section = "memory";
        snprintf(number, sizeof number,
                 "idle_suspend_seconds = %ld\nstop_on_tool_call = %s\nstop_on_every_turn = %s",
                 seconds, settings.stop_on_tool_call ? "true" : "false",
                 settings.stop_on_every_turn ? "true" : "false");
    } else if (!strcmp(operation, "stop-on-tool-call")) {
        if (strcmp(value, "on") && strcmp(value, "off")) {
            admin_error("stop on tool call is on or off");
            return 2;
        }
        section = "memory";
        snprintf(number, sizeof number,
                 "idle_suspend_seconds = %ld\nstop_on_tool_call = %s\nstop_on_every_turn = %s",
                 settings.idle, !strcmp(value, "on") ? "true" : "false",
                 settings.stop_on_every_turn ? "true" : "false");
    } else if (!strcmp(operation, "stop-on-every-turn")) {
        if (strcmp(value, "on") && strcmp(value, "off")) {
            admin_error("stop on every turn is on or off");
            return 2;
        }
        section = "memory";
        snprintf(number, sizeof number,
                 "idle_suspend_seconds = %ld\nstop_on_tool_call = %s\nstop_on_every_turn = %s",
                 settings.idle, settings.stop_on_tool_call ? "true" : "false",
                 !strcmp(value, "on") ? "true" : "false");
    } else if (!strcmp(operation, "allocator")) {
        char *library;
        if (strcmp(value, "system") && strcmp(value, "proteus")) {
            admin_error("gateway allocator is system or proteus");
            return 2;
        }
        if (!strcmp(value, "proteus")) {
            library = admin_proteus_path(paths);
            bool installed = library && admin_readable_file(library);
            if (!installed) {
                admin_error("Proteus is not installed (missing %s; run make install)",
                            library ? library : "<library>");
                free(library);
                return 1;
            }
            free(library);
        }
        section = "gateway";
        snprintf(number, sizeof number, "allocator = \"%s\"", value);
    } else if (!strcmp(operation, "disk")) {
        char *end;
        double quota = strtod(value, &end);
        if (!*value || errno == ERANGE || end == value || *admin_trim(end) || !isfinite(quota) ||
            quota < 0 || quota > 1000000) {
            admin_error("the quota is a number of GiB from 0 to 1000000");
            return 2;
        }
        section = "disk";
        snprintf(number, sizeof number, "quota_gib = %.17g", quota);
    } else if (!strcmp(operation, "display")) {
        if (strcmp(value, "on") && strcmp(value, "off")) {
            admin_error("display is on or off");
            return 2;
        }
        section = "display";
        snprintf(number, sizeof number, "tool_calls = %s",
                 !strcmp(value, "on") ? "true" : "false");
    } else if (!strcmp(operation, "mcp")) {
        const char *names[] = {"clock", "timers", "reflection"};
        bool enabled[3] = {settings.clock_on, settings.timers_on, settings.reflection_on};
        int found = -1;
        section = "builtin_mcp";
        for (size_t i = 0; i < 3; ++i) if (!strcmp(server, names[i])) found = (int)i;
        if (found < 0 || (strcmp(value, "on") && strcmp(value, "off"))) {
            admin_error("built-in MCP action is on/off and server is clock, timers, or reflection");
            return 2;
        }
        if (!strcmp(value, "on") && !force) {
            char *program = admin_format("%s/bin/moirai-%s", paths->moirai, server);
            bool installed = program && admin_executable(program);
            free(program);
            if (!installed) {
                admin_error("moirai-%s is not installed under %s/bin", server, paths->moirai);
                return 1;
            }
        }
        enabled[found] = !strcmp(value, "on");
        for (size_t i = 0; i < 3; ++i) {
            if (i) admin_buffer_string(&body, "\n");
            admin_buffer_string(&body, names[i]);
            admin_buffer_string(&body, enabled[i] ? " = true" : " = false");
        }
    } else {
        admin_error("unknown settings operation");
        return 2;
    }
    if (strcmp(operation, "mcp") != 0) admin_buffer_string(&body, number);
    if (!body.text || !admin_settings_write_section(paths, section, body.text)) {
        admin_buffer_free(&body);
        admin_error("cannot write settings for %s", paths->name);
        return 1;
    }
    admin_buffer_free(&body);
    puts("settings updated");
    return 0;
}

static char *admin_home_directory(void) {
    const char *home = getenv("MYTH_OF_ER_HOME");
    const char *login_home = getenv("HOME");
    if (home && *home) return admin_strdup(home);
    if (login_home && *login_home) return admin_strdup(login_home);
    return NULL;
}

static bool admin_absolute(const char *path) {
    return path && path[0] == '/';
}

static bool admin_valid_name(const char *name) {
    size_t index, length;
    if (!name) return false;
    length = strlen(name);
    if (!length || length > 64 || !isalnum((unsigned char)name[0])) return false;
    for (index = 1; index < length; ++index) {
        unsigned char character = (unsigned char)name[index];
        if (!isalnum(character) && character != '.' && character != '_' && character != '-') return false;
    }
    return strcasecmp(name, "default") != 0;
}

static bool admin_paths_init(AdminPaths *paths, const char *home, const char *name) {
    const char *override;
    memset(paths, 0, sizeof(*paths));
    if (!name || (strcmp(name, "default") != 0 && !admin_valid_name(name))) {
        admin_error("invalid installation name");
        return false;
    }
    paths->name = admin_strdup(name);
    if (home) paths->suite_home = admin_strdup(home);
    else paths->suite_home = admin_home_directory();
    if (!paths->suite_home || !admin_absolute(paths->suite_home)) {
        admin_error("home must be an absolute path");
        return false;
    }
    override = home ? NULL : getenv("ANANKE_HOME");
    paths->ananke = override && *override ? admin_strdup(override) :
                    admin_format("%s/.ananke", paths->suite_home);
    if (strcmp(name, "default") == 0) {
        paths->attached = true;
        override = home ? NULL : getenv("MOIRAE_PATH");
        paths->moirae = override && *override ? admin_strdup(override) :
                       admin_format("%s/.moirae", paths->suite_home);
        override = home ? NULL : getenv("MOIRAI_PATH");
        paths->moirai = override && *override ? admin_strdup(override) :
                       admin_format("%s/.moirai", paths->suite_home);
    } else {
        int attached = 0;
        char error[512];
        paths->sandbox_root = ananke_dashboard_sandbox_root(paths->ananke, name, &attached,
                                                             error, sizeof error);
        if (!paths->sandbox_root) {
            admin_error("%s", error);
            return false;
        }
        paths->attached = attached != 0;
        paths->moirae = admin_format("%s/moirae", paths->sandbox_root);
        paths->moirai = admin_format("%s/moirai", paths->sandbox_root);
    }
    return paths->name && paths->moirae && paths->moirai && paths->ananke;
}

static void admin_paths_free(AdminPaths *paths) {
    free(paths->suite_home);
    free(paths->moirae);
    free(paths->moirai);
    free(paths->ananke);
    free(paths->name);
    free(paths->sandbox_root);
    memset(paths, 0, sizeof(*paths));
}

static bool admin_parse_nonnegative(const char *text, long maximum, long *number) {
    char *end;
    long value;
    errno = 0;
    if (!text || !*text || (*text == '+' || *text == '-')) return false;
    value = strtol(text, &end, 10);
    if (errno || *end || value < 0 || value > maximum) return false;
    *number = value;
    return true;
}

static char *admin_trim(char *text) {
    char *end;
    while (isspace((unsigned char)*text)) ++text;
    end = text + strlen(text);
    while (end > text && isspace((unsigned char)end[-1])) *--end = '\0';
    return text;
}

static void admin_settings_defaults(AdminSettings *settings) {
    memset(settings, 0, sizeof(*settings));
    settings->proxy_port = 8888;
}

static bool admin_settings_load(const AdminPaths *paths, AdminSettings *settings) {
    char *path = admin_format("%s/settings/%s.toml", paths->ananke, paths->name);
    char *contents, *line, *next;
    char section[32] = "";
    FILE *file;
    if (!path) return false;
    admin_settings_defaults(settings);
    file = fopen(path, "r");
    free(path);
    if (!file) return errno == ENOENT;
    contents = NULL;
    {
        AdminBuffer buffer = {0};
        char block[1024];
        size_t length;
        while ((length = fread(block, 1, sizeof(block), file)) != 0)
            if (!admin_buffer_add(&buffer, block, length)) {
                fclose(file);
                admin_buffer_free(&buffer);
                return false;
            }
        fclose(file);
        contents = buffer.text;
    }
    line = contents;
    while (line && *line) {
        char *equals, *key, *value, *comment;
        next = strchr(line, '\n');
        if (next) *next++ = '\0';
        line = admin_trim(line);
        comment = strchr(line, '#');
        if (comment) *comment = '\0';
        line = admin_trim(line);
        if (!*line) {
            line = next;
            continue;
        }
        if (*line == '[') {
            char *close = strchr(line, ']');
            if (!close) {
                line = next;
                continue;
            }
            *close = '\0';
            snprintf(section, sizeof(section), "%s", line + 1);
            line = next;
            continue;
        }
        equals = strchr(line, '=');
        if (!equals) {
            line = next;
            continue;
        }
        *equals = '\0';
        key = admin_trim(line);
        value = admin_trim(equals + 1);
        if (strcmp(section, "builtin_mcp") == 0) {
            settings->managed = true;
            if (strcmp(value, "true") == 0) {
                if (strcmp(key, "clock") == 0) settings->clock_on = true;
                else if (strcmp(key, "timers") == 0) settings->timers_on = true;
                else if (strcmp(key, "reflection") == 0) settings->reflection_on = true;
            }
        } else if (strcmp(section, "display") == 0 && strcmp(key, "tool_calls") == 0) {
            settings->tool_calls = strcmp(value, "true") == 0;
        } else if (strcmp(section, "memory") == 0) {
            if (strcmp(key, "idle_suspend_seconds") == 0) {
                long number;
                if (admin_parse_nonnegative(value, 86400, &number)) settings->idle = number;
            } else if (strcmp(key, "stop_on_tool_call") == 0) {
                settings->stop_on_tool_call = strcmp(value, "true") == 0;
            } else if (strcmp(key, "stop_on_every_turn") == 0) {
                settings->stop_on_every_turn = strcmp(value, "true") == 0;
            }
        } else if (strcmp(section, "disk") == 0 && strcmp(key, "quota_gib") == 0) {
            char *end;
            double number = strtod(value, &end);
            if (end != value && !*admin_trim(end) && number > 0 && number <= 1000000) {
                settings->quota = number;
                settings->quota_seen = true;
            }
        } else if (strcmp(section, "proxy") == 0 && strcmp(key, "port") == 0) {
            long number;
            if (admin_parse_nonnegative(value, 65535, &number)) settings->proxy_port = number;
        } else if (strcmp(section, "gateway") == 0 && strcmp(key, "allocator") == 0) {
            size_t length = strlen(value);
            if (length >= 2 && value[0] == '"' && value[length - 1] == '"') {
                value[length - 1] = '\0';
                ++value;
            }
            settings->proteus = strcmp(value, "proteus") == 0;
        }
        line = next;
    }
    free(contents);
    return true;
}

static void admin_json_string(AdminBuffer *output, const char *text) {
    const unsigned char *cursor = (const unsigned char *)(text ? text : "");
    admin_buffer_string(output, "\"");
    while (*cursor) {
        char encoded[7];
        if (*cursor == '"' || *cursor == '\\') {
            char pair[2] = {'\\', (char)*cursor};
            admin_buffer_add(output, pair, 2);
        } else if (*cursor == '\n') admin_buffer_string(output, "\\n");
        else if (*cursor == '\r') admin_buffer_string(output, "\\r");
        else if (*cursor == '\t') admin_buffer_string(output, "\\t");
        else if (*cursor < 0x20) {
            snprintf(encoded, sizeof(encoded), "\\u%04x", *cursor);
            admin_buffer_string(output, encoded);
        } else {
            admin_buffer_add(output, (const char *)cursor, 1);
        }
        ++cursor;
    }
    admin_buffer_string(output, "\"");
}

static const char *admin_skip_space(const char *text) {
    while (text && isspace((unsigned char)*text)) ++text;
    return text;
}

static const char *admin_json_value_end(const char *text);

static const char *admin_json_string_end(const char *text) {
    if (!text || *text != '"') return text;
    ++text;
    while (*text) {
        if (*text == '\\') {
            ++text;
            if (*text) ++text;
        } else if (*text == '"') {
            return text + 1;
        } else {
            ++text;
        }
    }
    return text;
}

static const char *admin_json_object_end(const char *text) {
    const char *end;
    if (*text++ != '{') return text;
    for (;;) {
        text = admin_skip_space(text);
        if (*text == '}') return text + 1;
        end = admin_json_string_end(text);
        if (end == text || *end == '\0') return end;
        text = admin_skip_space(end);
        if (*text != ':') return text;
        end = admin_json_value_end(admin_skip_space(text + 1));
        if (*end == '\0') return end;
        text = admin_skip_space(end);
        if (*text == '}') return text + 1;
        if (*text++ != ',') return text;
    }
}

static const char *admin_json_array_end(const char *text) {
    const char *end;
    if (*text++ != '[') return text;
    for (;;) {
        text = admin_skip_space(text);
        if (*text == ']') return text + 1;
        end = admin_json_value_end(text);
        if (*end == '\0') return end;
        text = admin_skip_space(end);
        if (*text == ']') return text + 1;
        if (*text++ != ',') return text;
    }
}

static const char *admin_json_value_end(const char *text) {
    const char *end;
    text = admin_skip_space(text);
    if (!text || !*text) return text;
    if (*text == '"') return admin_json_string_end(text);
    if (*text == '{') return admin_json_object_end(text);
    if (*text == '[') return admin_json_array_end(text);
    end = text;
    while (*end && !isspace((unsigned char)*end) && !strchr(",}]", *end)) ++end;
    return end;
}

static char *admin_json_decode_string(const char *start, const char *end) {
    AdminBuffer buffer = {0};
    const char *cursor;
    if (end <= start + 1 || start[0] != '"' || end[-1] != '"') return NULL;
    for (cursor = start + 1; cursor < end - 1; ++cursor) {
        if (*cursor == '\\') {
            char value = '\0';
            ++cursor;
            if (cursor >= end - 1) break;
            if (*cursor == 'n') value = '\n';
            else if (*cursor == 'r') value = '\r';
            else if (*cursor == 't') value = '\t';
            else value = *cursor;
            if (!admin_buffer_add(&buffer, &value, 1)) {
                admin_buffer_free(&buffer);
                return NULL;
            }
        } else if (!admin_buffer_add(&buffer, cursor, 1)) {
            admin_buffer_free(&buffer);
            return NULL;
        }
    }
    if (!buffer.text && !admin_buffer_string(&buffer, "")) return NULL;
    return buffer.text;
}

static char *admin_json_member(const char *json, const char *key) {
    const char *cursor = admin_skip_space(json);
    size_t key_length = strlen(key);
    if (!cursor || *cursor != '{') return NULL;
    ++cursor;
    for (;;) {
        const char *end;
        cursor = admin_skip_space(cursor);
        if (*cursor == '}') return NULL;
        end = admin_json_string_end(cursor);
        if (end == cursor || ((size_t)(end - cursor - 2) == key_length &&
            strncmp(cursor + 1, key, key_length) == 0)) {
            cursor = admin_skip_space(end);
            if (*cursor == ':') {
                const char *value = admin_skip_space(cursor + 1);
                const char *value_end = admin_json_value_end(value);
                return admin_json_decode_string(value, value_end);
            }
        }
        cursor = admin_skip_space(end);
        if (*cursor != ':') return NULL;
        cursor = admin_json_value_end(admin_skip_space(cursor + 1));
        cursor = admin_skip_space(cursor);
        if (*cursor == '}') return NULL;
        if (*cursor++ != ',') return NULL;
    }
}

static bool admin_json_models_has(const char *json, const char *model) {
    const char *cursor = strstr(json, "\"models\"");
    const char *start, *end;
    size_t model_length = strlen(model);
    if (!cursor) return false;
    cursor = strchr(cursor, ':');
    if (!cursor) return false;
    start = admin_skip_space(cursor + 1);
    if (*start != '{') return false;
    end = admin_json_object_end(start);
    cursor = start + 1;
    while (cursor < end) {
        cursor = admin_skip_space(cursor);
        const char *key_end = admin_json_string_end(cursor);
        if (key_end == cursor || key_end > end) return false;
        if ((size_t)(key_end - cursor - 2) == model_length &&
            strncmp(cursor + 1, model, model_length) == 0) return true;
        cursor = admin_skip_space(key_end);
        if (*cursor != ':') return false;
        cursor = admin_json_value_end(admin_skip_space(cursor + 1));
        cursor = admin_skip_space(cursor);
        if (*cursor == '}') break;
        if (*cursor++ != ',') return false;
    }
    return false;
}

static char *admin_discover(const char *moirai, const char *moirae) {
    int pipes[2];
    pid_t child;
    AdminBuffer output = {0};
    char block[4096];
    ssize_t length;
    int status;
    if (pipe(pipes) != 0) return NULL;
    posix_spawn_file_actions_t actions;
    posix_spawnattr_t attributes;
    char *const arguments[] = {(char *)moirai, "--discover", "--prefix", (char *)moirae, NULL};
    if (posix_spawn_file_actions_init(&actions) ||
        posix_spawnattr_init(&attributes)) {
        close(pipes[0]);
        close(pipes[1]);
        return NULL;
    }
    posix_spawn_file_actions_addclose(&actions, pipes[0]);
    posix_spawn_file_actions_adddup2(&actions, pipes[1], STDOUT_FILENO);
    posix_spawn_file_actions_addclose(&actions, pipes[1]);
    int spawn_error = posix_spawn(&child, moirai, &actions, &attributes, arguments, environ);
    posix_spawn_file_actions_destroy(&actions);
    posix_spawnattr_destroy(&attributes);
    if (spawn_error) {
        close(pipes[0]);
        close(pipes[1]);
        return NULL;
    }
    close(pipes[1]);
    while ((length = read(pipes[0], block, sizeof(block))) > 0)
        if (!admin_buffer_add(&output, block, (size_t)length)) {
            close(pipes[0]);
            waitpid(child, NULL, 0);
            admin_buffer_free(&output);
            return NULL;
        }
    close(pipes[0]);
    if (waitpid(child, &status, 0) != child || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        admin_buffer_free(&output);
        return NULL;
    }
    if (!output.text && !admin_buffer_string(&output, "")) return NULL;
    return output.text;
}

static char *admin_add_default_model(char *json, const char *model) {
    const char *key = admin_skip_space(json);
    char *found, *result = NULL;
    const char *member = "\"default_model\"";
    size_t before, after, needed;
    if (*key != '{') return NULL;
    found = strstr(json, member);
    if (found) {
        char *colon = strchr(found + strlen(member), ':');
        const char *end;
        if (!colon) return NULL;
        end = admin_json_value_end(admin_skip_space(colon + 1));
        before = (size_t)(colon + 1 - json);
        after = (size_t)(end - json);
        needed = strlen(json) + strlen(model) + 3 - (after - before);
        result = malloc(needed + 1);
        if (!result) return NULL;
        snprintf(result, needed + 1, "%.*s\"%s\"%s", (int)before, json, model, json + after);
        return result;
    }

    before = strlen(json);
    if (before > 2 && json[before - 2] == '}') {
        --before;
        result = admin_format("%.*s,\"default_model\":\"%s\"%s", (int)before, json, model, json + before);
    }
    return result;
}

static int admin_gateway_models_json(const AdminPaths *paths) {
    char *gateway = admin_format("%s/bin/moirai", paths->moirai);
    char *discovery = gateway ? admin_discover(gateway, paths->moirae) : NULL;
    char *default_model = admin_json_member(discovery, "default_model");
    const char *cursor, *end;
    AdminBuffer output = {0};
    int result = 1;
    free(gateway);
    if (!discovery || !(cursor = strstr(discovery, "\"models\""))) {
        admin_error("cannot discover installed models");
        goto done;
    }
    cursor = strchr(cursor, ':');
    cursor = cursor ? admin_skip_space(cursor + 1) : NULL;
    if (!cursor || *cursor != '{') {
        admin_error("model discovery returned an invalid models object");
        goto done;
    }
    end = admin_json_value_end(cursor);
    if (*end == '\0') {
        admin_error("model discovery returned an incomplete models object");
        goto done;
    }
    admin_buffer_string(&output, "{\"default\":");
    admin_buffer_json_string(&output, default_model ? default_model : "");
    admin_buffer_string(&output, ",\"models\":[");
    cursor = admin_skip_space(cursor + 1);
    bool comma = false;
    while (cursor < end && *cursor != '}') {
        const char *key_end = admin_json_string_end(cursor);
        if (key_end == cursor) {
            admin_error("model discovery returned an invalid model name near byte %zu",
                        (size_t)(cursor - discovery));
            goto done;
        }
        if (comma) admin_buffer_add(&output, ",", 1);
        admin_buffer_add(&output, cursor, (size_t)(key_end - cursor));
        comma = true;
        cursor = admin_skip_space(key_end);
        if (*cursor != ':') {
            admin_error("model discovery returned an invalid value for model at byte %zu",
                        (size_t)(key_end - discovery));
            goto done;
        }
        cursor = admin_json_value_end(admin_skip_space(cursor + 1));
        cursor = admin_skip_space(cursor);
        if (*cursor == ',') cursor = admin_skip_space(cursor + 1);
    }
    if (cursor != end && *cursor != '}') {
        admin_error("model discovery returned an invalid model list");
        goto done;
    }
    admin_buffer_string(&output, "]}\n");
    fwrite(output.text, 1, output.length, stdout);
    result = 0;
done:
    free(default_model);
    free(discovery);
    admin_buffer_free(&output);
    return result;
}

static void admin_disk_json(AdminBuffer *output, const AnankeDiskResult *result) {
    char number[32];
    admin_buffer_string(output, "{\"quota\":");
    snprintf(number, sizeof number, "%llu", (unsigned long long)result->quota);
    admin_buffer_string(output, number);
    admin_buffer_string(output, ",\"before\":");
    snprintf(number, sizeof number, "%llu", (unsigned long long)result->before);
    admin_buffer_string(output, number);
    admin_buffer_string(output, ",\"after\":");
    snprintf(number, sizeof number, "%llu", (unsigned long long)result->after);
    admin_buffer_string(output, number);
    admin_buffer_string(output, ",\"caches\":[");
    admin_buffer_string(output, result->caches ? result->caches : "");
    admin_buffer_string(output, "],\"archived\":[");
    admin_buffer_string(output, result->archived ? result->archived : "");
    admin_buffer_string(output, "],\"skipped\":{");
    admin_buffer_string(output, result->skipped ? result->skipped : "");
    admin_buffer_string(output, "},\"over\":");
    snprintf(number, sizeof number, "%llu",
             (unsigned long long)(result->after > result->quota ? result->after - result->quota : 0));
    admin_buffer_string(output, number);
    admin_buffer_string(output, "}");
}

static int admin_disk_collect(const AdminPaths *paths) {
    AdminSettings settings;
    AnankeDiskResult result;
    AdminBuffer output = {0};
    char error[512];
    if (!admin_settings_load(paths, &settings)) {
        admin_error("cannot read settings");
        return 1;
    }
    if (!settings.quota_seen || settings.quota <= 0) {
        admin_error("%s has no disk quota; set one first", paths->name);
        return 1;
    }
    uint64_t quota = (uint64_t)(settings.quota * 1024.0 * 1024.0 * 1024.0);
    if (ananke_dashboard_disk_collect(paths->ananke, paths->name, paths->moirae, paths->moirai,
                                      quota, 0, &result, error, sizeof error)) {
        admin_error("%s", error);
        return 1;
    }
    admin_disk_json(&output, &result);
    admin_buffer_string(&output, "\n");
    fputs(output.text, stdout);
    admin_buffer_free(&output);
    ananke_dashboard_disk_free(&result);
    return 0;
}

static int admin_sessions_json(const AdminPaths *paths, size_t limit) {
    if (strcmp(paths->name, "default") && !paths->attached) {
        admin_error("%s is not attached", paths->name);
        return 1;
    }
    char error[512];
    char *reply = ananke_dashboard_conversations(paths->moirai, limit, error, sizeof error);
    if (!reply) {
        admin_error("%s", error);
        return 1;
    }
    puts(reply);
    free(reply);
    return 0;
}

static int admin_session_prompt_command(const AdminPaths *paths, int action_count,
                                        char **actions) {
    char error[512];
    if (action_count < 2 || (strcmp(actions[1], "get") &&
                            strcmp(actions[1], "set") &&
                            strcmp(actions[1], "clear"))) {
        admin_error("session-prompt requires ID and get, set, or clear");
        return 2;
    }
    const char *id = actions[0], *action = actions[1];
    if (!strcmp(action, "get")) {
        char *text = ananke_dashboard_session_prompt(paths->moirai, id, error, sizeof error);
        if (!text) { admin_error("%s", error); return 1; }
        fputs(text, stdout);
        free(text);
        return 0;
    }
    const char *text = "";
    char *owned = NULL;
    if (!strcmp(action, "set")) {
        if (action_count == 4 && !strcmp(actions[2], "--text")) text = actions[3];
        else if (action_count == 4 && !strcmp(actions[2], "--file")) {
            int descriptor = open(actions[3], O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
            struct stat metadata;
            owned = malloc(ADMIN_MAX_PROMPT + 2);
            if (!owned || descriptor < 0 || fstat(descriptor, &metadata) ||
                !S_ISREG(metadata.st_mode) || metadata.st_size < 0 ||
                metadata.st_size > ADMIN_MAX_PROMPT) {
                if (descriptor >= 0) close(descriptor);
                free(owned);
                admin_error("cannot read %s as a system prompt", actions[3]);
                return 1;
            }
            size_t used = 0, total = (size_t)metadata.st_size;
            while (used < total) {
                ssize_t count = read(descriptor, owned + used, total - used);
                if (count < 0 && errno == EINTR) continue;
                if (count <= 0) {
                    close(descriptor);
                    free(owned);
                    admin_error("cannot read %s", actions[3]);
                    return 1;
                }
                used += (size_t)count;
            }
            close(descriptor);
            owned[total] = '\0';
            if (memchr(owned, '\0', total)) {
                free(owned);
                admin_error("system prompt contains NUL");
                return 1;
            }
            text = owned;
        } else if (action_count == 2) {
            owned = malloc(ADMIN_MAX_PROMPT + 2);
            if (!owned) { admin_error("cannot allocate system prompt"); return 1; }
            size_t length = fread(owned, 1, ADMIN_MAX_PROMPT + 1, stdin);
            if (ferror(stdin)) { free(owned); admin_error("cannot read system prompt"); return 1; }
            owned[length] = '\0';
            if (length > ADMIN_MAX_PROMPT || memchr(owned, '\0', length)) {
                free(owned);
                admin_error("system prompt must be valid UTF-8 and at most 65536 bytes");
                return 1;
            }
            text = owned;
        } else {
            admin_error("invalid session prompt arguments");
            return 2;
        }
    } else if (action_count != 2) {
        admin_error("clear takes no text source");
        return 2;
    }
    int changed = ananke_dashboard_session_prompt_set(paths->moirai, id, text, error, sizeof error);
    free(owned);
    if (changed < 0) { admin_error("%s", error); return 1; }
    if (changed) puts("system prompt changed");
    else puts("system prompt unchanged");
    return 0;
}

typedef struct {
    char phase[32], message[512], label[512], error[1024];
    char phases[16][32];
    size_t phase_count, current_phase;
    unsigned long long current, total;
    double seconds, started, elapsed;
    bool finished, cancelled;
} AdminInstallState;

static volatile sig_atomic_t admin_install_cancelled;

static void admin_install_signal(int signal_number) {
    (void)signal_number;
    admin_install_cancelled = 1;
}

static double admin_monotonic(void) {
    struct timespec value;
    clock_gettime(CLOCK_MONOTONIC, &value);
    return (double)value.tv_sec + (double)value.tv_nsec / 1000000000.0;
}

static const char *admin_phase_name(const char *phase) {
    if (!strcmp(phase, "metadata")) return "downloading metadata";
    if (!strcmp(phase, "vocabulary")) return "converting the vocabulary";
    if (!strcmp(phase, "weights")) return "streaming FP16 weights";
    if (!strcmp(phase, "weights_q4_k_m")) return "streaming Q4_K_M weights";
    if (!strcmp(phase, "vision")) return "streaming the vision tower";
    if (!strcmp(phase, "quantize")) return "making Q4_K_M";
    if (!strcmp(phase, "finish")) return "finishing";
    return phase;
}

static double admin_phase_share(const char *phase) {
    if (!strcmp(phase, "metadata") || !strcmp(phase, "vocabulary")) return 1;
    if (!strcmp(phase, "weights") || !strcmp(phase, "weights_q4_k_m")) return 70;
    if (!strcmp(phase, "vision")) return 3;
    if (!strcmp(phase, "quantize")) return 25;
    return 1;
}

static void admin_install_state_json(AdminInstallState *state) {
    AdminBuffer output = {0};
    char number[64];
    double before = 0, share = 0, total_shares = 0;
    for (size_t i = 0; i < state->phase_count; ++i) {
        double weight = admin_phase_share(state->phases[i]);
        if (i < state->current_phase) before += weight;
        total_shares += weight;
        if (i == state->current_phase) share = weight;
    }
    double fraction = state->total ? (double)state->current / (double)state->total : 0;
    if (fraction > 1) fraction = 1;
    double overall = state->finished ? 1 : total_shares ?
                    (before + share * fraction) / total_shares : 0;
    admin_buffer_string(&output, "{\"phase\":");
    admin_json_string(&output, state->phase);
    admin_buffer_string(&output, ",\"phase_name\":");
    admin_json_string(&output, admin_phase_name(state->phase));
    admin_buffer_string(&output, ",\"step\":");
    snprintf(number, sizeof number, "%lu", (unsigned long)(state->phase_count ? state->current_phase + 1 : 0));
    admin_buffer_string(&output, number);
    admin_buffer_string(&output, ",\"steps\":");
    snprintf(number, sizeof number, "%lu", (unsigned long)state->phase_count);
    admin_buffer_string(&output, number);
    admin_buffer_string(&output, ",\"message\":");
    admin_json_string(&output, state->message);
    admin_buffer_string(&output, ",\"label\":");
    admin_json_string(&output, state->label);
    admin_buffer_string(&output, ",\"current\":");
    snprintf(number, sizeof number, "%llu", state->current);
    admin_buffer_string(&output, number);
    admin_buffer_string(&output, ",\"total\":");
    snprintf(number, sizeof number, "%llu", state->total);
    admin_buffer_string(&output, number);
    admin_buffer_string(&output, ",\"fraction\":");
    snprintf(number, sizeof number, "%.9f", fraction);
    admin_buffer_string(&output, number);
    admin_buffer_string(&output, ",\"overall\":");
    snprintf(number, sizeof number, "%.9f", overall);
    admin_buffer_string(&output, number);
    admin_buffer_string(&output, ",\"seconds\":");
    snprintf(number, sizeof number, "%.9f", state->seconds);
    admin_buffer_string(&output, number);
    admin_buffer_string(&output, ",\"elapsed\":");
    snprintf(number, sizeof number, "%.9f", admin_monotonic() - state->started);
    admin_buffer_string(&output, number);
    admin_buffer_string(&output, ",\"error\":");
    admin_json_string(&output, state->error);
    admin_buffer_string(&output, ",\"finished\":");
    admin_buffer_string(&output, state->finished ? "true" : "false");
    admin_buffer_string(&output, ",\"cancelled\":");
    admin_buffer_string(&output, state->cancelled ? "true" : "false");
    admin_buffer_string(&output, "}\n");
    fputs(output.text, stdout);
    fflush(stdout);
    admin_buffer_free(&output);
}

static void admin_install_event(AdminInstallState *state, const char *line) {
    JVal *value = json_parse_str(line);
    const char *event = json_str(json_get(value, "event"));
    if (!event) { json_free(value); return; }
    if (!strcmp(event, "plan")) {
        const JVal *phases = json_get(value, "phases");
        state->phase_count = 0;
        if (phases && phases->type == J_ARR) for (size_t i = 0; i < phases->count &&
                                                state->phase_count < 16; ++i) {
            const char *phase = json_str(phases->items[i]);
            if (phase) snprintf(state->phases[state->phase_count++], sizeof state->phases[0], "%s", phase);
        }
    } else if (!strcmp(event, "phase")) {
        const char *phase = json_str(json_get(value, "phase"));
        const char *message = json_str(json_get(value, "message"));
        if (phase) {
            snprintf(state->phase, sizeof state->phase, "%s", phase);
            for (size_t i = 0; i < state->phase_count; ++i)
                if (!strcmp(state->phases[i], phase)) state->current_phase = i;
        }
        snprintf(state->message, sizeof state->message, "%s", message ? message : "");
        state->current = state->total = 0;
        state->label[0] = '\0';
    } else if (!strcmp(event, "progress")) {
        const char *label = json_str(json_get(value, "label"));
        const JVal *current = json_get(value, "current"), *total = json_get(value, "total");
        snprintf(state->label, sizeof state->label, "%s", label ? label : "");
        state->current = current && current->type == J_NUM ? (unsigned long long)current->num : 0;
        state->total = total && total->type == J_NUM ? (unsigned long long)total->num : 0;
    } else if (!strcmp(event, "heartbeat")) {
        const JVal *seconds = json_get(value, "seconds");
        state->seconds = seconds && seconds->type == J_NUM ? seconds->num : 0;
    } else if (!strcmp(event, "error")) {
        const char *message = json_str(json_get(value, "message"));
        snprintf(state->error, sizeof state->error, "%s", message ? message : "installation failed");
    } else if (!strcmp(event, "done")) state->finished = true;
    json_free(value);
    admin_install_state_json(state);
}

static bool admin_install_complete_line(char **pending, size_t *used, size_t *capacity,
                                        AdminInstallState *state) {
    char *newline;
    while ((newline = memchr(*pending, '\n', *used))) {
        *newline = '\0';
        admin_install_event(state, *pending);
        size_t consumed = (size_t)(newline - *pending) + 1;
        memmove(*pending, newline + 1, *used - consumed);
        *used -= consumed;
    }
    (void)capacity;
    return true;
}

static int admin_install(const AdminPaths *paths, const char *model,
                         const char *accept, char *const precisions[], size_t precision_count,
                         const char *quantizer, bool force) {
    char *installer = admin_format("%s/bin/ananke-aot-install", paths->moirai);
    char *arguments[32];
    size_t argc = 0;
    int out_pipe[2], err_pipe[2], status = 0, spawn_error;
    pid_t child;
    posix_spawn_file_actions_t actions;
    posix_spawnattr_t attributes;
    AdminInstallState state = {0};
    char stdout_pending[65536] = "", stderr_pending[65536] = "", error_last[1024] = "";
    size_t stdout_used = 0, stderr_used = 0;
    if (!installer || !admin_executable(installer)) {
        admin_error("native installer is not installed under %s/bin", paths->moirai);
        free(installer);
        return 1;
    }
    if (strcmp(model, "qwen3.8-27b") && strcmp(model, "qwen3.8-27b-512k-q4_k_m") &&
        strcmp(model, "qwen3.8-27b-512k-kivi8-g128-q4_k_m") &&
        strcmp(model, "all-MiniLM-L6-v2") &&
        strcmp(model, "granite-4.2-30b-512k-q4_k_m") &&
        strcmp(model, "granite-4.2-30b-512k-kivi8-g128-q4_k_m") &&
        strcmp(model, MUSE_MODEL) && strcmp(model, MUSE_KIVI_MODEL) && strcmp(model, MUSE_W4A8_MODEL)) {
        admin_error("the native installer supports qwen3.8-27b, qwen3.8-27b-512k-q4_k_m, "
                    "qwen3.8-27b-512k-kivi8-g128-q4_k_m, "
                    "granite-4.2-30b-512k-q4_k_m, granite-4.2-30b-512k-kivi8-g128-q4_k_m, "
                    MUSE_MODEL ", " MUSE_KIVI_MODEL ", " MUSE_W4A8_MODEL ", "
                    "and all-MiniLM-L6-v2");
        free(installer);
        return 2;
    }
    const char *license = "apache-2.0";
    if (!accept || strcmp(accept, license)) {
        admin_error("the %s license of %s has not been accepted", license, model);
        free(installer);
        return 2;
    }
    arguments[argc++] = installer;
    arguments[argc++] = (char *)model;
    arguments[argc++] = "--prefix";
    arguments[argc++] = paths->moirae;
    arguments[argc++] = "--accept-license";
    arguments[argc++] = (char *)license;
    arguments[argc++] = "--progress-json";
    for (size_t i = 0; i < precision_count && argc < 28; ++i) {
        arguments[argc++] = "--precision";
        arguments[argc++] = precisions[i];
    }
    if (quantizer && argc < 30) {
        arguments[argc++] = "--quantizer";
        arguments[argc++] = (char *)quantizer;
    }
    if (force && argc < 31) arguments[argc++] = "--force";
    arguments[argc] = NULL;
    if (pipe(out_pipe) || pipe(err_pipe)) {
        admin_error("cannot open installer pipes");
        free(installer);
        return 1;
    }
    spawn_error = posix_spawn_file_actions_init(&actions);
    if (!spawn_error) spawn_error = posix_spawnattr_init(&attributes);
    if (!spawn_error) spawn_error = posix_spawn_file_actions_addclose(&actions, out_pipe[0]);
    if (!spawn_error) spawn_error = posix_spawn_file_actions_addclose(&actions, err_pipe[0]);
    if (!spawn_error) spawn_error = posix_spawn_file_actions_adddup2(&actions, out_pipe[1], STDOUT_FILENO);
    if (!spawn_error) spawn_error = posix_spawn_file_actions_adddup2(&actions, err_pipe[1], STDERR_FILENO);
    if (!spawn_error) spawn_error = posix_spawn_file_actions_addclose(&actions, out_pipe[1]);
    if (!spawn_error) spawn_error = posix_spawn_file_actions_addclose(&actions, err_pipe[1]);
    if (!spawn_error) spawn_error = posix_spawnattr_setflags(&attributes, POSIX_SPAWN_SETPGROUP);
    if (!spawn_error) spawn_error = posix_spawnattr_setpgroup(&attributes, 0);
    if (!spawn_error) spawn_error = posix_spawn(&child, installer, &actions, &attributes, arguments, environ);
    posix_spawn_file_actions_destroy(&actions);
    posix_spawnattr_destroy(&attributes);
    close(out_pipe[1]); close(err_pipe[1]);
    if (spawn_error) {
        close(out_pipe[0]); close(err_pipe[0]); free(installer);
        admin_error("cannot start installer: %s", strerror(spawn_error));
        return 1;
    }
    state.started = admin_monotonic();
    admin_install_cancelled = 0;
    signal(SIGINT, admin_install_signal);
    signal(SIGTERM, admin_install_signal);
    int out_open = 1, err_open = 1;
    while (out_open || err_open) {
        if (admin_install_cancelled) {
            state.cancelled = true;
            kill(-child, SIGTERM);
        }
        struct pollfd descriptors[] = {{out_pipe[0], out_open ? POLLIN : 0, 0},
                                       {err_pipe[0], err_open ? POLLIN : 0, 0}};
        int ready = poll(descriptors, 2, 100);
        if (ready < 0 && errno == EINTR) continue;
        if (ready < 0) break;
        if (ready > 0 && descriptors[0].revents) {
            ssize_t count = read(out_pipe[0], stdout_pending + stdout_used,
                                 sizeof stdout_pending - stdout_used - 1);
            if (count > 0) {
                stdout_used += (size_t)count;
                stdout_pending[stdout_used] = '\0';
                char *pending = stdout_pending;
                size_t capacity = sizeof stdout_pending;
                admin_install_complete_line(&pending, &stdout_used, &capacity, &state);
            } else { out_open = 0; close(out_pipe[0]); }
        }
        if (ready > 0 && descriptors[1].revents) {
            ssize_t count = read(err_pipe[0], stderr_pending + stderr_used,
                                 sizeof stderr_pending - stderr_used - 1);
            if (count > 0) {
                stderr_used += (size_t)count;
                char *newline;
                while ((newline = memchr(stderr_pending, '\n', stderr_used))) {
                    *newline = '\0';
                    snprintf(error_last, sizeof error_last, "%s", stderr_pending);
                    size_t consumed = (size_t)(newline - stderr_pending) + 1;
                    memmove(stderr_pending, newline + 1, stderr_used - consumed);
                    stderr_used -= consumed;
                }
            } else { err_open = 0; close(err_pipe[0]); }
        }
    }
    if (waitpid(child, &status, 0) != child) status = -1;
    if (stderr_used) snprintf(error_last, sizeof error_last, "%.*s",
                              (int)stderr_used, stderr_pending);
    if (!WIFEXITED(status) || WEXITSTATUS(status)) {
        if (admin_install_cancelled) state.cancelled = true;
        if (!state.cancelled && !*state.error)
            snprintf(state.error, sizeof state.error, "the installer exited with status %d%s",
                     WIFEXITED(status) ? WEXITSTATUS(status) : -1,
                     *error_last ? error_last : "");
    } else state.finished = true;
    admin_install_state_json(&state);
    free(installer);
    if (state.cancelled) return 130;
    return state.error[0] ? 1 : 0;
}

typedef struct {
    const char *name, *repo, *revision, *license, *family, *asset_model, *kind;
    uint64_t download, fp16, q4, vision, reserve;
} AdminModelCatalog;

#define GRANITE_30B_PROFILE(id, gib) \
    {id, "ibm-granite/granite-4.2-30b", \
     "9e668ce1c538387ef24d3644e9b0606647762636", "apache-2.0", \
     "granite-4.2/30b", "granite-4.2-30b", "granite42", \
     58553607904ULL, 58554646528ULL, 17717919744ULL, 0, (gib) * (1ULL << 30)}

#define MUSE_PROFILE(id, gib) \
    {id, "meta-models/Muse-Glimmer-1.5-30B-GGUF", \
     "916bf4e6737f6e99751310a7d4c569f21da516aa", "apache-2.0", \
     MUSE_MODEL, MUSE_MODEL, "muse", 17350567200ULL, 0, \
     MUSE_OFFICIAL_TEXT_AOT_SIZE, MUSE_OFFICIAL_VISION_AOT_SIZE, (gib) * (1ULL << 30)}

static const AdminModelCatalog ADMIN_MODELS[] = {
    {"qwen3.8-27b", "Qwen/Qwen3.8-27B",
     "37561816e66b5b9153b1b64c10968c18c1e6f4a0", "apache-2.0",
     "qwen3.8-27b", "qwen3.8-27b", "qwen35",
     55586107015ULL, 53801746432ULL, 16250716160ULL, 925433856ULL,
     5ULL * 1024ULL * 1024ULL * 1024ULL},
    {"qwen3.8-27b-512k-q4_k_m", "Qwen/Qwen3.8-27B",
     "37561816e66b5b9153b1b64c10968c18c1e6f4a0", "apache-2.0",
     "qwen3.8-27b", "qwen3.8-27b", "qwen35",
     55586107015ULL, 53801746432ULL, 16250716160ULL, 925433856ULL,
     33ULL * 1024ULL * 1024ULL * 1024ULL},
    {"qwen3.8-27b-512k-kivi8-g128-q4_k_m", "Qwen/Qwen3.8-27B",
     "37561816e66b5b9153b1b64c10968c18c1e6f4a0", "apache-2.0",
     "qwen3.8-27b", "qwen3.8-27b", "qwen35",
     55586107015ULL, 53801746432ULL, 16250716160ULL, 925433856ULL,
     18ULL * 1024ULL * 1024ULL * 1024ULL},
    {"all-MiniLM-L6-v2", "sentence-transformers/all-MiniLM-L6-v2",
     "1110a243fdf4706b3f48f1d95db1a4f5529b4d41", "apache-2.0",
     "all-MiniLM-L6-v2", "all-MiniLM-L6-v2", "small",
     0, 0, 0, 0, 0},
    GRANITE_30B_PROFILE("granite-4.2-30b-512k-q4_k_m", 70),
    GRANITE_30B_PROFILE("granite-4.2-30b-512k-kivi8-g128-q4_k_m", 79),
    MUSE_PROFILE(MUSE_MODEL, 19),
    MUSE_PROFILE(MUSE_KIVI_MODEL, 13),
    MUSE_PROFILE(MUSE_W4A8_MODEL, 19),
};

static const AdminModelCatalog *admin_catalog_entry(const char *name) {
    for (size_t i = 0; i < sizeof ADMIN_MODELS / sizeof ADMIN_MODELS[0]; ++i)
        if (!strcmp(name, ADMIN_MODELS[i].name)) return &ADMIN_MODELS[i];
    return NULL;
}

static bool admin_file_exists(const char *path) {
    struct stat metadata;
    return stat(path, &metadata) == 0 && S_ISREG(metadata.st_mode);
}

static bool admin_runtime_available(const AdminPaths *paths, const AdminModelCatalog *item) {
    const bool muse = !strcmp(item->kind, "muse");
    const bool qwen = !strcmp(item->kind, "qwen35");
    const char *profile;
    if (qwen)
        profile = "qwen3.8-27b-512k-kivi8-g128/q4_k_m";
    else if (muse)
        profile = !strcmp(item->name, MUSE_KIVI_MODEL) ? MUSE_KIVI_PROFILE "/q4_k" :
                  !strcmp(item->name, MUSE_W4A8_MODEL) ? MUSE_W4A8_PROFILE "/q4_k" : MUSE_MODEL "/q4_k";
    else
        profile = !strcmp(item->name, "granite-4.2-30b-512k-kivi8-g128-q4_k_m")
            ? "granite-4.2/30b-512k-kivi8-g128" : "granite-4.2/30b-512k";
    const char *files[] = {
        qwen ? "qwen3_5_session_create" : muse ? "muse_session_create" : "granite_session_create",
        qwen ? "qwen3_5_input_frontend" : muse ? "muse_input_frontend" : "granite_input_frontend",
        qwen ? "qwen3_5_output_frontend" : muse ? "muse_output_frontend" : "granite_output_frontend",
        qwen ? "qwen3_5_shutdown" : muse ? "muse_shutdown" : "granite_shutdown",
        qwen ? "qwen3_5_backend" : muse ? "muse_glimmer_backend" : "q4_k_m/granite_backend",
        qwen ? "qwen3_5_kernels.metallib" : muse ? "muse_glimmer_kernels.metallib" : "q4_k_m/granite_kernels.metallib"
    };
    for (size_t i = 0; i < sizeof files / sizeof files[0]; ++i) {
        char *path = admin_format("%s/bin/%s/%s", paths->moirae, profile, files[i]);
        bool available = path && (i == 5 ? admin_file_exists(path) : admin_executable(path));
        free(path);
        if (!available) return false;
    }
    return true;
}

static bool admin_muse_digest_current(
    const char *manifest, const char *key, const char *expected) {
    if (!manifest || !admin_file_exists(manifest)) return false;
    char *text = admin_read_file(manifest, 64 * 1024);
    JVal *record = json_parse_str(text);
    const char *digest = json_str(json_get(record, key));
    bool current = digest && !strcmp(digest, expected);
    json_free(record);
    free(text);
    return current;
}

static uint64_t admin_free_bytes(const char *path) {
    struct statvfs volume;
    char *probe = admin_strdup(path);
    if (!probe) return 0;
    while (*probe && statvfs(probe, &volume)) {
        char *slash = strrchr(probe, '/');
        if (!slash) break;
        if (slash == probe) { probe[1] = '\0'; break; }
        *slash = '\0';
    }
    int error = statvfs(probe, &volume);
    free(probe);
    return error ? 0 : (uint64_t)volume.f_bavail * (uint64_t)volume.f_frsize;
}

static uint64_t admin_physical_memory(void) {
    long pages = sysconf(_SC_PHYS_PAGES), size = sysconf(_SC_PAGE_SIZE);
    return pages > 0 && size > 0 ? (uint64_t)pages * (uint64_t)size : 0;
}

static void admin_model_catalog_json(AdminBuffer *output, const AdminPaths *paths) {
    admin_buffer_string(output, "[");
    for (size_t i = 0; i < sizeof ADMIN_MODELS / sizeof ADMIN_MODELS[0]; ++i) {
        const AdminModelCatalog *item = &ADMIN_MODELS[i];
        bool q4_only = !strcmp(item->name, "qwen3.8-27b-512k-q4_k_m") ||
                       !strcmp(item->name, "qwen3.8-27b-512k-kivi8-g128-q4_k_m");
        bool is_muse = !strcmp(item->kind, "muse");
        const char *weights_name = is_muse ?
            "muse_glimmer_weights_aot.bin" :
            !strcmp(item->kind, "granite42") ?
            "qwen_weights_aot.bin" : "qwen3_5_weights_aot.bin";
        char *fp16 = !strcmp(item->kind, "small") ? NULL :
            admin_format("%s/bin/%s/fp16/%s",
                         paths->moirae, item->family, weights_name);
        char *q4 = !strcmp(item->kind, "small") ? NULL : is_muse ?
            admin_format("%s/bin/%s/q4_k/%s",
                         paths->moirae, item->family, weights_name) :
            admin_format("%s/bin/%s/q4_k_m/%s",
                         paths->moirae, item->family, weights_name);
        char *manifest = admin_format("%s/models/%s/aot-manifest.json",
                                      paths->moirae, item->asset_model);
        bool has_fp16 = fp16 && admin_file_exists(fp16);
        bool has_q4 = q4 && admin_file_exists(q4);
        if (i) admin_buffer_string(output, ",");
        admin_buffer_string(output, "{\"name\":");
        admin_json_string(output, item->name);
        if (is_muse || !strcmp(item->kind, "granite42") ||
            !strcmp(item->name, "qwen3.8-27b-512k-kivi8-g128-q4_k_m")) {
            admin_buffer_string(output, ",\"runtime_available\":");
            admin_buffer_string(output,
                admin_runtime_available(paths, item) ? "true" : "false");
        }
        admin_buffer_string(output, ",\"kind\":");
        admin_json_string(output,
            !strcmp(item->kind, "granite42") ? "sharded" :
            is_muse ? "gguf" : item->kind);
        admin_buffer_string(output, ",\"repo_id\":");
        admin_json_string(output, item->repo);
        admin_buffer_string(output, ",\"revision\":");
        admin_json_string(output, item->revision);
        admin_buffer_string(output, ",\"license\":");
        admin_json_string(output, item->license);
        admin_buffer_string(output, ",\"license_url\":\"https://www.apache.org/licenses/LICENSE-2.0\",\"repo_url\":");
        char repo[512];
        snprintf(repo, sizeof repo, "https://huggingface.co/%s", item->repo);
        admin_json_string(output, repo);
        admin_buffer_string(output, ",\"installed\":[");
        bool first = true;
        if (!strcmp(item->kind, "qwen35")) {
            if (!q4_only && has_fp16) admin_buffer_string(output, "\"fp16\""), first = false;
            if (has_q4) { if (!first) admin_buffer_string(output, ","); admin_buffer_string(output, "\"q4_k_m\""); }
        } else if (!strcmp(item->kind, "granite42")) {
            if (has_q4) admin_buffer_string(output, "\"q4_k_m\"");
        } else if (is_muse) {
            char *vision = admin_format(
                "%s/bin/%s/muse_glimmer_vision_aot.bin",
                paths->moirae, item->family);
            char *vocabulary = admin_format(
                "%s/bin/%s/muse_vocab_aot.bin",
                paths->moirae, item->family);
            char *controls = admin_format(
                "%s/models/%s/muse_tokens.c",
                paths->moirae, item->asset_model);
            char *tokenizer = admin_format(
                "%s/models/%s/tokenizer.json",
                paths->moirae, item->asset_model);
            if (has_q4 && vision && vocabulary && controls &&
                tokenizer &&
                admin_muse_digest_current(manifest, "vision_sha256", MUSE_VISION_SHA256) &&
                admin_muse_digest_current(manifest, "tokenizer_sha256", MUSE_TOKENIZER_SHA256) &&
                admin_file_exists(vision) &&
                admin_file_exists(vocabulary) &&
                admin_file_exists(controls) &&
                admin_file_exists(tokenizer))
                admin_buffer_string(output, "\"q4_k\"");
            free(vision);
            free(vocabulary);
            free(controls);
            free(tokenizer);
        } else if (manifest && admin_file_exists(manifest)) admin_buffer_string(output, "\"fp32\"");
        admin_buffer_string(output, "],\"precisions\":[");
        admin_buffer_string(output, !strcmp(item->kind, "qwen35") ?
                            (q4_only ? "\"q4_k_m\"" : "\"fp16\",\"q4_k_m\"") :
                            !strcmp(item->kind, "granite42") ? "\"q4_k_m\"" :
                            is_muse ? "\"q4_k\"" : "\"fp32\"");
        admin_buffer_string(output, "],\"sizes\":");
        if (!strcmp(item->kind, "qwen35")) {
            char number[64];
            admin_buffer_string(output, "{\"fp16\":");
            snprintf(number, sizeof number, "%llu", (unsigned long long)item->fp16);
            admin_buffer_string(output, number);
            admin_buffer_string(output, ",\"q4_k_m\":");
            snprintf(number, sizeof number, "%llu", (unsigned long long)item->q4);
            admin_buffer_string(output, number);
            admin_buffer_string(output, ",\"vision\":");
            snprintf(number, sizeof number, "%llu", (unsigned long long)item->vision);
            admin_buffer_string(output, number);
            admin_buffer_string(output, ",\"download\":");
            snprintf(number, sizeof number, "%llu", (unsigned long long)item->download);
            admin_buffer_string(output, number);
            admin_buffer_string(output, "}");
        } else if (!strcmp(item->kind, "granite42")) {
            char number[64];
            admin_buffer_string(output, "{\"fp16\":");
            snprintf(number, sizeof number, "%llu", (unsigned long long)item->fp16);
            admin_buffer_string(output, number);
            admin_buffer_string(output, ",\"q4_k_m\":");
            snprintf(number, sizeof number, "%llu", (unsigned long long)item->q4);
            admin_buffer_string(output, number);
            admin_buffer_string(output, ",\"download\":");
            snprintf(number, sizeof number, "%llu", (unsigned long long)item->download);
            admin_buffer_string(output, number);
            admin_buffer_string(output, "}");
        } else if (is_muse) {
            char number[64];
            admin_buffer_string(output, "{\"q4_k\":");
            snprintf(number, sizeof number, "%llu",
                     (unsigned long long)item->q4);
            admin_buffer_string(output, number);
            admin_buffer_string(output, ",\"vocabulary\":27656192"
                                 ",\"controls\":122614,\"tokenizer\":");
            snprintf(number, sizeof number, "%llu",
                     (unsigned long long)MUSE_OFFICIAL_TOKENIZER_SIZE);
            admin_buffer_string(output, number);
            admin_buffer_string(output, ",\"vision\":");
            snprintf(number, sizeof number, "%llu",
                     (unsigned long long)item->vision);
            admin_buffer_string(output, number);
            admin_buffer_string(output, ",\"download\":");
            snprintf(number, sizeof number, "%llu",
                     (unsigned long long)item->download);
            admin_buffer_string(output, number);
            admin_buffer_string(output, "}");
            admin_buffer_string(
                output, ",\"text_assets_only\":false");
        } else admin_buffer_string(output, "{}");
        if (!strcmp(item->kind, "qwen35") || !strcmp(item->kind, "granite42")) {
            char *quantizer = admin_format("%s/bin/moirae_quantize", paths->moirae);
            char *checkout = admin_format("%s/build/moirae_quantize",
                                          paths->suite_home);
            char *native_installer = admin_format(
                "%s/bin/ananke-aot-install", paths->moirai);
            const char *configured = getenv("MOIRAE_QUANTIZE");
            admin_buffer_string(output, ",\"quantizer\":");
            admin_buffer_string(output,
                (native_installer && admin_executable(native_installer)) ||
                (configured && admin_executable(configured)) ||
                (quantizer && admin_executable(quantizer)) ||
                (checkout && admin_executable(checkout)) ? "true" : "false");
            if (!strcmp(item->kind, "qwen35")) {
                char *minilm_manifest = admin_format(
                    "%s/models/all-MiniLM-L6-v2/aot-manifest.json", paths->moirae);
                admin_buffer_string(output, ",\"companions\":");
                admin_buffer_string(output, minilm_manifest &&
                    admin_file_exists(minilm_manifest) ? "[]" :
                    "[{\"name\":\"all-MiniLM-L6-v2\","
                    "\"why\":\"history search for managed conversations\"}]");
                free(minilm_manifest);
            }
            free(quantizer);
            free(checkout);
            free(native_installer);
        }
        admin_buffer_string(output, "}");
        free(fp16);
        free(q4);
        free(manifest);
    }
    admin_buffer_string(output, "]\n");
}

static int admin_models_catalog(const AdminPaths *paths) {
    AdminBuffer output = {0};
    admin_model_catalog_json(&output, paths);
    fputs(output.text, stdout);
    admin_buffer_free(&output);
    return 0;
}

static void admin_model_usage(void) {
    fputs("  models NAME --json\n"
          "  preflight NAME MODEL [--precision P]... [--force] --json\n", stderr);
}

static int admin_preflight_json(const AdminPaths *paths, const char *model,
                                char *const precisions[], size_t precision_count,
                                bool force) {
    const AdminModelCatalog *entry = admin_catalog_entry(model);
    if (!entry) {
        admin_error("unknown model %s", model);
        return 2;
    }
    uint64_t free_bytes = admin_free_bytes(paths->moirae);
    uint64_t physical = admin_physical_memory();
    uint64_t needed = 0;
    bool disk_ok = true;
    AdminBuffer output = {0}, problems = {0}, warnings = {0};
    if (!strcmp(entry->kind, "qwen35")) {
        bool fp16 = false, q4 = false;
        bool q4_only = !strcmp(entry->name, "qwen3.8-27b-512k-q4_k_m") ||
                       !strcmp(entry->name, "qwen3.8-27b-512k-kivi8-g128-q4_k_m");
        if (!precision_count) {
            if (q4_only) q4 = true;
            else fp16 = true;
        }
        for (size_t i = 0; i < precision_count; ++i) {
            if (!strcmp(precisions[i], "fp16") && !q4_only) fp16 = true;
            else if (!strcmp(precisions[i], "q4_k_m")) q4 = true;
            else {
                admin_error(q4_only ? "%s comes in q4_k_m" : "%s comes in fp16 and q4_k_m", model);
                return 2;
            }
        }
        char *fp16_path = admin_format("%s/bin/%s/fp16/qwen3_5_weights_aot.bin",
                                       paths->moirae, entry->family);
        char *q4_path = admin_format("%s/bin/%s/q4_k_m/qwen3_5_weights_aot.bin",
                                     paths->moirae, entry->family);
        char *vision = admin_format("%s/bin/%s/qwen3_5_vision_aot.bin",
                                    paths->moirae, entry->family);
        bool make_fp16 = fp16 &&
                         (force || !fp16_path || !admin_file_exists(fp16_path));
        bool make_q4 = q4 && (force || !q4_path || !admin_file_exists(q4_path));
        bool make_vision = force || !vision || !admin_file_exists(vision);
        char *vocabulary = admin_format("%s/bin/%s/qwen_vocab_aot.bin",
                                        paths->moirae, entry->family);
        bool make_vocab = force || !vocabulary || !admin_file_exists(vocabulary);
        if (make_fp16 || make_q4 || make_vision || make_vocab) {
            if (make_fp16) needed += entry->fp16;
            if (make_q4) needed += entry->q4;
            if (make_vision) needed += entry->vision;
            needed += 2ULL * 1024ULL * 1024ULL * 1024ULL;
        }
        disk_ok = free_bytes >= needed;
        if (!disk_ok) {
            char text[512];
            snprintf(text, sizeof text,
                     "this install needs about %.1f GiB of free disk under %s and %.1f GiB is available",
                     (double)needed / (1ULL << 30), paths->moirae,
                     (double)free_bytes / (1ULL << 30));
            admin_json_string(&problems, text);
        }
        free(vocabulary);
        free(fp16_path); free(q4_path); free(vision);
    } else if (!strcmp(entry->kind, "granite42")) {
        bool q4 = false;
        if (!precision_count) q4 = true;
        for (size_t i = 0; i < precision_count; ++i) {
            if (!strcmp(precisions[i], "q4_k_m")) q4 = true;
            else {
                admin_error("%s comes in q4_k_m", model);
                return 2;
            }
        }
        char *q4_path = admin_format(
            "%s/bin/%s/q4_k_m/qwen_weights_aot.bin",
            paths->moirae, entry->family);
        char *vocabulary = admin_format(
            "%s/bin/%s/qwen_vocab_aot.bin", paths->moirae, entry->family);
        bool make_q4 = force ||
                       (q4 && (!q4_path || !admin_file_exists(q4_path)));
        bool make_vocab = force || !vocabulary || !admin_file_exists(vocabulary);
        if (make_q4) needed += entry->q4;
        if (make_q4 || make_vocab) needed += 2ULL * 1024ULL * 1024ULL * 1024ULL;
        disk_ok = free_bytes >= needed;
        if (!disk_ok) {
            char text[512];
            snprintf(text, sizeof text,
                     "this install needs about %.1f GiB of free disk under %s "
                     "and %.1f GiB is available",
                     (double)needed / (1ULL << 30), paths->moirae,
                     (double)free_bytes / (1ULL << 30));
            admin_json_string(&problems, text);
        }
        free(q4_path);
        free(vocabulary);
    } else if (!strcmp(entry->kind, "muse")) {
        if (precision_count) {
            for (size_t i = 0; i < precision_count; ++i)
                if (strcmp(precisions[i], "q4_k")) {
                    admin_error("%s comes in q4_k", model);
                    return 2;
                }
        }
        char *weights = admin_format(
            "%s/bin/%s/q4_k/muse_glimmer_weights_aot.bin",
            paths->moirae, entry->family);
        char *vision = admin_format(
            "%s/bin/%s/muse_glimmer_vision_aot.bin",
            paths->moirae, entry->family);
        char *vocabulary = admin_format(
            "%s/bin/%s/muse_vocab_aot.bin",
            paths->moirae, entry->family);
        char *controls = admin_format(
            "%s/models/%s/muse_tokens.c",
            paths->moirae, entry->asset_model);
        char *tokenizer = admin_format(
            "%s/models/%s/tokenizer.json",
            paths->moirae, entry->asset_model);
        char *manifest = admin_format(
            "%s/models/%s/aot-manifest.json",
            paths->moirae, entry->asset_model);
        struct stat vision_info;
        bool has_vision = vision && !stat(vision, &vision_info) &&
            S_ISREG(vision_info.st_mode);
        struct stat tokenizer_info;
        bool has_tokenizer = tokenizer &&
            !stat(tokenizer, &tokenizer_info) &&
            S_ISREG(tokenizer_info.st_mode);
        struct stat vocabulary_info, controls_info;
        bool has_vocabulary = vocabulary &&
            !stat(vocabulary, &vocabulary_info) &&
            S_ISREG(vocabulary_info.st_mode);
        bool has_controls = controls &&
            !stat(controls, &controls_info) &&
            S_ISREG(controls_info.st_mode);
        bool make_weights = force || !weights ||
            !admin_file_exists(weights);
        bool make_vision = force || !has_vision ||
            !admin_muse_digest_current(
                manifest, "vision_sha256", MUSE_VISION_SHA256);
        bool make_tokenizer = force || !has_tokenizer ||
            !admin_muse_digest_current(
                manifest, "tokenizer_sha256", MUSE_TOKENIZER_SHA256);
        bool make_vocabulary = force || !has_vocabulary ||
            !has_controls || make_tokenizer;
        if (make_weights) needed += entry->q4;
        if (make_vision) {
            needed += entry->vision;
            if (has_vision) needed += (uint64_t)vision_info.st_size;
        }
        if (make_vocabulary) {
            needed += 27656192ULL + 122614ULL + MUSE_OFFICIAL_TOKENIZER_SIZE;
            if (has_vocabulary)
                needed += (uint64_t)vocabulary_info.st_size;
            if (has_controls)
                needed += (uint64_t)controls_info.st_size;
            if (has_tokenizer)
                needed += (uint64_t)tokenizer_info.st_size;
        }
        if (make_weights || make_vision || make_vocabulary)
            needed += 2ULL * 1024ULL * 1024ULL * 1024ULL;
        disk_ok = free_bytes >= needed;
        if (!disk_ok) {
            char text[512];
            snprintf(
                text, sizeof text,
                "this install needs about %.1f GiB of free disk under %s "
                "and %.1f GiB is available",
                (double)needed / (1ULL << 30), paths->moirae,
                (double)free_bytes / (1ULL << 30));
            admin_json_string(&problems, text);
        }
        free(weights);
        free(vision);
        free(vocabulary);
        free(controls);
        free(tokenizer);
        free(manifest);
    }
    char number[64];
    admin_buffer_string(&output, "{\"disk\":{\"free\":");
    snprintf(number, sizeof number, "%llu", (unsigned long long)free_bytes);
    admin_buffer_string(&output, number);
    admin_buffer_string(&output, ",\"needed\":");
    if (!strcmp(entry->kind, "qwen35") ||
        !strcmp(entry->kind, "granite42") ||
        !strcmp(entry->kind, "muse")) {
        snprintf(number, sizeof number, "%llu", (unsigned long long)needed);
        admin_buffer_string(&output, number);
    } else admin_buffer_string(&output, "null");
    admin_buffer_string(&output, ",\"ok\":");
    admin_buffer_string(&output, disk_ok ? "true" : "false");
    admin_buffer_string(&output, ",\"path\":");
    admin_json_string(&output, paths->moirae);
    admin_buffer_string(&output, "},\"memory\":{\"physical\":");
    snprintf(number, sizeof number, "%llu", (unsigned long long)physical);
    admin_buffer_string(&output, number);
    admin_buffer_string(&output, ",\"runs\":{");
    bool first = true;
    if (!strcmp(entry->kind, "qwen35") ||
        !strcmp(entry->kind, "granite42")) {
        size_t count = precision_count ? precision_count : 1;
        const char *fallback = !strcmp(entry->kind, "granite42") ||
            !strcmp(entry->name, "qwen3.8-27b-512k-q4_k_m") ||
            !strcmp(entry->name, "qwen3.8-27b-512k-kivi8-g128-q4_k_m") ?
            "q4_k_m" : "fp16";
        for (size_t i = 0; i < count; ++i) {
            const char *precision = precision_count ? precisions[i] : fallback;
            uint64_t run = (!strcmp(precision, "fp16") ?
                            entry->fp16 : entry->q4) +
                entry->reserve;
            bool ok = !physical || run <= physical;
            if (!first) admin_buffer_string(&output, ",");
            first = false;
            admin_json_string(&output, precision);
            admin_buffer_string(&output, ":{\"needed\":");
            snprintf(number, sizeof number, "%llu", (unsigned long long)run);
            admin_buffer_string(&output, number);
            admin_buffer_string(&output, ",\"ok\":");
            admin_buffer_string(&output, ok ? "true" : "false");
            admin_buffer_string(&output, "}");
            if (!ok) {
                char text[512];
                snprintf(text, sizeof text,
                         "%s needs about %.1f GiB of memory to run (weights and active engine reserve) "
                         "and this Mac has %.1f GiB: it can be installed but not run here",
                         precision, (double)run / (1ULL << 30), (double)physical / (1ULL << 30));
                if (warnings.length) admin_buffer_string(&warnings, ",");
                admin_json_string(&warnings, text);
            }
        }
    }
    admin_buffer_string(&output, "}},\"problems\":[");
    admin_buffer_string(&output, problems.text ? problems.text : "");
    admin_buffer_string(&output, "],\"warnings\":[");
    admin_buffer_string(&output, warnings.text ? warnings.text : "");
    admin_buffer_string(&output, "]}\n");
    fputs(output.text, stdout);
    admin_buffer_free(&output); admin_buffer_free(&problems); admin_buffer_free(&warnings);
    return 0;
}

static void admin_now(char text[32]) {
    time_t now = time(NULL);
    struct tm utc;
    gmtime_r(&now, &utc);
    strftime(text, 32, "%Y-%m-%dT%H:%M:%SZ", &utc);
}

static char *admin_normalize_sandbox_path(const char *input) {
    char expanded[PATH_MAX], output[PATH_MAX], *parts[512];
    if (!strncmp(input, "~/", 2)) {
        const char *home = getenv("HOME");
        if (!home || snprintf(expanded, sizeof expanded, "%s/%s", home, input + 2) >= (int)sizeof expanded)
            return NULL;
        input = expanded;
    } else if (strlen(input) < sizeof expanded) {
        memcpy(expanded, input, strlen(input) + 1);
        input = expanded;
    } else return NULL;
    if (input[0] != '/') return NULL;
    size_t count = 0;
    char *copy = strdup(input), *save = NULL;
    if (!copy) return NULL;
    for (char *part = strtok_r(copy + 1, "/", &save); part; part = strtok_r(NULL, "/", &save)) {
        if (!*part || !strcmp(part, ".")) continue;
        if (!strcmp(part, "..")) {
            if (count) --count;
            continue;
        }
        parts[count++] = part;
    }
    output[0] = '/';
    output[1] = '\0';
    size_t used = 1;
    for (size_t i = 0; i < count; ++i) {
        size_t length = strlen(parts[i]);
        if (i && used < sizeof output) output[used++] = '/';
        if (used + length >= sizeof output) { free(copy); return NULL; }
        memcpy(output + used, parts[i], length);
        used += length;
        output[used] = '\0';
    }
    free(copy);
    return strdup(output);
}

static void admin_toml_string(AdminBuffer *output, const char *text) {
        admin_buffer_string(output, "\"");
        for (const unsigned char *cursor = (const unsigned char *)text; *cursor; ++cursor) {
            if (*cursor == '\\' || *cursor == '"') {
                char pair[] = {'\\', (char)*cursor};
                admin_buffer_add(output, pair, 2);
            } else if (*cursor == '\n') admin_buffer_string(output, "\\n");
            else if (*cursor == '\r') admin_buffer_string(output, "\\r");
            else if (*cursor == '\t') admin_buffer_string(output, "\\t");
            else if (*cursor < 0x20 || *cursor == 0x7f) {
                char escaped[8];
                snprintf(escaped, sizeof escaped, "\\u%04x", *cursor);
                admin_buffer_string(output, escaped);
            } else admin_buffer_add(output, (const char *)cursor, 1);
        }
        admin_buffer_string(output, "\"");
}

static char *admin_registry_toml(const char *name, const char *path, bool attached,
                                 const char *created, const char *cloned_from) {
    AdminBuffer output = {0};
    admin_buffer_string(&output, "name = ");
    admin_toml_string(&output, name);
    admin_buffer_string(&output, "\npath = ");
    admin_toml_string(&output, path);
    admin_buffer_string(&output, "\nattached = ");
    admin_buffer_string(&output, attached ? "true" : "false");
    admin_buffer_string(&output, "\ncreated = ");
    admin_toml_string(&output, created);
    admin_buffer_string(&output, "\ncloned_from = ");
    admin_toml_string(&output, cloned_from);
    admin_buffer_string(&output, "\n");
    return output.text;
}

static void admin_print_sandbox(const char *name, const char *path, bool attached) {
    AdminBuffer output = {0};
    admin_buffer_string(&output, "{\"name\":");
    admin_json_string(&output, name);
    admin_buffer_string(&output, ",\"path\":");
    admin_json_string(&output, path);
    admin_buffer_string(&output, ",\"attached\":");
    admin_buffer_string(&output, attached ? "true" : "false");
    admin_buffer_string(&output, "}\n");
    fputs(output.text, stdout);
    admin_buffer_free(&output);
}

static char *admin_marker_value(const char *contents, const char *key) {
    char heading[80], *cursor = (char *)contents;
    snprintf(heading, sizeof heading, "%s =", key);
    while (*cursor) {
        char *next = strchr(cursor, '\n');
        char *end = next ? next : cursor + strlen(cursor);
        while (cursor < end && isspace((unsigned char)*cursor)) ++cursor;
        if ((size_t)(end - cursor) > strlen(heading) &&
            !memcmp(cursor, heading, strlen(heading))) {
            cursor += strlen(heading);
            while (cursor < end && isspace((unsigned char)*cursor)) ++cursor;
            if (cursor < end && *cursor == '"') {
                ++cursor;
                char *close = memchr(cursor, '"', (size_t)(end - cursor));
                if (!close) return NULL;
                return strndup(cursor, (size_t)(close - cursor));
            }
            if (cursor < end && *cursor == '\'') {
                ++cursor;
                char *close = memchr(cursor, '\'', (size_t)(end - cursor));
                if (!close) return NULL;
                return strndup(cursor, (size_t)(close - cursor));
            }
        }
        if (!next) break;
        cursor = next + 1;
    }
    return NULL;
}

static int admin_attach(const char *home, const char *path, const char *requested_name,
                        bool force) {
    AdminPaths paths = {0};
    AnankeDashboardSandbox *sandboxes = NULL, chosen = {0};
    size_t count = 0;
    char created[32], error[512];
    char *resolved = NULL;
    char *marker_path = NULL, *marker = NULL, *marker_name = NULL;
    char *moirae = NULL, *moirai = NULL;
    char *marker_created = NULL, *marker_cloned = NULL, *registration = NULL;
    const char *name;
    int result = 1;
    resolved = admin_normalize_sandbox_path(path);
    if (!resolved) {
        admin_error("the sandbox path must be absolute");
        return 2;
    }
    struct stat root_metadata;
    if (stat(resolved, &root_metadata) || !S_ISDIR(root_metadata.st_mode)) {
        admin_error("%s is not a directory (is its volume mounted?)", path);
        goto done;
    }
    struct stat metadata;
    moirae = admin_format("%s/moirae", resolved);
    moirai = admin_format("%s/moirai", resolved);
    if (((!moirae || stat(moirae, &metadata) || !S_ISDIR(metadata.st_mode)) &&
         (!moirai || stat(moirai, &metadata) || !S_ISDIR(metadata.st_mode)))) {
        admin_error("%s holds neither a moirae/ nor a moirai/ tree", resolved);
        goto done;
    }
    if (!force && strlen(moirae) + strlen("/session/0123456789ABCDEF/backend.sock") > 103) {
        admin_error("the path is too long for the engines' sockets; use a shorter one");
        goto done;
    }
    marker_path = admin_format("%s/ananke-sandbox.toml", resolved);
    marker = marker_path ? admin_read_file(marker_path, REGISTRY_LIMIT) : NULL;
    if (marker) {
        marker_name = admin_marker_value(marker, "name");
        marker_created = admin_marker_value(marker, "created");
        marker_cloned = admin_marker_value(marker, "cloned_from");
    }
    name = requested_name ? requested_name : marker_name ? marker_name : strrchr(resolved, '/') + 1;
    if (!admin_valid_name(name)) {
        admin_error("a sandbox name is 1 to 64 letters, digits, dots, dashes or underscores, starting with a letter or digit, and is not 'default'");
        goto done;
    }
    if (!admin_paths_init(&paths, home, "default") ||
        ananke_dashboard_sandboxes(paths.ananke, &sandboxes, &count, error, sizeof error)) {
        admin_error("%s", *error ? error : "cannot read sandbox registry");
        goto done;
    }
    for (size_t i = 0; i < count; ++i) {
        if (strcmp(sandboxes[i].path, resolved) == 0 && strcmp(sandboxes[i].name, name)) {
            admin_error("%s is already registered as %s", resolved, sandboxes[i].name);
            goto done;
        }
        if (!strcmp(sandboxes[i].name, name)) chosen = sandboxes[i];
    }
    if (chosen.name && strcmp(chosen.path, resolved) && chosen.attached &&
        stat(chosen.path, &metadata) == 0 && S_ISDIR(metadata.st_mode)) {
        admin_error("a sandbox named %s is attached at %s", name, chosen.path);
        goto done;
    }
    if (!chosen.name && !marker_created) admin_now(created);
    const char *created_value = chosen.name ? chosen.created :
                                marker_created ? marker_created : created;
    const char *cloned_value = chosen.name ? chosen.cloned_from :
                               marker_cloned ? marker_cloned : "";
    registration = admin_registry_toml(name, resolved, true, created_value, cloned_value);
    char *target = admin_format("%s/%s.toml", paths.ananke, name);
    if (!registration || !target || !admin_mkdir_private(paths.ananke) ||
        !admin_write_private(target, registration)) {
        admin_error("cannot register sandbox %s", name);
        free(target);
        goto done;
    }
    admin_print_sandbox(name, resolved, true);
    free(target);
    result = 0;
done:
    free(moirae);
    free(moirai);
    free(marker_path);
    free(marker);
    free(marker_name);
    free(marker_created);
    free(marker_cloned);
    free(registration);
    free(resolved);
    ananke_dashboard_sandboxes_free(sandboxes, count);
    admin_paths_free(&paths);
    return result;
}

static int admin_detach_or_forget(const AdminPaths *paths, bool forget, bool force) {
    AnankeDashboardSandbox *sandboxes = NULL;
    size_t count = 0;
    char error[512];
    int result = 1;
    if (ananke_dashboard_sandboxes(paths->ananke, &sandboxes, &count, error, sizeof error)) {
        admin_error("%s", error);
        return 1;
    }
    for (size_t i = 0; i < count; ++i) {
        if (strcmp(sandboxes[i].name, paths->name)) continue;
        if (forget) {
            if (unlink(sandboxes[i].file)) {
                admin_error("cannot forget %s: %s", paths->name, strerror(errno));
                goto done;
            }
            admin_print_sandbox(sandboxes[i].name, sandboxes[i].path, sandboxes[i].attached);
            result = 0;
            goto done;
        }
        if (!force) {
            size_t busy = admin_busy_processes(paths);
            if (busy == SIZE_MAX) {
                admin_error("cannot inspect running processes");
                goto done;
            }
            if (busy) {
                admin_error("%lu process(es) of %s are running; stop them first",
                            (unsigned long)busy, paths->name);
                goto done;
            }
        }
        char *registration = admin_registry_toml(sandboxes[i].name, sandboxes[i].path, false,
                                                 sandboxes[i].created, sandboxes[i].cloned_from);
        char *target = admin_format("%s/%s.toml", paths->ananke, sandboxes[i].name);
        if (!registration || !target || !admin_write_private(target, registration)) {
            free(registration);
            free(target);
            admin_error("cannot detach %s", paths->name);
            goto done;
        }
        free(registration);
        free(target);
        admin_print_sandbox(sandboxes[i].name, sandboxes[i].path, false);
        result = 0;
        goto done;
    }
    admin_error("no sandbox named %s is registered", paths->name);
done:
    ananke_dashboard_sandboxes_free(sandboxes, count);
    return result;
}

/* Joins the non-empty field strings in order, with commas, into out. */
static void admin_join_fields(char *out, size_t out_size, const char *first, const char *second,
                              const char *third) {
    const char *fields[] = {first, second, third};
    size_t at = 0;
    out[0] = '\0';
    for (size_t index = 0; index < sizeof fields / sizeof fields[0]; ++index) {
        if (!fields[index][0]) continue;
        int written = snprintf(out + at, out_size - at, "%s%s", at ? "," : "", fields[index]);
        if (written < 0) break;
        at += (size_t)written;
        if (at >= out_size) break;
    }
}

static char *admin_add_suspend_policy_to_model(const char *model, size_t model_length,
                                               long seconds, bool stop_on_tool_call,
                                               bool stop_on_every_turn) {
    const char *pressure, *object_end;
    AdminBuffer output = {0};
    char idle_field[96] = "", stop_field[64] = "", every_field[64] = "", fields[256] = "";
    bool idle = seconds > 0;
    if (idle) snprintf(idle_field, sizeof idle_field, "\"client_tool_idle_seconds\":%ld", seconds);
    if (stop_on_tool_call) snprintf(stop_field, sizeof stop_field,
                                    "\"client_tool_stop_on_call\":true");
    if (stop_on_every_turn) snprintf(every_field, sizeof every_field,
                                     "\"client_tool_stop_on_every_turn\":true");
    if (!model_length || model[model_length - 1] != '}') return NULL;
    object_end = model + model_length - 1;
    pressure = strstr(model, "\"pressure_suspend\"");
    if (pressure && pressure < object_end) {
        const char *colon = strchr(pressure, ':');
        const char *value = colon ? admin_skip_space(colon + 1) : NULL;
        if (value && value < object_end && *value == '{') {
            const char *value_end = admin_json_object_end(value);
            if (value_end > value && value_end <= object_end + 1) {
                if (!idle || strstr(value, "\"client_tool_idle_seconds\"")) idle_field[0] = '\0';
                if (!stop_on_tool_call || strstr(value, "\"client_tool_stop_on_call\""))
                    stop_field[0] = '\0';
                if (!stop_on_every_turn || strstr(value, "\"client_tool_stop_on_every_turn\""))
                    every_field[0] = '\0';
                if (!idle_field[0] && !stop_field[0] && !every_field[0]) return admin_strdup(model);
                admin_join_fields(fields, sizeof fields, idle_field, stop_field, every_field);
                if (!admin_buffer_add(&output, model, (size_t)(value_end - 1 - model)) ||
                    !admin_buffer_string(&output, value_end - 1 == value ? fields : ",") ||
                    !(value_end - 1 == value || admin_buffer_string(&output, fields)) ||
                    !admin_buffer_add(&output, value_end - 1, model_length -
                                      (size_t)(value_end - 1 - model))) {
                    admin_buffer_free(&output);
                    return NULL;
                }
                return output.text;
            }
        }
        return admin_strdup(model);
    }
    admin_join_fields(fields, sizeof fields, idle_field, stop_field, every_field);
    if (!admin_buffer_add(&output, model, model_length - 1) ||
        !admin_buffer_string(&output, model_length > 2 ? ",\"pressure_suspend\":{" : "\"pressure_suspend\":{") ||
        !admin_buffer_string(&output, fields) || !admin_buffer_string(&output, "}}")) {
        admin_buffer_free(&output);
        return NULL;
    }
    return output.text;
}

static bool admin_model_uses_qwen_tools(const char *name, size_t name_length,
                                        const char *model, size_t model_length) {
    const char *template = NULL;
    static const char *qwen[] = {"qwen3.5-27b", "qwen3.8-27b"};
    size_t index;
    for (index = 0; index < sizeof(qwen) / sizeof(qwen[0]); ++index)
        if (name_length >= strlen(qwen[index]) &&
            strncmp(name, qwen[index], strlen(qwen[index])) == 0) return true;
    for (template = model; template < model + model_length; ++template) {
        size_t remaining = (size_t)(model + model_length - template);
        for (index = 0; index < sizeof(qwen) / sizeof(qwen[0]); ++index)
            if (remaining >= strlen(qwen[index]) &&
                strncmp(template, qwen[index], strlen(qwen[index])) == 0) return true;
    }
    return false;
}

static char *admin_apply_tool_suspension(const char *json, long seconds, bool stop_on_tool_call,
                                         bool stop_on_every_turn) {
    const char *models_key = strstr(json, "\"models\"");
    const char *object, *object_end, *cursor;
    AdminBuffer output = {0};
    if ((!seconds && !stop_on_tool_call && !stop_on_every_turn) || !models_key)
        return admin_strdup(json);
    cursor = strchr(models_key + strlen("\"models\""), ':');
    if (!cursor) return admin_strdup(json);
    object = admin_skip_space(cursor + 1);
    object_end = admin_json_object_end(object);
    if (*object != '{' || *object_end == '\0') return admin_strdup(json);
    if (!admin_buffer_add(&output, json, (size_t)(object + 1 - json))) return NULL;
    cursor = object + 1;
    for (;;) {
        const char *name_start, *name_end, *value, *value_end;
        char *name, *changed = NULL;
        cursor = admin_skip_space(cursor);
        if (*cursor == '}') break;
        name_start = cursor;
        name_end = admin_json_string_end(name_start);
        if (name_end == name_start) goto malformed;
        cursor = admin_skip_space(name_end);
        if (*cursor++ != ':') goto malformed;
        value = admin_skip_space(cursor);
        value_end = admin_json_value_end(value);
        name = admin_json_decode_string(name_start, name_end);
        if (!name) goto malformed;
        if (!admin_buffer_add(&output, name_start, (size_t)(value - name_start))) {
            free(name);
            goto malformed;
        }
        if (*value == '{' && admin_model_uses_qwen_tools(name, strlen(name), value,
                                                        (size_t)(value_end - value)))
            changed = admin_add_suspend_policy_to_model(
                value, (size_t)(value_end - value), seconds, stop_on_tool_call,
                stop_on_every_turn);
        free(name);
        if (changed) {
            if (!admin_buffer_string(&output, changed)) {
                free(changed);
                goto malformed;
            }
            free(changed);
        } else if (!admin_buffer_add(&output, value, (size_t)(value_end - value))) {
            goto malformed;
        }
        cursor = admin_skip_space(value_end);
        if (*cursor == '}') break;
        if (*cursor++ != ',') goto malformed;
        if (!admin_buffer_string(&output, ",")) goto malformed;
    }
    if (!admin_buffer_add(&output, cursor, (size_t)(strlen(cursor)))) return output.text;
    return output.text;

malformed:
    admin_buffer_free(&output);
    return admin_strdup(json);
}

static bool admin_execute(const char *program, char *const arguments[]) {
    pid_t child = 0;
    int status;
    posix_spawn_file_actions_t actions;
    int spawn_error = posix_spawn_file_actions_init(&actions);
    if (spawn_error) { errno = spawn_error; return false; }
    spawn_error = posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO, "/dev/null", O_WRONLY, 0);
    if (!spawn_error)
        spawn_error = posix_spawn_file_actions_addopen(&actions, STDERR_FILENO, "/dev/null", O_WRONLY, 0);
    if (!spawn_error)
        spawn_error = posix_spawn(&child, program, &actions, NULL, arguments, environ);
    posix_spawn_file_actions_destroy(&actions);
    if (spawn_error) { errno = spawn_error; return false; }
    if (waitpid(child, &status, 0) != child) return false;
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

static char *admin_pid_command(pid_t pid) {
    char command[128];
    char line[4096];
    FILE* pipe;
    char* result = NULL;
    snprintf(command, sizeof command, "ps -p %ld -o command=", (long)pid);
    pipe = popen(command, "r");
    if (!pipe) return NULL;
    if (fgets(line, sizeof line, pipe)) {
        char* newline = strchr(line, '\n');
        if (newline) *newline = 0;
        while (*line == ' ' || *line == '\t') memmove(line, line + 1, strlen(line));
        result = admin_strdup(line);
    }
    pclose(pipe);
    return result;
}

static bool admin_socket_request(const char *path, const char *request) {
    struct sockaddr_un address;
    int descriptor;
    uint32_t length = htonl((uint32_t)strlen(request));
    char header[4], *body = NULL;
    size_t got = 0;
    uint32_t answer;
    bool ok = false;
    if (strlen(path) >= sizeof(address.sun_path)) return false;
    descriptor = socket(AF_UNIX, SOCK_STREAM, 0);
    if (descriptor < 0) return false;
    memset(&address, 0, sizeof(address));
    address.sun_family = AF_UNIX;
    strcpy(address.sun_path, path);
    size_t request_len = strlen(request);
    if (connect(descriptor, (struct sockaddr *)&address, sizeof(address)) == 0 &&
        write(descriptor, &length, 4) == 4 &&
        write(descriptor, request, request_len) == (ssize_t)request_len &&
        read(descriptor, header, 4) == 4) {
        memcpy(&answer, header, 4);
        answer = ntohl(answer);
        if (answer > 0 && answer <= 1024 * 1024) {
            body = malloc((size_t)answer + 1);
            if (body) {
                while (got < answer) {
                    ssize_t read_now = read(descriptor, body + got, answer - got);
                    if (read_now <= 0) break;
                    got += (size_t)read_now;
                }
                if (got == answer) {
                    body[answer] = 0;
                    ok = strstr(body, "\"ok\":true") != NULL;
                }
            }
        }
    }
    free(body);
    close(descriptor);
    return ok;
}

static bool admin_port_health(int port) {
    struct sockaddr_in address;
    int descriptor;
    bool connected;
    memset(&address, 0, sizeof(address));
    descriptor = socket(AF_INET, SOCK_STREAM, 0);
    if (descriptor < 0) return false;
    address.sin_family = AF_INET;
    address.sin_port = htons((unsigned short)port);
    address.sin_addr.s_addr = htonl(0x7f000001);
    connected = connect(descriptor, (struct sockaddr *)&address, (socklen_t)sizeof(address)) == 0;
    if (connected) {
        static const char request[] = "GET /health HTTP/1.0\r\nHost: 127.0.0.1\r\n\r\n";
        char response[256];
        ssize_t got = -1;
        if (write(descriptor, request, sizeof(request) - 1) == (ssize_t)(sizeof(request) - 1))
            got = read(descriptor, response, sizeof(response) - 1);
        if (got >= 0) response[got] = 0;
        connected = got > 0 && strstr(response, " 200 ") != NULL;
    }
    close(descriptor);
    return connected;
}

static int admin_wait_ready(pid_t pid, const char *socket_path, int port, int seconds) {
    int elapsed;
    for (elapsed = 0; elapsed < seconds * 10; ++elapsed) {
        int status;
        pid_t ended = waitpid(pid, &status, WNOHANG);
        if (ended == pid) return -1;
        if (admin_socket_request(socket_path, "{\"v\":1,\"op\":\"hello\"}") &&
            admin_socket_request(socket_path, "{\"v\":1,\"op\":\"ready\"}") &&
            (!port || admin_port_health(port))) return 1;
        usleep(100000);
    }
    return 0;
}

static const char *admin_option(const char *command, const char *option) {
    static char value[PATH_MAX];
    const char *cursor = command;
    size_t option_length = strlen(option);
    while ((cursor = strstr(cursor, option)) != NULL) {
        const char *before = cursor == command ? cursor : cursor - 1;
        const char *after = cursor + option_length;
        if ((cursor == command || isspace((unsigned char)*before)) &&
            (!*after || isspace((unsigned char)*after))) {
            size_t length;
            cursor = admin_skip_space(after);
            if (*cursor == '\'' || *cursor == '"') {
                char quote = *cursor++;
                const char *end = strchr(cursor, quote);
                length = end ? (size_t)(end - cursor) : 0;
            } else {
                const char *end = cursor;
                while (*end && !isspace((unsigned char)*end)) ++end;
                length = (size_t)(end - cursor);
            }
            if (length >= sizeof(value)) return NULL;
            memcpy(value, cursor, length);
            value[length] = '\0';
            return value;
        }
        cursor += option_length;
    }
    return NULL;
}

static bool admin_program_is(const char *command, const char *name) {
    size_t length = strcspn(command, " \t\r\n");
    const char *base = command;
    const char *cursor;
    for (cursor = command; cursor < command + length; ++cursor)
        if (*cursor == '/') base = cursor + 1;
    return (size_t)(command + length - base) == strlen(name) &&
           strncmp(base, name, strlen(name)) == 0;
}

static void admin_processes_free(AdminProcesses *processes) {
    size_t index;
    for (index = 0; index < processes->count; ++index) {
        free(processes->items[index].command);
        free(processes->items[index].socket);
        free(processes->items[index].model);
        free(processes->items[index].precision);
        free(processes->items[index].default_model);
        free(processes->items[index].host);
        free(processes->items[index].elapsed);
    }
    free(processes->items);
    memset(processes, 0, sizeof(*processes));
}

static bool admin_process_push(AdminProcesses *processes, const AdminProcess *process) {
    AdminProcess *next = realloc(processes->items, (processes->count + 1) * sizeof(*next));
    if (!next) return false;
    processes->items = next;
    next[processes->count++] = *process;
    return true;
}

static char *admin_process_environment(pid_t pid) {
    char number[32];
    char line[4096];
    FILE *file;
    char command[128];
    snprintf(number, sizeof(number), "%ld", (long)pid);
    snprintf(command, sizeof(command), "ps eww -p %s -o command=", number);
    file = popen(command, "r");
    if (!file) return NULL;
    if (!fgets(line, sizeof(line), file)) line[0] = '\0';
    pclose(file);
    return admin_strdup(line);
}

static bool admin_environment_owns(const char *environment, const AdminPaths *paths) {
    char prefix[PATH_MAX + 16];
    const char *found;
    size_t length;
    snprintf(prefix, sizeof(prefix), "MOIRAE_PATH=%s", paths->moirae);
    found = strstr(environment, prefix);
    if (found) {
        char after = found[strlen(prefix)];
        return after == '\0' || after == '\n' || isspace((unsigned char)after);
    }
    found = strstr(environment, "MOIRAI_PATH=");
    if (found) {
        found += strlen("MOIRAI_PATH=");
        length = strcspn(found, " \t\r\n");
        if (length == strlen(paths->moirai) && strncmp(found, paths->moirai, length) == 0) return true;
    }
    found = strstr(environment, "MYTH_OF_ER_HOME=");
    if (found) {
        found += strlen("MYTH_OF_ER_HOME=");
        length = strcspn(found, " \t\r\n");
        return !strcmp(paths->name, "default") &&
               length == strlen(paths->suite_home) && strncmp(found, paths->suite_home, length) == 0;
    }
    return !strcmp(paths->name, "default") &&
           !strstr(environment, "MOIRAE_PATH=") && !strstr(environment, "MYTH_OF_ER_HOME=");
}

static bool admin_gateway_config(const char *path, char **socket_path, char **model) {
    char *contents = admin_read_file(path, 1024 * 1024);
    if (!contents) return false;
    if (socket_path) *socket_path = admin_json_member(contents, "socket");
    if (model) *model = admin_json_member(contents, "default_model");
    free(contents);
    return (socket_path && *socket_path) || (model && *model);
}

static bool admin_engine_model(const AdminPaths *paths, const char *command,
                               char **model, char **precision) {
    const char *session_id = admin_option(command, "--session-id");
    if (!session_id || strlen(session_id) != 16) return false;
    for (size_t i = 0; i < 16; ++i)
        if (!isxdigit((unsigned char)session_id[i])) return false;
    char *path = admin_format("%s/session/%s/context.meta", paths->moirae, session_id);
    if (!path) return false;
    int descriptor = open(path, O_RDONLY);
    free(path);
    if (descriptor < 0) return false;
    unsigned char metadata[1024];
    ssize_t got = pread(descriptor, metadata, 16, 0);
    uint32_t size = 0, version = 0;
    if (got == 16) {
        memcpy(&version, metadata + 8, sizeof version);
        memcpy(&size, metadata + 12, sizeof size);
    }
    if (got == 16 && size >= 96 && size <= sizeof metadata)
        got = pread(descriptor, metadata, size, 0);
    close(descriptor);
    if (version != 4 || got != (ssize_t)size || memcmp(metadata, "MOIRAE01", 8))
        return false;
    /* The version-4 session metadata ends in model[64] and precision[32]. */
    char *model_at = (char *)metadata + size - 96;
    char *precision_at = model_at + 64;
    if (!memchr(model_at, '\0', 64) ||
        !memchr(precision_at, '\0', 32) || !model_at[0])
        return false;
    *model = admin_strdup(model_at);
    *precision = admin_strdup(precision_at);
    if (!*model || !*precision) {
        free(*model);
        free(*precision);
        *model = *precision = NULL;
        return false;
    }
    return true;
}

static int admin_process_compare(const void *left, const void *right) {
    const AdminProcess *a = left, *b = right;
    return (a->pid > b->pid) - (a->pid < b->pid);
}

static bool admin_processes_scan(const AdminPaths *paths, AdminProcesses *processes) {
    char command[256];
    char line[8192];
    FILE *file;
    snprintf(command, sizeof(command), "ps -U %ld -o pid=,ppid=,rss=,etime=,command=", (long)getuid());
    file = popen(command, "r");
    if (!file) return false;
    while (fgets(line, sizeof(line), file)) {
        char *start = admin_trim(line), *end;
        long pid;
        AdminProcess process = {0};
        char *environment;
        const char *option;
        errno = 0;
        pid = strtol(start, &end, 10);
        if (errno || end == start || pid <= 0 || pid > INT_MAX) continue;
        start = end;
        errno = 0;
        process.parent = (pid_t)strtol(start, &end, 10);
        if (errno || end == start) continue;
        start = end;
        errno = 0;
        process.rss = strtol(start, &end, 10);
        if (errno || end == start) continue;
        start = end;
        while (isspace((unsigned char)*start)) ++start;
        end = start;
        while (*end && !isspace((unsigned char)*end)) ++end;
        process.elapsed = strndup(start, (size_t)(end - start));
        start = admin_trim(end);
        process.gateway = admin_program_is(start, "moirai");
        process.proxy = admin_program_is(start, "moirai-proxy");
        const char *kind = admin_process_kind(start);
        if (!kind) {
            free(process.elapsed);
            continue;
        }
        if (!strcmp(kind, "engine")) {
            const char *session = admin_option(start, "--session-id");
            char *session_path = session ? admin_format("%s/session/%s", paths->moirae, session) : NULL;
            struct stat session_stat;
            if (!session_path || stat(session_path, &session_stat) || !S_ISDIR(session_stat.st_mode)) {
                free(session_path);
                free(process.elapsed);
                continue;
            }
            free(session_path);
        }
        environment = (process.gateway || process.proxy || !strcmp(kind, "mcp") || !strcmp(kind, "worker")) ?
                     admin_process_environment((pid_t)pid) : admin_strdup("");
        if (!environment || ((process.gateway || process.proxy || !strcmp(kind, "mcp") || !strcmp(kind, "worker")) &&
            !admin_environment_owns(environment, paths))) {
            free(environment);
            free(process.elapsed);
            continue;
        }
        free(environment);
        process.pid = (pid_t)pid;
        process.command = admin_strdup(start);
        if (process.gateway) {
            const char *config = admin_option(start, "--config");
            char *configured_socket = NULL;
            if (config) {
                admin_gateway_config(config, &configured_socket, &process.default_model);
            }
            option = admin_option(start, "--socket");
            if (option && strcmp(option, "--config") != 0)
                process.socket = admin_strdup(strcmp(option, "default") == 0 ? "" : option);
            if (!process.socket || !*process.socket) {
                free(process.socket);
                process.socket = configured_socket;
                configured_socket = NULL;
            }
            free(configured_socket);
            if (!process.socket || !*process.socket) {
                free(process.socket);
                process.socket = admin_format("%s/run/moirai.sock", paths->moirai);
            }
        } else {
            if (!strcmp(kind, "engine"))
                admin_engine_model(paths, start, &process.model, &process.precision);
            option = admin_option(start, "--host");
            process.host = admin_strdup(option ? option : "127.0.0.1");
            option = admin_option(start, "--port");
            if (!option || !admin_parse_nonnegative(option, 65535, &(long){0}))
                process.port = 8888;
            else
                process.port = (int)strtol(option, NULL, 10);
            if (process.host && (strcmp(process.host, "0.0.0.0") == 0 || strcmp(process.host, "::") == 0)) {
                free(process.host);
                process.host = admin_strdup("127.0.0.1");
            }
        }
        if (!admin_process_push(processes, &process)) {
            free(process.command);
            free(process.socket);
            free(process.model);
            free(process.precision);
            free(process.default_model);
            free(process.host);
            free(process.elapsed);
            pclose(file);
            return false;
        }

    }
    pclose(file);
    qsort(processes->items, processes->count, sizeof(processes->items[0]), admin_process_compare);
    return true;
}

static void admin_json_process_node(AdminBuffer *output, const AdminProcess *process,
                                    const AdminProcesses *processes) {
    char number[64];
    const char *kind = admin_process_kind(process->command);
    const char *name = strrchr(process->command, '/');
    if (name) ++name; else name = process->command;
    char short_name[256];
    snprintf(short_name, sizeof short_name, "%.*s",
             (int)strcspn(name, " \t"), name);
    admin_buffer_string(output, "{\"pid\":");
    snprintf(number, sizeof(number), "%ld", (long)process->pid);
    admin_buffer_string(output, number);
    admin_buffer_string(output, ",\"name\":");
    admin_json_string(output, short_name);
    admin_buffer_string(output, ",\"kind\":");
    admin_json_string(output, kind ? kind : "other");
    admin_buffer_string(output, ",\"rss\":");
    snprintf(number, sizeof(number), "%ld", process->rss * 1024);
    admin_buffer_string(output, number);
    admin_buffer_string(output, ",\"footprint\":");
    admin_buffer_string(output, number);
    admin_buffer_string(output, ",\"graphics\":0,\"elapsed\":");
    admin_json_string(output, process->elapsed);
    admin_buffer_string(output, ",\"command\":");
    admin_json_string(output, process->command);
    admin_buffer_string(output, ",\"model\":");
    if (process->model) admin_json_string(output, process->model);
    else admin_buffer_string(output, "null");
    admin_buffer_string(output, ",\"precision\":");
    if (process->precision) admin_json_string(output, process->precision);
    else admin_buffer_string(output, "null");
    admin_buffer_string(output, ",\"default_model\":");
    if (process->default_model) admin_json_string(output, process->default_model);
    else admin_buffer_string(output, "null");
    admin_buffer_string(output, ",\"children\":[");
    bool first = true;
    for (size_t i = 0; i < processes->count; ++i) {
        if (processes->items[i].parent != process->pid) continue;
        if (!first) admin_buffer_string(output, ",");
        first = false;
        admin_json_process_node(output, &processes->items[i], processes);
    }
    admin_buffer_string(output, "]}");
}

static void admin_json_process_group(AdminBuffer *output, const AdminProcesses *processes) {
    size_t index, count = 0;
    long rss = 0;
    char number[64];
    admin_buffer_string(output, "{\"roots\":[");
    for (index = 0; index < processes->count; ++index) {
        bool child = false;
        for (size_t other = 0; other < processes->count; ++other)
            if (processes->items[other].pid == processes->items[index].parent) child = true;
        if (child) continue;
        if (count++) admin_buffer_string(output, ",");
        admin_json_process_node(output, &processes->items[index], processes);
        size_t stack_count = 1, stack[1024];
        stack[0] = index;
        while (stack_count) {
            size_t node = stack[--stack_count];
            rss += processes->items[node].rss * 1024;
            for (size_t child = 0; child < processes->count && stack_count < 1024; ++child)
                if (processes->items[child].parent == processes->items[node].pid)
                    stack[stack_count++] = child;
        }
    }
    admin_buffer_string(output, "],\"footprint\":");
    snprintf(number, sizeof(number), "%ld", rss);
    admin_buffer_string(output, number);
    admin_buffer_string(output, ",\"rss\":");
    admin_buffer_string(output, number);
    admin_buffer_string(output, ",\"count\":");
    snprintf(number, sizeof(number), "%lu", (unsigned long)count);
    admin_buffer_string(output, number);
    admin_buffer_string(output, "}");
}

static int admin_print_all_processes(const AdminPaths *paths) {
    AdminBuffer output = {0};
    AdminPaths item = {0};
    AdminProcesses processes = {0};
    AnankeDashboardSandbox *sandboxes = NULL;
    size_t count = 0;
    char error[512];
    if (ananke_dashboard_sandboxes(paths->ananke, &sandboxes, &count, error, sizeof error)) {
        admin_error("%s", error);
        return 1;
    }
    admin_buffer_string(&output, "{\"default\":");
    if (!admin_processes_scan(paths, &processes)) goto failed;
    admin_json_process_group(&output, &processes);
    admin_processes_free(&processes);
    for (size_t i = 0; i < count; ++i) {
        struct stat metadata;
        int shadowed = 0;
        for (size_t j = i + 1; j < count; ++j)
            if (!strcmp(sandboxes[i].name, sandboxes[j].name)) shadowed = 1;
        if (shadowed) continue;
        if (!sandboxes[i].attached || stat(sandboxes[i].path, &metadata) ||
            !S_ISDIR(metadata.st_mode)) continue;
        admin_paths_free(&item);
        item.name = admin_strdup(sandboxes[i].name);
        item.suite_home = admin_strdup(paths->suite_home);
        item.moirae = admin_format("%s/moirae", sandboxes[i].path);
        item.moirai = admin_format("%s/moirai", sandboxes[i].path);
        admin_buffer_string(&output, ",");
        admin_json_string(&output, sandboxes[i].name);
        admin_buffer_string(&output, ":");
        if (!admin_processes_scan(&item, &processes)) goto failed;
        admin_json_process_group(&output, &processes);
        admin_processes_free(&processes);
    }
    admin_buffer_string(&output, "}\n");
    fputs(output.text, stdout);
    admin_paths_free(&item);
    admin_buffer_free(&output);
    ananke_dashboard_sandboxes_free(sandboxes, count);
    return 0;
failed:
    admin_error("cannot inspect running processes");
    admin_processes_free(&processes);
    admin_paths_free(&item);
    admin_buffer_free(&output);
    ananke_dashboard_sandboxes_free(sandboxes, count);
    return 1;
}

static void admin_print_gateways(const AdminProcesses *processes) {
    size_t index;
    bool first = true;
    putchar('[');
    for (index = 0; index < processes->count; ++index) {
        AdminBuffer output = {0};
        if (!processes->items[index].gateway) continue;
        if (!first) putchar(',');
        first = false;
        admin_buffer_string(&output, "{\"pid\":");
        {
            char number[32];
            snprintf(number, sizeof(number), "%ld", (long)processes->items[index].pid);
            admin_buffer_string(&output, number);
        }
        admin_buffer_string(&output, ",\"socket\":");
        admin_json_string(&output, processes->items[index].socket);
        const AdminProcess *active = NULL;
        for (size_t candidate = 0; candidate < processes->count && !active; ++candidate) {
            if (!processes->items[candidate].model) continue;
            pid_t ancestor = processes->items[candidate].pid;
            for (size_t depth = 0; depth < processes->count && ancestor; ++depth) {
                size_t node = 0;
                for (; node < processes->count; ++node)
                    if (processes->items[node].pid == ancestor) break;
                if (node == processes->count) break;
                if (ancestor == processes->items[index].pid) {
                    active = &processes->items[candidate];
                    break;
                }
                ancestor = processes->items[node].parent;
            }
        }
        admin_buffer_string(&output, ",\"model\":");
        if (active) admin_json_string(&output, active->model);
        else admin_buffer_string(&output, "null");
        admin_buffer_string(&output, ",\"precision\":");
        if (active && active->precision) admin_json_string(&output, active->precision);
        else admin_buffer_string(&output, "null");
        admin_buffer_string(&output, ",\"default_model\":");
        if (processes->items[index].default_model)
            admin_json_string(&output, processes->items[index].default_model);
        else admin_buffer_string(&output, "null");
        admin_buffer_string(&output, ",\"target\":");
        {
            char *target = admin_format("unix:%s", processes->items[index].socket);
            admin_json_string(&output, target);
            free(target);
        }
        admin_buffer_string(&output, "}");
        fputs(output.text, stdout);
        admin_buffer_free(&output);
    }
    puts("]");
}

static void admin_print_proxies(const AdminProcesses *processes) {
    size_t index;
    bool first = true;
    putchar('[');
    for (index = 0; index < processes->count; ++index) {
        AdminBuffer output = {0};
        char url[PATH_MAX + 32], number[32];
        if (!processes->items[index].proxy) continue;
        if (!first) putchar(',');
        first = false;
        snprintf(url, sizeof(url), "http://%s:%d", processes->items[index].host, processes->items[index].port);
        admin_buffer_string(&output, "{\"pid\":");
        snprintf(number, sizeof(number), "%ld", (long)processes->items[index].pid);
        admin_buffer_string(&output, number);
        admin_buffer_string(&output, ",\"host\":");
        admin_json_string(&output, processes->items[index].host);
        admin_buffer_string(&output, ",\"port\":");
        snprintf(number, sizeof(number), "%d", processes->items[index].port);
        admin_buffer_string(&output, number);
        admin_buffer_string(&output, ",\"url\":");
        admin_json_string(&output, url);
        admin_buffer_string(&output, "}");
        fputs(output.text, stdout);
        admin_buffer_free(&output);
    }
    puts("]");
}

static pid_t admin_spawn(const char *program, char *const arguments[], int log_descriptor,
                         const AdminPaths *paths, const AdminSettings *settings,
                         bool preload_allocator) {
    pid_t child = 0;
    posix_spawn_file_actions_t actions;
    posix_spawnattr_t attributes;
    char **env = NULL;
    char **allocated_env = NULL;
    size_t env_count = 0;
    size_t allocated_count = 0;
    char *entry;
    char *proteus = NULL;
#ifdef __APPLE__
    const char *preload_name = "DYLD_INSERT_LIBRARIES";
#else
    const char *preload_name = "LD_PRELOAD";
#endif
    bool use_proteus = settings->proteus && preload_allocator;
    const char *previous_preload = use_proteus ? getenv(preload_name) : NULL;
    if (use_proteus) {
        proteus = admin_proteus_path(paths);
        if (!proteus || !admin_readable_file(proteus)) {
            free(proteus);
            errno = ENOENT;
            return -1;
        }
    }
    int spawn_error = posix_spawn_file_actions_init(&actions);
    if (spawn_error) { free(proteus); errno = spawn_error; return -1; }
    spawn_error = posix_spawnattr_init(&attributes);
    if (spawn_error) {
        posix_spawn_file_actions_destroy(&actions);
        free(proteus);
        errno = spawn_error;
        return -1;
    }
    if (log_descriptor >= 0) {
        spawn_error = posix_spawn_file_actions_adddup2(&actions, log_descriptor, STDOUT_FILENO);
        if (!spawn_error) spawn_error = posix_spawn_file_actions_adddup2(&actions, log_descriptor, STDERR_FILENO);
    } else {
        spawn_error = posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO, "/dev/null", O_WRONLY, 0);
        if (!spawn_error) spawn_error = posix_spawn_file_actions_addopen(&actions, STDERR_FILENO, "/dev/null", O_WRONLY, 0);
    }
    if (!spawn_error) spawn_error = posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, "/dev/null", O_RDONLY, 0);
    if (spawn_error) { errno = spawn_error; goto fail; }
    while (environ[env_count]) env_count++;
    env = calloc(env_count + 16, sizeof *env);
    allocated_env = calloc(env_count + 16, sizeof *allocated_env);
    if (!env || !allocated_env) goto fail;
    env_count = 0;
    for (char **cursor = environ; *cursor; cursor++) {
        if (!strncmp(*cursor, "MOIRAE_PATH=", 12) ||
            !strncmp(*cursor, "MOIRAI_PATH=", 12) ||
            !strncmp(*cursor, "MOIRAE_KV_CACHE_LIMIT_BYTES=", 29) ||
            !strncmp(*cursor, "MYTH_OF_ER_HOME=", 16) ||
            !strncmp(*cursor, "MOIRAI_DEFAULT_SYSTEM_FILE=", 27) ||
            !strncmp(*cursor, "MOIRAI_BUILTIN_MCP=", sizeof("MOIRAI_BUILTIN_MCP=") - 1) ||
            (use_proteus && !strncmp(*cursor, preload_name, strlen(preload_name)) &&
             (*cursor)[strlen(preload_name)] == '='))
            continue;
        env[env_count++] = *cursor;
    }
    entry = admin_format("MOIRAE_PATH=%s", paths->moirae);
    if (entry) { env[env_count++] = entry; allocated_env[allocated_count++] = entry; }
    entry = admin_format("MOIRAI_PATH=%s", paths->moirai);
    if (entry) { env[env_count++] = entry; allocated_env[allocated_count++] = entry; }
    entry = admin_format("MYTH_OF_ER_HOME=%s", paths->suite_home);
    if (entry) { env[env_count++] = entry; allocated_env[allocated_count++] = entry; }
    if (use_proteus) {
        entry = previous_preload && *previous_preload ?
            admin_format("%s=%s:%s", preload_name, proteus, previous_preload) :
            admin_format("%s=%s", preload_name, proteus);
        if (entry) { env[env_count++] = entry; allocated_env[allocated_count++] = entry; }
    }
    if (settings->kv_limit) {
        entry = admin_format("MOIRAE_KV_CACHE_LIMIT_BYTES=%llu", (unsigned long long)settings->kv_limit);
        if (entry) { env[env_count++] = entry; allocated_env[allocated_count++] = entry; }
    }
    char *prompt_file = admin_format("%s/settings/%s.system.txt", paths->ananke, paths->name);
    if (prompt_file) {
        struct stat metadata;
        if (stat(prompt_file, &metadata) == 0) {
            entry = admin_format("MOIRAI_DEFAULT_SYSTEM_FILE=%s", prompt_file);
            if (entry) { env[env_count++] = entry; allocated_env[allocated_count++] = entry; }
        }
        free(prompt_file);
    }
    char *templates = admin_format("%s/share/chat_templates.json", paths->moirai);
    if (templates) {
        struct stat metadata;
        if (getenv("ANANKE_CHAT_TEMPLATES") == NULL && stat(templates, &metadata) == 0) {
            entry = admin_format("ANANKE_CHAT_TEMPLATES=%s", templates);
            if (entry) { env[env_count++] = entry; allocated_env[allocated_count++] = entry; }
        }
        free(templates);
    }
    if (settings->managed) {
        const char *choices[3] = {"clock", "timers", "reflection"};
        bool enabled[3] = {settings->clock_on, settings->timers_on, settings->reflection_on};
        AdminBuffer value = {0};
        size_t count = 0;
        for (size_t index = 0; index < 3; ++index) {
            if (!enabled[index]) continue;
            if (count++) admin_buffer_string(&value, ",");
            admin_buffer_string(&value, choices[index]);
        }
        if (value.text) {
            entry = admin_format("MOIRAI_BUILTIN_MCP=%s", value.text);
            if (entry) { env[env_count++] = entry; allocated_env[allocated_count++] = entry; }
        } else {
            entry = strdup("MOIRAI_BUILTIN_MCP=");
            if (entry) { env[env_count++] = entry; allocated_env[allocated_count++] = entry; }
        }
        admin_buffer_free(&value);
    }
    env[env_count] = NULL;
    spawn_error = posix_spawnattr_setflags(&attributes, POSIX_SPAWN_SETPGROUP);
    if (!spawn_error) spawn_error = posix_spawnattr_setpgroup(&attributes, 0);
    if (!spawn_error) spawn_error = posix_spawn(&child, program, &actions, &attributes, arguments, env);
    posix_spawn_file_actions_destroy(&actions);
    posix_spawnattr_destroy(&attributes);
    for (size_t i = 0; i < allocated_count; i++) free(allocated_env[i]);
    free(allocated_env);
    free(env);
    free(proteus);
    if (spawn_error) { errno = spawn_error; return -1; }
    return child;
fail:
    posix_spawn_file_actions_destroy(&actions);
    posix_spawnattr_destroy(&attributes);
    for (size_t i = 0; i < allocated_count; i++) free(allocated_env[i]);
    free(allocated_env);
    free(env);
    free(proteus);
    return -1;
}

static bool admin_open_log(const char *path, int *descriptor) {
    char *directory = admin_format("%s", path);
    char *slash;
    if (!directory) return false;
    slash = strrchr(directory, '/');
    if (slash) {
        *slash = '\0';
        if (!admin_mkdir_private(directory)) {
            free(directory);
            return false;
        }

    }
    free(directory);
    *descriptor = open(path, O_WRONLY | O_CREAT | O_APPEND, 0600);
    return *descriptor >= 0;
}

static int admin_start_lock(const AdminPaths *paths) {
    char *directory = admin_format("%s/gateway", paths->ananke);
    char *path = admin_format("%s/gateway/%s.start.lock", paths->ananke, paths->name);
    int fd;
    if (!directory || !path || !admin_mkdir_private(paths->ananke) ||
        !admin_mkdir_private(directory)) {
        free(directory);
        free(path);
        return -1;
    }
    fd = open(path, O_RDWR | O_CREAT, 0600);
    if (fd >= 0) {
        struct flock lock = {0};
        lock.l_type = F_WRLCK;
        lock.l_whence = SEEK_SET;
        if (fcntl(fd, F_SETLK, &lock)) {
            close(fd);
            fd = -1;
            errno = EWOULDBLOCK;
        }
    }
    free(directory);
    free(path);
    return fd;
}

static bool admin_check_binary(const char *path, const char *message) {
    struct stat metadata;
    if (stat(path, &metadata) == 0 && S_ISREG(metadata.st_mode) && access(path, X_OK) == 0) return true;
    admin_error("%s (%s)", message, path);
    return false;
}

static void admin_proxy_arguments(char **arguments, char *binary, char *socket_path, char *number) {
    arguments[0] = binary;
    arguments[1] = "--socket";
    arguments[2] = socket_path;
    arguments[3] = "--host";
    arguments[4] = "127.0.0.1";
    arguments[5] = "--port";
    arguments[6] = number;
    arguments[7] = "--reasoning";
    arguments[8] = "field";
    arguments[9] = NULL;
}

static int admin_start(const AdminPaths *paths, int proxy_port, bool proxy_explicit,
                       const char *model, bool json) {
    AdminProcesses processes = {0};
    AdminSettings settings;
    char *gateway_binary = NULL, *proxy_binary = NULL, *discovery = NULL, *config = NULL;
    char *config_path = NULL, *gateway_log = NULL, *proxy_log = NULL, *socket_path = NULL;
    char *check_args[5], *gateway_args[6], *proxy_args[10];
    int gateway_log_fd = -1, proxy_log_fd = -1, start_lock = -1;
    pid_t gateway_pid, proxy_pid = 0;
    int gateway_ready = 0, proxy_ready = 0;
    char number[16];
    size_t index;
    AnankeDiskResult disk = {0};
    struct stat sandbox_stat;
    if (strcmp(paths->name, "default") != 0) {
        if (!paths->attached) {
            admin_error("%s is detached; attach it first", paths->name);
            return 1;
        }
        if (!admin_absolute(paths->sandbox_root) || stat(paths->sandbox_root, &sandbox_stat) ||
            !S_ISDIR(sandbox_stat.st_mode)) {
            admin_error("%s is missing; attach its volume first", paths->name);
            return 1;
        }
    }
    start_lock = admin_start_lock(paths);
    if (start_lock < 0) {
        admin_error(errno == EWOULDBLOCK ? "another start is already in progress for %s" :
                    "cannot lock gateway start for %s", paths->name);
        return 1;
    }
    if (!admin_settings_load(paths, &settings)) {
        admin_error("cannot read settings");
        close(start_lock);
        return 1;
    }
    if (settings.proteus) {
        char *proteus = admin_proteus_path(paths);
        if (!proteus || !admin_readable_file(proteus)) {
            admin_error("Proteus is selected but is not installed (missing %s; run make install)",
                        proteus ? proteus : "<library>");
            free(proteus);
            close(start_lock);
            return 1;
        }
        free(proteus);
    }
    if (!admin_processes_scan(paths, &processes)) {
        admin_error("cannot inspect running processes");
        close(start_lock);
        return 1;
    }
    for (index = 0; index < processes.count; ++index) {
        if (processes.items[index].gateway) {
            admin_error("a gateway already runs against %s (pid %ld, socket %s); stop it first",
                        paths->name, (long)processes.items[index].pid, processes.items[index].socket);
            admin_processes_free(&processes);
            close(start_lock);
            return 1;
        }
    }
    if (settings.quota_seen && settings.quota > 0) {
        char error[512];
        uint64_t quota = (uint64_t)(settings.quota * 1024.0 * 1024.0 * 1024.0);
        if (ananke_dashboard_disk_collect(paths->ananke, paths->name, paths->moirae, paths->moirai,
                                          quota, 0, &disk, error, sizeof error)) {
            admin_error("cannot enforce disk quota: %s", error);
            goto failure;
        }
        settings.kv_limit = ananke_dashboard_kv_limit(&disk);
    }
    gateway_binary = admin_format("%s/bin/moirai", paths->moirai);
    if (!gateway_binary || !admin_check_binary(gateway_binary, "the gateway is not installed; build and install it first"))
        goto failure;
    discovery = admin_discover(gateway_binary, paths->moirae);
    if (!discovery || strstr(discovery, "\"models\"") == NULL) {
        admin_error("no model is installed under %s (install one first)", paths->moirae);
        goto failure;
    }
    if (model && !admin_json_models_has(discovery, model)) {
        admin_error("%s is not installed here", model);
        goto failure;
    }
    config = model ? admin_add_default_model(discovery, model) : admin_strdup(discovery);
    if (!config) goto failure;
    {
        char *with_idle = admin_apply_tool_suspension(
            config, settings.idle, settings.stop_on_tool_call, settings.stop_on_every_turn);
        if (with_idle) {
            free(config);
            config = with_idle;
        }
    }
    config_path = admin_format("%s/gateway/%s.json", paths->ananke, paths->name);
    {
        char *gateway_dir = admin_format("%s/gateway", paths->ananke);
        if (!gateway_dir || !admin_mkdir_private(paths->ananke) || !admin_mkdir_private(gateway_dir) ||
            !admin_write_private(config_path, config)) {
            free(gateway_dir);
            admin_error("cannot write gateway configuration %s", config_path);
            goto failure;
        }
        free(gateway_dir);
    }
    socket_path = admin_format("%s/run/moirai.sock", paths->moirai);
    check_args[0] = gateway_binary;
    check_args[1] = "--config";
    check_args[2] = config_path;
    check_args[3] = "--check-config";
    check_args[4] = NULL;
    if (!admin_execute(gateway_binary, check_args)) {
        admin_error("the gateway rejected the generated configuration");
        goto failure;
    }
    gateway_log = admin_format("%s/logs/%s.gateway.log", paths->ananke, paths->name);
    if (!gateway_log || !admin_open_log(gateway_log, &gateway_log_fd)) {
        admin_error("cannot open gateway log");
        goto failure;
    }
    {
        time_t now = time(NULL);
        char stamp[128];
        struct tm local;
        localtime_r(&now, &local);
        strftime(stamp, sizeof(stamp), "\n--- %Y-%m-%d %H:%M:%S: ", &local);
        dprintf(gateway_log_fd, "%s%s --config %s --socket %s\n", stamp, gateway_binary, config_path, socket_path);
    }
    gateway_args[0] = gateway_binary;
    gateway_args[1] = "--config";
    gateway_args[2] = config_path;
    gateway_args[3] = "--socket";
    gateway_args[4] = socket_path;
    gateway_args[5] = NULL;
    gateway_pid = admin_spawn(gateway_binary, gateway_args, gateway_log_fd, paths, &settings, true);
    close(gateway_log_fd);
    gateway_log_fd = -1;
    if (gateway_pid < 0) {
        admin_error("cannot start the gateway: %s", strerror(errno));
        goto failure;
    }
    gateway_ready = admin_wait_ready(gateway_pid, socket_path, 0, 20);
    if (gateway_ready < 0) {
        admin_error("the gateway stopped at once; see %s", gateway_log);
        goto failure_after_start;
    }
    if (proxy_port < 0) proxy_port = (int)settings.proxy_port;
    if (proxy_port > 0) {
        proxy_binary = admin_format("%s/bin/moirai-proxy", paths->moirai);
        if (!proxy_binary || !admin_check_binary(proxy_binary, "the proxy is not installed")) {
            if (proxy_explicit) goto failure_after_start;
            proxy_port = 0;
        } else {
            proxy_log = admin_format("%s/logs/%s.proxy.log", paths->ananke, paths->name);
            if (!proxy_log || !admin_open_log(proxy_log, &proxy_log_fd)) {
                if (proxy_explicit) {
                    admin_error("cannot open proxy log");
                    goto failure_after_start;
                }
                proxy_port = 0;
            } else {
                dprintf(proxy_log_fd, "\n--- proxy: %s --socket %s --host 127.0.0.1 --port %d --reasoning field\n",
                        proxy_binary, socket_path, proxy_port);
                snprintf(number, sizeof(number), "%d", proxy_port);
                admin_proxy_arguments(proxy_args, proxy_binary, socket_path, number);
                proxy_pid = admin_spawn(proxy_binary, proxy_args, proxy_log_fd, paths, &settings, false);
                close(proxy_log_fd);
                proxy_log_fd = -1;
                if (proxy_pid < 0) {
                    admin_error("cannot start the proxy: %s", strerror(errno));
                    goto failure_after_start;
                }
                proxy_ready = admin_wait_ready(proxy_pid, socket_path, proxy_port, 10);
            }
        }
    }
    if (json) {
        AdminBuffer output = {0};
        char pid_text[32];
        admin_buffer_string(&output, "{\"pid\":");
        snprintf(pid_text, sizeof(pid_text), "%ld", (long)gateway_pid);
        admin_buffer_string(&output, pid_text);
        admin_buffer_string(&output, ",\"socket\":");
        admin_json_string(&output, socket_path);
        admin_buffer_string(&output, ",\"config\":");
        admin_json_string(&output, config_path);
        admin_buffer_string(&output, ",\"log\":");
        admin_json_string(&output, gateway_log);
        admin_buffer_string(&output, ",\"ready\":");
        admin_buffer_string(&output, gateway_ready ? "true" : "false");
        admin_buffer_string(&output, ",\"proxy\":");
        if (proxy_pid > 0 && proxy_ready >= 0) {
            admin_buffer_string(&output, "{\"pid\":");
            snprintf(pid_text, sizeof(pid_text), "%ld", (long)proxy_pid);
            admin_buffer_string(&output, pid_text);
            admin_buffer_string(&output, ",\"host\":\"127.0.0.1\",\"port\":");
            snprintf(pid_text, sizeof(pid_text), "%d", proxy_port);
            admin_buffer_string(&output, pid_text);
            admin_buffer_string(&output, ",\"url\":\"http://127.0.0.1:");
            admin_buffer_string(&output, pid_text);
            admin_buffer_string(&output, "\",\"log\":");
            admin_json_string(&output, proxy_log);
            admin_buffer_string(&output, ",\"ready\":");
            admin_buffer_string(&output, proxy_ready ? "true" : "false");
            admin_buffer_string(&output, "}");
        } else {
            admin_buffer_string(&output, "null");
        }
        admin_buffer_string(&output, ",\"proxy_error\":");
        if (proxy_port > 0 && (proxy_pid <= 0 || proxy_ready < 0))
            admin_json_string(&output, proxy_ready < 0 ? "the proxy stopped at once" : "the proxy could not be started");
        else
            admin_buffer_string(&output, "null");
        admin_buffer_string(&output, ",\"disk\":");
        if (settings.quota_seen && settings.quota > 0) admin_disk_json(&output, &disk);
        else admin_buffer_string(&output, "null");
        admin_buffer_string(&output, "}\n");
        fputs(output.text, stdout);
        admin_buffer_free(&output);
    } else {
        printf("gateway %s on socket %s (pid %ld, log %s)\n",
               gateway_ready ? "ready" : "starting", socket_path, (long)gateway_pid, gateway_log);
        if (proxy_pid > 0)
            printf("proxy %s at http://127.0.0.1:%d/v1 (pid %ld, log %s)\n",
                   proxy_ready ? "ready" : "starting", proxy_port, (long)proxy_pid, proxy_log);
    }
    admin_processes_free(&processes);
    if (start_lock >= 0) close(start_lock);
    free(gateway_binary);
    free(proxy_binary);
    free(discovery);
    free(config);
    free(config_path);
    free(gateway_log);
    free(proxy_log);
    free(socket_path);
    ananke_dashboard_disk_free(&disk);
    return proxy_explicit && proxy_port > 0 && proxy_ready <= 0 ? 1 : 0;

failure_after_start:
    if (gateway_pid > 0) {
        kill(gateway_pid, SIGTERM);
        usleep(200000);
        kill(gateway_pid, SIGKILL);
    }
    if (proxy_pid > 0) {
        kill(proxy_pid, SIGTERM);
    }
failure:
    if (gateway_log_fd >= 0) close(gateway_log_fd);
    if (proxy_log_fd >= 0) close(proxy_log_fd);
    admin_processes_free(&processes);
    free(gateway_binary);
    free(proxy_binary);
    free(discovery);
    free(config);
    free(config_path);
    free(gateway_log);
    free(proxy_log);
    free(socket_path);
    ananke_dashboard_disk_free(&disk);
    return 1;
}

static bool admin_alive_same(pid_t pid, const char *command) {
    char* current = admin_pid_command(pid);
    bool same = current && command && !strcmp(current, command);
    free(current);
    return same;
}

static int admin_force_kill(pid_t pid) {
    pid_t group = getpgid(pid);
    if (group == pid) return kill(-pid, SIGKILL);
    return kill(pid, SIGKILL);
}

static int admin_stop(const AdminPaths *paths, bool force) {
    AdminProcesses processes = {0};
    pid_t pids[256];
    char* commands[256] = {0};
    size_t count = 0, index;
    int deadline = force ? 300 : 300;
    if (!admin_processes_scan(paths, &processes)) {
        admin_error("cannot inspect running processes");
        return 1;
    }
    for (index = 0; index < processes.count; ++index)
        if (processes.items[index].proxy && count < 256) {
            pids[count] = processes.items[index].pid;
            commands[count++] = admin_strdup(processes.items[index].command);
        }
    for (index = 0; index < processes.count; ++index)
        if (processes.items[index].gateway && count < 256) {
            pids[count] = processes.items[index].pid;
            commands[count++] = admin_strdup(processes.items[index].command);
        }
    if (!count) {
        admin_error("no gateway is running against %s", paths->name);
        admin_processes_free(&processes);
        return 1;
    }
    for (index = 0; index < count; ++index)
        if (admin_alive_same(pids[index], commands[index])) kill(pids[index], SIGTERM);
    for (index = 0; index < (size_t)deadline; ++index) {
        size_t running = 0, item;
        for (item = 0; item < count; ++item)
            if (admin_alive_same(pids[item], commands[item])) ++running;
        if (!running) break;
        usleep(100000);
    }
    if (force) {
        for (index = 0; index < count; ++index)
            if (admin_alive_same(pids[index], commands[index])) admin_force_kill(pids[index]);
        usleep(500000);
    }
    {
        bool still_running = false;
        char running[4096] = "";
        size_t running_n = 0;
        printf("stopped pid");
        for (index = 0; index < count; ++index) {
            if (admin_alive_same(pids[index], commands[index])) {
                still_running = true;
                int written = snprintf(running + running_n, sizeof running - running_n,
                                       "%s%ld", running_n ? " " : "", (long)pids[index]);
                if (written > 0 && (size_t)written < sizeof running - running_n)
                    running_n += (size_t)written;
            } else printf(" %ld", (long)pids[index]);
        }
        putchar('\n');
        for (index = 0; index < count; ++index) free(commands[index]);
        admin_processes_free(&processes);
        if (still_running) {
            if (force)
                admin_error("still running after --force: pid %s", running);
            else
                admin_error("still running after 30 seconds: pid %s "
                            "(use --force to kill the gateway and its process group)", running);
            return 1;
        }
    }
    return 0;
}

static int admin_log(const AdminPaths *paths, int lines) {
    char *path = admin_format("%s/logs/%s.gateway.log", paths->ananke, paths->name);
    FILE *file;
    long start = 0, end, position;
    int remaining = lines;
    if (!path) return 1;
    file = fopen(path, "rb");
    free(path);
    if (!file) return errno == ENOENT ? 0 : 1;
    fseek(file, 0, SEEK_END);
    end = ftell(file);
    position = end - 1;
    if (position >= 0) {
        start = end > 262144 ? end - 262144 : 0;
        while (position >= start) {
            fseek(file, position, SEEK_SET);
            if (fgetc(file) == '\n' && --remaining < 0) {
                start = position + 1;
                break;
            }
            --position;
        }
    }
    fseek(file, start, SEEK_SET);
    {
        char block[4096];
        size_t length;
        while ((length = fread(block, 1, sizeof(block), file)) != 0) fwrite(block, 1, length, stdout);
    }
    fclose(file);
    return 0;
}

static bool admin_executable(const char *path) {
    struct stat metadata;
    return stat(path, &metadata) == 0 && S_ISREG(metadata.st_mode) && access(path, X_OK) == 0;
}

static char *admin_proteus_path(const AdminPaths *paths) {
#ifdef __APPLE__
    return admin_format("%s/lib/libproteus-cr3.dylib", paths->moirai);
#else
    return admin_format("%s/lib/libproteus-cr3.so", paths->moirai);
#endif
}

static bool admin_readable_file(const char *path) {
    struct stat metadata;
    return stat(path, &metadata) == 0 && S_ISREG(metadata.st_mode) &&
           access(path, R_OK) == 0;
}

static int admin_settings_json(const AdminPaths *paths) {
    AdminSettings settings;
    char *prompt_path, *prompt = NULL, *templates, *builtins, *program, *proteus_library;
    char error[512];
    bool clocks[3], installed[3], proteus_available;
    const char *names[3] = {"clock", "timers", "reflection"};
    AdminBuffer output = {0};
    size_t index;
    if (!admin_settings_load(paths, &settings)) {
        admin_error("cannot read settings");
        return 1;
    }
    prompt_path = admin_format("%s/settings/%s.system.txt", paths->ananke, paths->name);
    if (!prompt_path) {
        admin_error("cannot allocate prompt path");
        return 1;
    }
    prompt = ananke_dashboard_prompt_get(paths->ananke, paths->name, error, sizeof error);
    if (!prompt) {
        admin_error("%s", error);
        free(prompt_path);
        return 1;
    }
    templates = admin_format("%s/share/chat_templates.json", paths->moirai);
    proteus_library = admin_proteus_path(paths);
    proteus_available = proteus_library && admin_readable_file(proteus_library);
    clocks[0] = settings.clock_on;
    clocks[1] = settings.timers_on;
    clocks[2] = settings.reflection_on;
    for (index = 0; index < 3; ++index) {
        program = admin_format("%s/bin/moirai-%s", paths->moirai, names[index]);
        installed[index] = program && admin_executable(program);
        free(program);
    }
    admin_buffer_string(&output, "{\"name\":");
    admin_json_string(&output, paths->name);
    admin_buffer_string(&output, ",\"prompt\":");
    admin_json_string(&output, prompt);
    admin_buffer_string(&output, ",\"prompt_file\":");
    admin_json_string(&output, prompt_path);
    admin_buffer_string(&output, ",\"max_prompt_bytes\":65536,\"managed\":");
    admin_buffer_string(&output, settings.managed ? "true" : "false");
    admin_buffer_string(&output, ",\"builtin_mcp\":{");
    for (index = 0; index < 3; ++index) {
        if (index) admin_buffer_string(&output, ",");
        admin_json_string(&output, names[index]);
        admin_buffer_string(&output, ":{\"on\":");
        admin_buffer_string(&output, clocks[index] ? "true" : "false");
        admin_buffer_string(&output, ",\"installed\":");
        admin_buffer_string(&output, installed[index] ? "true" : "false");
        admin_buffer_string(&output, "}");
    }
    admin_buffer_string(&output, "},\"tool_calls\":");
    admin_buffer_string(&output, settings.tool_calls ? "true" : "false");
    admin_buffer_string(&output, ",\"idle_suspend_seconds\":");
    {
        char number[64];
        snprintf(number, sizeof(number), "%ld", settings.idle);
        admin_buffer_string(&output, number);
        admin_buffer_string(&output, ",\"stop_on_tool_call\":");
        admin_buffer_string(&output, settings.stop_on_tool_call ? "true" : "false");
        admin_buffer_string(&output, ",\"stop_on_every_turn\":");
        admin_buffer_string(&output, settings.stop_on_every_turn ? "true" : "false");
        admin_buffer_string(&output, ",\"disk_quota_gib\":");
        snprintf(number, sizeof(number), "%.17g", settings.quota);
        admin_buffer_string(&output, number);
        admin_buffer_string(&output, ",\"proxy_port\":");
        snprintf(number, sizeof(number), "%ld", settings.proxy_port);
        admin_buffer_string(&output, number);
    }
    admin_buffer_string(&output, ",\"allocator\":");
    admin_json_string(&output, settings.proteus ? "proteus" : "system");
    admin_buffer_string(&output, ",\"proteus_available\":");
    admin_buffer_string(&output, proteus_available ? "true" : "false");
    admin_buffer_string(&output, ",\"proteus_library\":");
    admin_json_string(&output, proteus_library);
    admin_buffer_string(&output, ",\"environment\":{\"MOIRAE_PATH\":");
    admin_json_string(&output, paths->moirae);
    admin_buffer_string(&output, ",\"MOIRAI_PATH\":");
    admin_json_string(&output, paths->moirai);
    if (templates && access(templates, R_OK) == 0) {
        admin_buffer_string(&output, ",\"ANANKE_CHAT_TEMPLATES\":");
        admin_json_string(&output, templates);
    }
    if (prompt && admin_trim(prompt)[0]) {
        admin_buffer_string(&output, ",\"MOIRAI_DEFAULT_SYSTEM_FILE\":");
        admin_json_string(&output, prompt_path);
    }
    if (settings.managed) {
        admin_buffer_string(&output, ",\"MOIRAI_BUILTIN_MCP\":");
        builtins = admin_strdup("");
        for (index = 0; index < 3; ++index) {
            if (!clocks[index]) continue;
            char *joined = *builtins ? admin_format("%s,%s", builtins, names[index]) :
                                      admin_strdup(names[index]);
            free(builtins);
            builtins = joined;
        }
        admin_json_string(&output, builtins);
        free(builtins);
    }
    if (settings.proteus && proteus_available) {
#ifdef __APPLE__
        admin_buffer_string(&output, ",\"DYLD_INSERT_LIBRARIES\":");
#else
        admin_buffer_string(&output, ",\"LD_PRELOAD\":");
#endif
        admin_json_string(&output, proteus_library);
    }
    admin_buffer_string(&output, "}}\n");
    fputs(output.text, stdout);
    admin_buffer_free(&output);
    free(prompt_path);
    free(prompt);
    free(templates);
    free(proteus_library);
    return 0;
}

static bool admin_hex_session_name(const char *name) {
    size_t index;
    if (strlen(name) != 16) return false;
    for (index = 0; index < 16; ++index)
        if (!isxdigit((unsigned char)name[index])) return false;
    return true;
}

static size_t admin_count_sessions(const char *root) {
    char *path = admin_format("%s/session", root);
    DIR *directory;
    struct dirent *entry;
    size_t count = 0;
    if (!path) return 0;
    directory = opendir(path);
    if (!directory) {
        free(path);
        return 0;
    }
    while ((entry = readdir(directory)) != NULL) {
        struct stat metadata;
        char *candidate;
        if (!admin_hex_session_name(entry->d_name)) continue;
        candidate = admin_format("%s/%s", path, entry->d_name);
        if (candidate && stat(candidate, &metadata) == 0 && S_ISDIR(metadata.st_mode)) ++count;
        free(candidate);
    }
    closedir(directory);
    free(path);
    return count;
}

static bool admin_directory_exists(const char *path) {
    struct stat metadata;
    return stat(path, &metadata) == 0 && S_ISDIR(metadata.st_mode);
}

static void admin_settings_summary_json(AdminBuffer *output, const AdminPaths *paths) {
    AdminSettings settings;
    char *prompt = admin_format("%s/settings/%s.system.txt", paths->ananke, paths->name);
    struct stat metadata;
    const char *names[] = {"clock", "timers", "reflection"};
    bool enabled[3];
    bool first = true;
    char number[64];
    admin_settings_load(paths, &settings);
    admin_buffer_string(output, "{\"prompt\":");
    admin_buffer_string(output, prompt && stat(prompt, &metadata) == 0 ? "true" : "false");
    free(prompt);
    admin_buffer_string(output, ",\"managed\":");
    admin_buffer_string(output, settings.managed ? "true" : "false");
    admin_buffer_string(output, ",\"tool_calls\":");
    admin_buffer_string(output, settings.tool_calls ? "true" : "false");
    admin_buffer_string(output, ",\"idle_suspend_seconds\":");
    snprintf(number, sizeof number, "%ld", settings.idle);
    admin_buffer_string(output, number);
    admin_buffer_string(output, ",\"stop_on_tool_call\":");
    admin_buffer_string(output, settings.stop_on_tool_call ? "true" : "false");
    admin_buffer_string(output, ",\"stop_on_every_turn\":");
    admin_buffer_string(output, settings.stop_on_every_turn ? "true" : "false");
    admin_buffer_string(output, ",\"disk_quota_gib\":");
    snprintf(number, sizeof number, "%.17g", settings.quota);
    admin_buffer_string(output, number);
    admin_buffer_string(output, ",\"proxy_port\":");
    snprintf(number, sizeof number, "%ld", settings.proxy_port);
    admin_buffer_string(output, number);
    admin_buffer_string(output, ",\"allocator\":");
    admin_json_string(output, settings.proteus ? "proteus" : "system");
    admin_buffer_string(output, ",\"builtin_mcp\":[");
    enabled[0] = settings.clock_on;
    enabled[1] = settings.timers_on;
    enabled[2] = settings.reflection_on;
    for (size_t i = 0; i < 3; ++i) if (enabled[i]) {
        if (!first) admin_buffer_string(output, ",");
        first = false;
        admin_json_string(output, names[i]);
    }
    admin_buffer_string(output, "]}");
}

typedef struct {
    char *name;
    long long aot_bytes, own_bytes;
    size_t programs, aot, linked, broken;
    bool precision_fp16, precision_q8, precision_q4;
} AdminModel;

static bool admin_aot_file(const char *name, off_t size) {
    size_t length = strlen(name);
    return (length >= 8 && !strcmp(name + length - 8, "_aot.bin")) ||
           (length >= 4 && !strcmp(name + length - 4, ".aot")) ||
           size >= 256LL * 1024LL * 1024LL;
}

static bool admin_ends_with(const char *text, const char *suffix) {
    size_t a = strlen(text), b = strlen(suffix);
    return a >= b && !strcmp(text + a - b, suffix);
}

static void admin_model_walk(AdminModel *model, const char *root) {
    struct dirent **entries = NULL;
    int count = scandir(root, &entries, NULL, alphasort);
    if (count < 0) return;
    for (int i = 0; i < count; ++i) {
        struct stat link, target;
        char *path = admin_format("%s/%s", root, entries[i]->d_name);
        if (!path || !strcmp(entries[i]->d_name, ".") || !strcmp(entries[i]->d_name, "..")) {
            free(path);
            free(entries[i]);
            continue;
        }
        if (lstat(path, &link)) ++model->broken;
        else if (S_ISDIR(link.st_mode)) admin_model_walk(model, path);
        else {
            bool linked = S_ISLNK(link.st_mode);
            bool broken = linked && stat(path, &target);
            struct stat effective = linked && !broken ? target : link;
            if (broken) effective.st_size = 0;
            if (broken) ++model->broken;
            if (admin_aot_file(entries[i]->d_name, effective.st_size)) {
                ++model->aot;
                model->aot_bytes += effective.st_size;
                if (linked) ++model->linked;
                else model->own_bytes += effective.st_size;
                const char *slash = strrchr(root, '/');
                const char *parent = slash ? slash + 1 : root;
                if (!strcmp(parent, "fp16")) model->precision_fp16 = true;
                else if (!strcmp(parent, "q8_0")) model->precision_q8 = true;
                else if (!strcmp(parent, "q4_k_m")) model->precision_q4 = true;
            } else {
                if (!S_ISDIR(effective.st_mode) && (effective.st_mode & 0111)) ++model->programs;
                if (!linked) model->own_bytes += effective.st_size;
            }
        }
        free(path);
        free(entries[i]);
    }
    free(entries);
}

/* Which bin/ family owns a top-level <root>/weights/ file, or NULL. MiniLM
 * and RWKV-7 keep their AOT weights in weights/ rather than beside their
 * programs, so without this their Weights column would read 0. */
static const char *admin_top_level_weight_family(const char *name) {
    if (!strcmp(name, "all-MiniLM-L6-v2.aot")) return "minilm";
    if (!strncmp(name, "rwkv7-", 6) && admin_ends_with(name, ".aot")) return "rwkv7";
    return NULL;
}

static AdminModel *admin_find_model(AdminModel *models, size_t count, const char *name) {
    for (size_t i = 0; i < count; ++i)
        if (!strcmp(models[i].name, name)) return &models[i];
    return NULL;
}

static size_t admin_models_json(AdminBuffer *output, const char *root) {
    char *bin = admin_format("%s/bin", root);
    struct dirent **entries = NULL;
    int count = bin ? scandir(bin, &entries, NULL, alphasort) : -1;
    AdminModel *models = NULL;
    size_t nmodels = 0, capacity = 0, broken_total = 0;
    if (count >= 0) for (int i = 0; i < count; ++i) {
        char *path = admin_format("%s/%s", bin, entries[i]->d_name);
        struct stat metadata;
        if (path && entries[i]->d_name[0] != '.' && stat(path, &metadata) == 0 &&
            S_ISDIR(metadata.st_mode)) {
            if (nmodels == capacity) {
                size_t next = capacity ? capacity * 2 : 8;
                AdminModel *grown = realloc(models, next * sizeof *grown);
                if (!grown) {
                    free(path);
                    free(entries[i]);
                    break;
                }
                models = grown;
                capacity = next;
            }
            memset(&models[nmodels], 0, sizeof models[nmodels]);
            models[nmodels].name = admin_strdup(entries[i]->d_name);
            admin_model_walk(&models[nmodels], path);
            ++nmodels;
        }
        free(path);
        free(entries[i]);
    }
    free(entries);
    free(bin);
    /* Fold <root>/weights/ AOT files into the family that owns them. */
    {
        char *weights_dir = admin_format("%s/weights", root);
        struct dirent **weight_entries = NULL;
        int weight_count = weights_dir ? scandir(weights_dir, &weight_entries, NULL, alphasort) : -1;
        if (weight_count >= 0) for (int i = 0; i < weight_count; ++i) {
            const char *family_name = admin_top_level_weight_family(weight_entries[i]->d_name);
            char *path = admin_format("%s/%s", weights_dir, weight_entries[i]->d_name);
            struct stat link, target;
            if (family_name && path && lstat(path, &link) == 0 &&
                (S_ISREG(link.st_mode) || S_ISLNK(link.st_mode))) {
                AdminModel *model = admin_find_model(models, nmodels, family_name);
                if (!model) {
                    if (nmodels == capacity) {
                        size_t next = capacity ? capacity * 2 : 8;
                        AdminModel *grown = realloc(models, next * sizeof *grown);
                        if (!grown) {
                            free(path);
                            free(weight_entries[i]);
                            break;
                        }
                        models = grown;
                        capacity = next;
                    }
                    memset(&models[nmodels], 0, sizeof models[nmodels]);
                    models[nmodels].name = admin_strdup(family_name);
                    model = &models[nmodels++];
                }
                if (model) {
                    bool linked = S_ISLNK(link.st_mode);
                    bool broken = linked && stat(path, &target);
                    struct stat effective = linked && !broken ? target : link;
                    if (broken) effective.st_size = 0;
                    if (broken) ++model->broken;
                    if (admin_aot_file(weight_entries[i]->d_name, effective.st_size)) {
                        ++model->aot;
                        model->aot_bytes += effective.st_size;
                        if (linked) ++model->linked;
                        else model->own_bytes += effective.st_size;
                    }
                }
            }
            free(path);
            free(weight_entries[i]);
        }
        free(weight_entries);
        free(weights_dir);
    }
    admin_buffer_string(output, "[");
    for (size_t i = 0; i < nmodels; ++i) {
        const AdminModel *model = &models[i];
        char number[32];
        if (i) admin_buffer_string(output, ",");
        admin_buffer_string(output, "{\"name\":");
        admin_json_string(output, model->name);
        admin_buffer_string(output, ",\"precisions\":[");
        bool comma = false;
        if (model->precision_fp16) admin_buffer_string(output, "\"fp16\""), comma = true;
        if (model->precision_q8) {
            if (comma) admin_buffer_string(output, ",");
            admin_buffer_string(output, "\"q8_0\"");
            comma = true;
        }
        if (model->precision_q4) {
            if (comma) admin_buffer_string(output, ",");
            admin_buffer_string(output, "\"q4_k_m\"");
        }
        admin_buffer_string(output, "],\"programs\":");
        snprintf(number, sizeof number, "%lu", (unsigned long)model->programs);
        admin_buffer_string(output, number);
        admin_buffer_string(output, ",\"aot\":");
        snprintf(number, sizeof number, "%lu", (unsigned long)model->aot);
        admin_buffer_string(output, number);
        admin_buffer_string(output, ",\"aot_bytes\":");
        snprintf(number, sizeof number, "%lld", model->aot_bytes);
        admin_buffer_string(output, number);
        admin_buffer_string(output, ",\"linked\":");
        snprintf(number, sizeof number, "%lu", (unsigned long)model->linked);
        admin_buffer_string(output, number);
        admin_buffer_string(output, ",\"broken\":");
        snprintf(number, sizeof number, "%lu", (unsigned long)model->broken);
        admin_buffer_string(output, number);
        admin_buffer_string(output, ",\"own_bytes\":");
        snprintf(number, sizeof number, "%lld", model->own_bytes);
        admin_buffer_string(output, number);
        admin_buffer_string(output, "}");
        broken_total += model->broken;
    }
    admin_buffer_string(output, "]");
    for (size_t i = 0; i < nmodels; ++i) free(models[i].name);
    free(models);
    return broken_total;
}

static size_t admin_described_files_json(AdminBuffer *output, const char *root,
                                         const char *relative, bool directories,
                                         bool programs_only) {
    char *directory = admin_format("%s/%s", root, relative);
    struct dirent **entries = NULL;
    int count = directory ? scandir(directory, &entries, NULL, alphasort) : -1;
    size_t first = 0, broken = 0;
    admin_buffer_string(output, "[");
    if (count >= 0) for (int i = 0; i < count; ++i) {
        char *path = admin_format("%s/%s", directory, entries[i]->d_name);
        struct stat link, target;
        if (!path || entries[i]->d_name[0] == '.' || lstat(path, &link)) {
            free(path);
            free(entries[i]);
            continue;
        }
        if (directories != !!S_ISDIR(link.st_mode)) {
            free(path);
            free(entries[i]);
            continue;
        }
        if (directories) {
            if (first++) admin_buffer_string(output, ",");
            admin_json_string(output, entries[i]->d_name);
        } else {
            bool linked = S_ISLNK(link.st_mode);
            bool is_broken = linked && stat(path, &target);
            off_t size = linked && !is_broken ? target.st_size : link.st_size;
            bool executable = !is_broken && (linked ? target.st_mode : link.st_mode) & 0111;
            if (is_broken) {
                free(path);
                free(entries[i]);
                continue;
            }
            if (programs_only && !executable) {
                free(path);
                free(entries[i]);
                continue;
            }
            if (first++) admin_buffer_string(output, ",");
            admin_buffer_string(output, "{\"path\":");
            admin_json_string(output, entries[i]->d_name);
            admin_buffer_string(output, ",\"link\":");
            if (linked) {
                char destination[PATH_MAX];
                ssize_t length = readlink(path, destination, sizeof destination - 1);
                if (length >= 0) destination[length] = '\0';
                admin_json_string(output, length >= 0 ? destination : "");
            } else admin_buffer_string(output, "\"\"");
            admin_buffer_string(output, ",\"broken\":");
            admin_buffer_string(output, is_broken ? "true" : "false");
            admin_buffer_string(output, ",\"size\":");
            char number[32];
            snprintf(number, sizeof number, "%lld", (long long)size);
            admin_buffer_string(output, number);
            admin_buffer_string(output, ",\"kind\":");
            const char *kind = admin_aot_file(entries[i]->d_name, size) ? "aot" :
                               admin_ends_with(entries[i]->d_name, ".metallib") ? "kernels" :
                               executable ? "program" : "other";
            admin_json_string(output, kind);
            admin_buffer_string(output, "}");
        }
        free(path);
        free(entries[i]);
    }
    free(entries);
    free(directory);
    admin_buffer_string(output, "]");
    return broken;
}

static void admin_installation_json(AdminBuffer *output, const AdminPaths *paths,
                                    const char *state, const char *display_path,
                                    const char *cloned_from, const char *created) {
    bool live = !strcmp(state, "default") || !strcmp(state, "attached");
    char number[32];
    admin_buffer_string(output, "{\"name\":");
    admin_json_string(output, paths->name);
    admin_buffer_string(output, ",\"state\":");
    admin_json_string(output, state);
    admin_buffer_string(output, ",\"path\":");
    admin_json_string(output, display_path);
    admin_buffer_string(output, ",\"cloned_from\":");
    admin_json_string(output, cloned_from);
    admin_buffer_string(output, ",\"created\":");
    admin_json_string(output, created);
    admin_buffer_string(output, ",\"settings\":");
    admin_settings_summary_json(output, paths);
    if (live) {
        size_t broken;
        admin_buffer_string(output, ",\"moirae\":{\"path\":");
        admin_json_string(output, paths->moirae);
        admin_buffer_string(output, ",\"exists\":");
        admin_buffer_string(output, admin_directory_exists(paths->moirae) ? "true" : "false");
        admin_buffer_string(output, ",\"models\":");
        broken = admin_models_json(output, paths->moirae);
        admin_buffer_string(output, ",\"weights\":");
        broken += admin_described_files_json(output, paths->moirae, "weights", false, false);
        admin_buffer_string(output, ",\"sources\":");
        admin_described_files_json(output, paths->moirae, "models", true, false);
        admin_buffer_string(output, ",\"sessions\":");
        snprintf(number, sizeof number, "%lu", (unsigned long)admin_count_sessions(paths->moirae));
        admin_buffer_string(output, number);
        admin_buffer_string(output, ",\"broken\":");
        snprintf(number, sizeof number, "%lu", (unsigned long)broken);
        admin_buffer_string(output, number);
        admin_buffer_string(output, "},\"moirai\":{\"path\":");
        admin_json_string(output, paths->moirai);
        admin_buffer_string(output, ",\"exists\":");
        admin_buffer_string(output, admin_directory_exists(paths->moirai) ? "true" : "false");
        admin_buffer_string(output, ",\"programs\":");
        admin_described_files_json(output, paths->moirai, "bin", false, true);
        admin_buffer_string(output, ",\"conversations\":");
        snprintf(number, sizeof number, "%lu", (unsigned long)admin_count_sessions(paths->moirai));
        admin_buffer_string(output, number);
        admin_buffer_string(output, "}");
    }
    admin_buffer_string(output, "}");
}

static int admin_status_json(const AdminPaths *paths, bool with_processes) {
    AdminBuffer output = {0};
    AdminPaths item_paths = {0};
    AdminProcesses processes = {0};
    AnankeDashboardSandbox *sandboxes = NULL;
    size_t sandbox_count = 0;
    char number[64], error[512] = "";
    if (ananke_dashboard_sandboxes(paths->ananke, &sandboxes, &sandbox_count, error, sizeof error)) {
        admin_error("%s", error);
        return 1;
    }
    admin_buffer_string(&output, "{\"time\":");
    snprintf(number, sizeof number, "%.0f", (double)time(NULL));
    admin_buffer_string(&output, number);
    admin_buffer_string(&output, ",\"installations\":[");
    admin_installation_json(&output, paths, "default", paths->moirae, "", "");
    for (size_t i = 0; i < sandbox_count; ++i) {
        int shadowed = 0;
        for (size_t j = i + 1; j < sandbox_count; ++j)
            if (!strcmp(sandboxes[i].name, sandboxes[j].name)) shadowed = 1;
        if (shadowed) continue;
        struct stat metadata;
        const char *state = sandboxes[i].attached ?
            (stat(sandboxes[i].path, &metadata) == 0 && S_ISDIR(metadata.st_mode) ? "attached" : "missing") :
            "detached";
        admin_paths_free(&item_paths);
        item_paths.name = admin_strdup(sandboxes[i].name);
        item_paths.suite_home = admin_strdup(paths->suite_home);
        item_paths.ananke = admin_strdup(paths->ananke);
        item_paths.sandbox_root = admin_strdup(sandboxes[i].path);
        item_paths.moirae = admin_format("%s/moirae", sandboxes[i].path);
        item_paths.moirai = admin_format("%s/moirai", sandboxes[i].path);
        item_paths.attached = sandboxes[i].attached;
        admin_buffer_string(&output, ",");
        admin_installation_json(&output, &item_paths, state, sandboxes[i].path,
                                sandboxes[i].cloned_from, sandboxes[i].created);
    }
    admin_buffer_string(&output, "]");
    if (with_processes) {
        admin_buffer_string(&output, ",\"processes\":{\"default\":");
        if (!admin_processes_scan(paths, &processes)) goto process_failure;
        admin_json_process_group(&output, &processes);
        admin_processes_free(&processes);
        for (size_t i = 0; i < sandbox_count; ++i) {
            struct stat metadata;
            int shadowed = 0;
            for (size_t j = i + 1; j < sandbox_count; ++j)
                if (!strcmp(sandboxes[i].name, sandboxes[j].name)) shadowed = 1;
            if (shadowed) continue;
            if (!sandboxes[i].attached || stat(sandboxes[i].path, &metadata) ||
                !S_ISDIR(metadata.st_mode)) continue;
            admin_paths_free(&item_paths);
            item_paths.name = admin_strdup(sandboxes[i].name);
            item_paths.suite_home = admin_strdup(paths->suite_home);
            item_paths.ananke = admin_strdup(paths->ananke);
            item_paths.moirae = admin_format("%s/moirae", sandboxes[i].path);
            item_paths.moirai = admin_format("%s/moirai", sandboxes[i].path);
            admin_buffer_string(&output, ",");
            admin_json_string(&output, sandboxes[i].name);
            admin_buffer_string(&output, ":");
            if (!admin_processes_scan(&item_paths, &processes)) goto process_failure;
            admin_json_process_group(&output, &processes);
            admin_processes_free(&processes);
        }
        admin_buffer_string(&output, "}");
    }
    admin_buffer_string(&output, "}\n");
    fputs(output.text, stdout);
    admin_buffer_free(&output);
    admin_paths_free(&item_paths);
    ananke_dashboard_sandboxes_free(sandboxes, sandbox_count);
    return 0;
process_failure:
    admin_error("cannot inspect running processes");
    admin_buffer_free(&output);
    admin_processes_free(&processes);
    admin_paths_free(&item_paths);
    ananke_dashboard_sandboxes_free(sandboxes, sandbox_count);
    return 1;
}

static void admin_usage(void) {
    fputs("usage: ananke-admin [--home PATH] COMMAND NAME [OPTIONS]\n"
          "commands:\n"
          "  processes --json\n"
          "  status --json [--no-processes]\n"
          "  gateways NAME --json\n"
          "  proxies NAME --json\n"
          "  start NAME [--proxy-port N|0] [--model ID] [--json]\n"
          "  stop NAME [--force]\n"
          "  log NAME [--lines N]\n"
          "  settings NAME --json\n"
          "  disk NAME --collect --json\n"
          "  prompt NAME get|set|clear [--text TEXT|--file PATH]\n"
          "  approvals --socket PATH [--approve ID|--deny ID|--suspend ID] --json\n"
          "  gateway-models NAME --json\n", stderr);
    fputs("  attach PATH [--name NAME] [--force]\n"
          "  detach NAME [--force]\n"
          "  forget NAME\n"
          "  proxy NAME PORT|off\n"
          "  allocator NAME system|proteus\n"
          "  idle-suspend NAME SECONDS|off\n"
          "  stop-on-tool-call NAME on|off\n"
          "  stop-on-every-turn NAME on|off\n"
          "  display NAME on|off\n"
          "  mcp NAME on|off SERVER [--force]\n"
          "  disk NAME --quota GIB|off\n", stderr);
    fputs("  sessions NAME --json [--limit N]\n"
          "  session-prompt NAME ID get|set|clear [--text TEXT|--file PATH]\n", stderr);
    fputs("  clone NAME PATH\n"
          "  export NAME DEST [--archive|--no-conversations|--no-settings]\n"
          "  inspect SOURCE --json\n"
          "  import SOURCE NAME PATH\n", stderr);
    admin_model_usage();
}

#ifndef ANANKE_ADMIN_NO_MAIN
static int admin_prompt_command(const char *home, int argc, char **argv) {
    AdminPaths paths;
    char error[512], *owned = NULL;
    const char *text = NULL;
    int result = 1;
    FILE *source = NULL;
    if (argc < 2) {
        admin_error("prompt requires NAME and get, set, or clear");
        return 2;
    }
    if (strcmp(argv[1], "get") && strcmp(argv[1], "set") && strcmp(argv[1], "clear")) {
        admin_error("prompt action must be get, set, or clear");
        return 2;
    }
    if ((!strcmp(argv[1], "set") && argc != 2 &&
         (argc != 4 || (strcmp(argv[2], "--text") && strcmp(argv[2], "--file")))) ||
        (strcmp(argv[1], "set") && argc != 2)) {
        admin_error("invalid prompt arguments");
        return 2;
    }
    if (!admin_paths_init(&paths, home, argv[0])) {
        admin_paths_free(&paths);
        return 2;
    }
    if (!strcmp(argv[1], "get")) {
        owned = ananke_dashboard_prompt_get(paths.ananke, paths.name, error, sizeof error);
        if (!owned) admin_error("%s", error);
        else { fputs(owned, stdout); result = 0; }
        goto done;
    }
    if (!strcmp(argv[1], "clear")) text = "";
    else if (argc == 4 && !strcmp(argv[2], "--text")) text = argv[3];
    else {
        if (argc == 4) {
            source = fopen(argv[3], "rb");
            if (!source) {
                admin_error("cannot read %s: %s", argv[3], strerror(errno));
                goto done;
            }
        } else {
            if (isatty(STDIN_FILENO)) {
                admin_error("give --text or --file, or pipe the text in");
                goto done;
            }
            source = stdin;
        }
        owned = malloc(ADMIN_MAX_PROMPT + 2);
        if (!owned) { admin_error("cannot allocate prompt"); goto done; }
        size_t length = fread(owned, 1, ADMIN_MAX_PROMPT + 1, source);
        if (ferror(source)) {
            admin_error("cannot read prompt: %s", strerror(errno));
            goto done;
        }
        if (length > ADMIN_MAX_PROMPT || memchr(owned, '\0', length)) {
            admin_error("system prompt must be valid UTF-8 and at most 65536 bytes");
            goto done;
        }
        owned[length] = '\0';
        text = owned;
    }
    int saved = ananke_dashboard_prompt_set(paths.ananke, paths.name, text, error, sizeof error);
    if (saved < 0) admin_error("%s", error);
    else { printf("system prompt %s\n", saved ? "set" : "cleared"); result = 0; }
done:
    if (source && source != stdin) fclose(source);
    free(owned);
    admin_paths_free(&paths);
    return result;
}

static int admin_approvals_command(int argc, char **argv) {
    const char *path = NULL, *decision = NULL, *id = NULL;
    bool json = false;
    char error[512];
    for (int i = 0; i < argc; ++i) {
        if (!strcmp(argv[i], "--json")) json = true;
        else if (!strcmp(argv[i], "--socket") && i + 1 < argc && !path) path = argv[++i];
        else if ((!strcmp(argv[i], "--approve") || !strcmp(argv[i], "--deny") ||
                  !strcmp(argv[i], "--suspend")) && i + 1 < argc && !decision) {
            decision = argv[i] + 2;
            id = argv[++i];
        } else {
            admin_error("invalid approvals option %s", argv[i]);
            return 2;
        }
    }
    if (!path || !json) {
        admin_error("approvals requires --socket PATH and --json");
        return 2;
    }
    char *reply = ananke_dashboard_approvals(path, id, decision, error, sizeof error);
    if (!reply) {
        admin_error("%s", error);
        return 1;
    }
    puts(reply);
    free(reply);
    return 0;
}

int main(int argc, char **argv) {
    const char *home = NULL, *command, *name = NULL, *model = NULL;
    const char *setting_value = NULL, *servers[16] = {0};
    const char *accept = NULL, *quantizer = NULL;
    char *install_precisions[8] = {0};
    size_t install_precision_count = 0;
    size_t server_count = 0;
    AdminPaths paths;
    int proxy_port = -1, lines = 40, index = 1, result = 1;
    bool force = false, json = false, no_processes = false, collect = false;
    bool list_archives = false;
    const char *restore_id = NULL;
    if (index < argc && strcmp(argv[index], "--home") == 0 && index + 1 < argc) {
        home = argv[index + 1];
        index += 2;
    }
    if (argc - index < 1) {
        admin_usage();
        return 2;
    }
    command = argv[index++];
    if (strcmp(command, "clone") == 0) {
        if (argc - index != 2) { admin_error("clone requires NAME and PATH"); return 2; }
        AdminPaths default_paths;
        char clone_error[512] = "";
        const char *clone_name = argv[index], *clone_path = argv[index + 1];
        if (!admin_paths_init(&default_paths, home, "default")) return 2;
        result = ananke_dashboard_clone(default_paths.ananke, clone_name, clone_path,
                                        default_paths.moirae, default_paths.moirai,
                                        clone_error, sizeof clone_error);
        if (result) admin_error("%s", clone_error);
        else printf("{\"destination\":\"%s\",\"name\":\"%s\"}\n", clone_path, clone_name);
        admin_paths_free(&default_paths);
        return result ? 1 : 0;
    }
    if (strcmp(command, "export") == 0) {
        if (argc - index < 2) { admin_error("export requires NAME and DEST"); return 2; }
        name = argv[index++];
        const char *destination = argv[index++];
        bool archive = false, export_conversations = true, export_settings = true;
        for (; index < argc; ++index) {
            if (!strcmp(argv[index], "--archive")) archive = true;
            else if (!strcmp(argv[index], "--no-conversations")) export_conversations = false;
            else if (!strcmp(argv[index], "--no-settings")) export_settings = false;
            else { admin_error("invalid export option %s", argv[index]); return 2; }
        }
        char error[512];
        if (!admin_paths_init(&paths, home, name)) { admin_paths_free(&paths); return 2; }
        result = ananke_dashboard_export(paths.ananke, name, paths.moirae, paths.moirai,
                                         destination, archive, export_conversations,
                                         export_settings, error, sizeof error);
        if (result) admin_error("%s", error);
        admin_paths_free(&paths);
        return result ? 1 : 0;
    }
    if (strcmp(command, "inspect") == 0) {
        if (argc - index < 1) { admin_error("inspect requires SOURCE"); return 2; }
        char error[512], *reply = NULL;
        if (!admin_paths_init(&paths, home, "default")) return 2;
        result = ananke_dashboard_inspect_export(argv[index], paths.moirae, &reply,
                                                error, sizeof error);
        if (result) admin_error("%s", error); else fputs(reply, stdout);
        free(reply); admin_paths_free(&paths);
        return result ? 1 : 0;
    }
    if (strcmp(command, "import") == 0) {
        if (argc - index < 3) { admin_error("import requires SOURCE NAME PATH"); return 2; }
        const char *source = argv[index], *import_name = argv[index + 1], *path = argv[index + 2];
        char error[512], *reply = NULL;
        if (!admin_paths_init(&paths, home, "default")) return 2;
        result = ananke_dashboard_import(paths.ananke, import_name, path, source,
                                         paths.moirae, paths.moirai, &reply,
                                         error, sizeof error);
        if (result) admin_error("%s", error); else fputs(reply, stdout);
        free(reply); admin_paths_free(&paths);
        return result ? 1 : 0;
    }
    if (strcmp(command, "approvals") == 0)
        return admin_approvals_command(argc - index, argv + index);
    if (strcmp(command, "prompt") == 0)
        return admin_prompt_command(home, argc - index, argv + index);
    if (strcmp(command, "models") == 0) {
        name = index < argc ? argv[index++] : "default";
        for (; index < argc; ++index) {
            if (!strcmp(argv[index], "--json")) json = true;
            else { admin_error("invalid models option %s", argv[index]); return 2; }
        }
        if (!json) { admin_error("models requires --json"); return 2; }
        if (!admin_paths_init(&paths, home, name)) { admin_paths_free(&paths); return 2; }
        result = admin_models_catalog(&paths);
        admin_paths_free(&paths);
        return result;
    }
    if (strcmp(command, "preflight") == 0) {
        if (argc - index < 2) { admin_error("preflight requires NAME and MODEL"); return 2; }
        name = argv[index++];
        model = argv[index++];
        while (index < argc) {
            if (!strcmp(argv[index], "--json")) json = true;
            else if (!strcmp(argv[index], "--force")) force = true;
            else if (!strcmp(argv[index], "--precision") && index + 1 < argc &&
                     install_precision_count < 8)
                install_precisions[install_precision_count++] = argv[++index];
            else { admin_error("invalid preflight option %s", argv[index]); return 2; }
            ++index;
        }
        if (!json) { admin_error("preflight requires --json"); return 2; }
        if (!admin_paths_init(&paths, home, name)) { admin_paths_free(&paths); return 2; }
        result = admin_preflight_json(&paths, model, install_precisions,
                                      install_precision_count, force);
        admin_paths_free(&paths);
        return result;
    }
    if (strcmp(command, "install") == 0) {
        if (argc - index < 2) { admin_error("install requires NAME and MODEL"); return 2; }
        name = argv[index++];
        model = argv[index++];
        for (; index < argc; ++index) {
            if (!strcmp(argv[index], "--accept-license") && index + 1 < argc) accept = argv[++index];
            else if (!strcmp(argv[index], "--precision") && index + 1 < argc &&
                     install_precision_count < 8) install_precisions[install_precision_count++] = argv[++index];
            else if (!strcmp(argv[index], "--quantizer") && index + 1 < argc) quantizer = argv[++index];
            else if (!strcmp(argv[index], "--force")) force = true;
            else if (!strcmp(argv[index], "--json")) json = true;
            else { admin_error("invalid install option %s", argv[index]); return 2; }
        }
        if (!json) { admin_error("install requires --json in the native command"); return 2; }
        if (!admin_paths_init(&paths, home, name)) { admin_paths_free(&paths); return 2; }
        result = admin_install(&paths, model, accept, install_precisions, install_precision_count,
                               quantizer, force);
        admin_paths_free(&paths);
        return result;
    }
    if (strcmp(command, "sessions") == 0) {
        if (argc - index < 1) { admin_error("sessions requires NAME"); return 2; }
        name = argv[index++];
        size_t limit = 100;
        bool valid = true;
        while (index < argc) {
            if (!strcmp(argv[index], "--json")) json = true;
            else if (!strcmp(argv[index], "--limit") && index + 1 < argc) {
                long number;
                valid = admin_parse_nonnegative(argv[++index], LONG_MAX, &number);
                limit = valid ? (size_t)number : 0;
            } else valid = false;
            if (!valid) { admin_error("invalid sessions option"); return 2; }
            ++index;
        }
        if (!json) { admin_error("sessions requires --json"); return 2; }
        if (!admin_paths_init(&paths, home, name)) { admin_paths_free(&paths); return 2; }
        result = admin_sessions_json(&paths, limit);
        admin_paths_free(&paths);
        return result;
    }
    if (strcmp(command, "session-prompt") == 0) {
        if (argc - index < 1) { admin_error("session-prompt requires NAME"); return 2; }
        name = argv[index++];
        if (!admin_paths_init(&paths, home, name)) { admin_paths_free(&paths); return 2; }
        result = admin_session_prompt_command(&paths, argc - index, argv + index);
        admin_paths_free(&paths);
        return result;
    }
    if (strcmp(command, "attach") == 0) {
        const char *attach_path = index < argc ? argv[index++] : NULL;
        const char *attach_name = NULL;
        bool attach_force = false;
        for (; index < argc; ++index) {
            if (!strcmp(argv[index], "--name") && index + 1 < argc) attach_name = argv[++index];
            else if (!strcmp(argv[index], "--force")) attach_force = true;
            else {
                admin_error("invalid attach option %s", argv[index]);
                return 2;
            }
        }
        if (!attach_path) {
            admin_error("attach requires PATH");
            return 2;
        }
        return admin_attach(home, attach_path, attach_name, attach_force);
    }
    if (strcmp(command, "processes") != 0 && strcmp(command, "status") != 0) {
        if (argc - index < 1) {
            admin_usage();
            return 2;
        }
        name = argv[index++];
    }
    while (index < argc) {
        if (strcmp(argv[index], "--json") == 0) json = true;
        else if (strcmp(argv[index], "--force") == 0 &&
                 (!strcmp(command, "stop") || !strcmp(command, "detach") ||
                  !strcmp(command, "mcp"))) force = true;
        else if (strcmp(argv[index], "--no-processes") == 0 && strcmp(command, "status") == 0)
            no_processes = true;
        else if (strcmp(argv[index], "--collect") == 0 && strcmp(command, "disk") == 0)
            collect = true;
        else if (strcmp(argv[index], "--archives") == 0 && strcmp(command, "disk") == 0)
            list_archives = true;
        else if (strcmp(argv[index], "--restore") == 0 && index + 1 < argc &&
                 strcmp(command, "disk") == 0)
            restore_id = argv[++index];
        else if (strcmp(argv[index], "--quota") == 0 && index + 1 < argc &&
                 strcmp(command, "disk") == 0)
            setting_value = argv[++index];
        else if (strcmp(argv[index], "--model") == 0 && index + 1 < argc && strcmp(command, "start") == 0)
            model = argv[++index];
        else if (strcmp(argv[index], "--proxy-port") == 0 && index + 1 < argc && strcmp(command, "start") == 0) {
            long parsed;
            if (!admin_parse_nonnegative(argv[++index], 65535, &parsed)) {
                admin_error("--proxy-port must be a whole number from 0 to 65535");
                return 2;
            }
            proxy_port = (int)parsed;
        } else if (strcmp(argv[index], "--lines") == 0 && index + 1 < argc && strcmp(command, "log") == 0) {
            long parsed;
            if (!admin_parse_nonnegative(argv[++index], INT_MAX, &parsed)) {
                admin_error("--lines must be a non-negative whole number");
                return 2;
            }
            lines = (int)(parsed ? parsed : 1);
        } else if (strcmp(command, "proxy") == 0 || strcmp(command, "allocator") == 0 ||
                   strcmp(command, "idle-suspend") == 0 ||
                   strcmp(command, "stop-on-tool-call") == 0 ||
                   strcmp(command, "stop-on-every-turn") == 0 ||
                   strcmp(command, "display") == 0 || strcmp(command, "mcp") == 0) {
            if (!setting_value) setting_value = argv[index];
            else if (strcmp(command, "mcp") == 0 && server_count < 16)
                servers[server_count++] = argv[index];
            else {
                admin_error("unknown option %s", argv[index]);
                return 2;
            }
        } else {
            admin_error("unknown option %s", argv[index]);
            admin_usage();
            return 2;
        }
        ++index;
    }
    if ((strcmp(command, "gateways") == 0 || strcmp(command, "proxies") == 0 ||
         strcmp(command, "settings") == 0 || strcmp(command, "processes") == 0 ||
         strcmp(command, "status") == 0 || strcmp(command, "gateway-models") == 0) && !json) {
        admin_error("%s requires --json in the native command", command);
        return 2;
    }
    if (!admin_paths_init(&paths, home, name ? name : "default")) {
        admin_paths_free(&paths);
        return 2;
    }
    if (strcmp(command, "processes") == 0) {
        result = admin_print_all_processes(&paths);
    } else if (strcmp(command, "status") == 0) {
        result = admin_status_json(&paths, !no_processes);
    } else if (strcmp(command, "gateways") == 0 || strcmp(command, "proxies") == 0) {
        AdminProcesses processes = {0};
        if (!admin_processes_scan(&paths, &processes)) admin_error("cannot inspect running processes");
        else {
            if (strcmp(command, "gateways") == 0) admin_print_gateways(&processes);
            else admin_print_proxies(&processes);
            result = 0;
        }
        admin_processes_free(&processes);
    } else if (strcmp(command, "start") == 0) {
        result = admin_start(&paths, proxy_port, proxy_port >= 0, model, json);
    } else if (strcmp(command, "stop") == 0) {
        result = admin_stop(&paths, force);
    } else if (strcmp(command, "log") == 0) {
        result = admin_log(&paths, lines);
    } else if (strcmp(command, "settings") == 0) {
        result = admin_settings_json(&paths);
    } else if (strcmp(command, "disk") == 0) {
        if (restore_id) {
            char *reply = NULL, error[512];
            result = ananke_dashboard_restore(paths.ananke, paths.name, restore_id,
                                              paths.moirae, paths.moirai, &reply,
                                              error, sizeof error);
            if (result) admin_error("%s", error); else fputs(reply, stdout);
            free(reply);
        } else if (list_archives) {
            char *directory = admin_format("%s/archive/%s", paths.ananke, paths.name);
            DIR *entries = directory ? opendir(directory) : NULL;
            struct dirent *entry;
            bool first = true;
            putchar('[');
            if (entries) while ((entry = readdir(entries))) {
                char id[17];
                if (strlen(entry->d_name) != 23 ||
                    strcmp(entry->d_name + 16, ".tar.gz")) continue;
                memcpy(id, entry->d_name, 16); id[16] = '\0';
                if (!admin_hex_session_name(id)) continue;
                if (!first) putchar(',');
                first = false;
                printf("{\"id\":\"%s\"}", id);
            }
            if (entries) closedir(entries);
            free(directory);
            puts("]");
            result = 0;
        } else if (setting_value) {
            if (!strcmp(setting_value, "off")) setting_value = "0";
            result = admin_settings_mutation(&paths, "disk", setting_value, NULL, false);
        } else if (!collect) {
            AdminSettings settings;
            char *reply = NULL, error[512];
            if (!admin_settings_load(&paths, &settings)) {
                admin_error("cannot read settings");
                result = 1;
            } else {
                uint64_t quota = (uint64_t)(settings.quota * 1024.0 * 1024.0 * 1024.0);
                result = ananke_dashboard_disk_report_json(paths.ananke, paths.name,
                    paths.moirae, paths.moirai, quota, &reply, error, sizeof error);
                if (result) admin_error("%s", error);
                else { fputs(reply, stdout); putchar('\n'); }
                free(reply);
            }
        } else result = admin_disk_collect(&paths);
    } else if (strcmp(command, "detach") == 0 || strcmp(command, "forget") == 0) {
        result = admin_detach_or_forget(&paths, strcmp(command, "forget") == 0, force);
    } else if (strcmp(command, "proxy") == 0 || strcmp(command, "allocator") == 0 ||
               strcmp(command, "idle-suspend") == 0 ||
               strcmp(command, "stop-on-tool-call") == 0 ||
               strcmp(command, "stop-on-every-turn") == 0 ||
               strcmp(command, "display") == 0 || strcmp(command, "mcp") == 0) {
        if (!setting_value || (strcmp(command, "mcp") == 0 && !server_count)) {
            admin_error("%s is missing an action value", command);
            result = 2;
        } else {
            if (!strcmp(setting_value, "off") &&
                (!strcmp(command, "proxy") || !strcmp(command, "idle-suspend")))
                setting_value = "0";
            if (strcmp(command, "mcp") == 0) {
                result = 0;
                for (size_t i = 0; i < server_count && !result; ++i)
                    result = admin_settings_mutation(&paths, command, setting_value, servers[i], force);
            } else result = admin_settings_mutation(&paths, command, setting_value, NULL, force);
        }
    } else if (strcmp(command, "gateway-models") == 0) {
        result = admin_gateway_models_json(&paths);
    } else {
        admin_error("unknown command %s", command);
        admin_usage();
        result = 2;
    }
    admin_paths_free(&paths);
    return result;
}
#endif
