#define _POSIX_C_SOURCE 200809L
#define _DARWIN_C_SOURCE
#include "ananke_dashboard.h"
#include "json.h"

#include <curses.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <locale.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <wchar.h>
#include <wctype.h>

extern char **environ;

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

#define OUTPUT_LIMIT (1024u * 1024u)

typedef struct {
    const char *admin;
    const char *home;
    char *status;
    char *settings;
    char message[1024];
    int auto_refresh;
    int interval;
} Dashboard;

static int wait_child(pid_t child, int *status) {
    pid_t result;
    do result = waitpid(child, status, 0); while (result < 0 && errno == EINTR);
    return result == child;
}

/* Collect both streams so errors remain visible, and always drain the pipe. */
static char *run_admin(const Dashboard *state, const char *const *command, char *error, size_t error_size) {
    char *args[16];
    int pipefd[2], status, spawn_error, overflow = 0, read_error = 0;
    size_t count = 0, used = 0;
    pid_t child;
    posix_spawn_file_actions_t actions;
    char *output = malloc(OUTPUT_LIMIT + 1);
    if (!output) {
        snprintf(error, error_size, "cannot allocate command output");
        return NULL;
    }
    args[count++] = (char *)state->admin;
    if (state->home) {
        args[count++] = "--home";
        args[count++] = (char *)state->home;
    }
    while (*command && count < sizeof(args) / sizeof(args[0]) - 1)
        args[count++] = (char *)*command++;
    if (*command) {
        snprintf(error, error_size, "too many command arguments");
        free(output);
        return NULL;
    }
    args[count] = NULL;
    if (pipe(pipefd)) {
        snprintf(error, error_size, "cannot open command pipe: %s", strerror(errno));
        free(output);
        return NULL;
    }
    spawn_error = posix_spawn_file_actions_init(&actions);
    if (spawn_error) goto spawn_failed;
    spawn_error = posix_spawn_file_actions_addclose(&actions, pipefd[0]);
    if (!spawn_error) spawn_error = posix_spawn_file_actions_adddup2(&actions, pipefd[1], STDOUT_FILENO);
    if (!spawn_error) spawn_error = posix_spawn_file_actions_adddup2(&actions, pipefd[1], STDERR_FILENO);
    if (!spawn_error) spawn_error = posix_spawn_file_actions_addclose(&actions, pipefd[1]);
    if (!spawn_error) spawn_error = posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, "/dev/null", O_RDONLY, 0);
    if (!spawn_error) spawn_error = posix_spawnp(&child, state->admin, &actions, NULL, args, environ);
    posix_spawn_file_actions_destroy(&actions);
    if (spawn_error) goto spawn_failed;
    close(pipefd[1]);
    for (;;) {
        char block[4096];
        ssize_t n = read(pipefd[0], block, sizeof block);
        if (n < 0 && errno == EINTR) continue;
        if (n < 0) { read_error = errno; break; }
        if (!n) break;
        size_t available = OUTPUT_LIMIT - used;
        size_t copy = (size_t)n < available ? (size_t)n : available;
        memcpy(output + used, block, copy);
        used += copy;
        if (copy != (size_t)n) overflow = 1;
    }
    close(pipefd[0]);
    output[used] = '\0';
    if (!wait_child(child, &status)) {
        snprintf(error, error_size, "cannot wait for native admin: %s", strerror(errno));
    } else if (read_error) {
        snprintf(error, error_size, "cannot read native admin output: %s", strerror(read_error));
    } else if (overflow) {
        snprintf(error, error_size, "native admin output exceeded %u bytes", OUTPUT_LIMIT);
    } else if (!WIFEXITED(status) || WEXITSTATUS(status)) {
        if (*output) snprintf(error, error_size, "%s", output);
        else if (WIFSIGNALED(status)) snprintf(error, error_size, "native admin terminated by signal %d", WTERMSIG(status));
        else snprintf(error, error_size, "native admin exited with status %d", WEXITSTATUS(status));
    } else {
        return output;
    }
    free(output);
    return NULL;

spawn_failed:
    snprintf(error, error_size, "cannot start native admin: %s", strerror(spawn_error));
    close(pipefd[0]);
    close(pipefd[1]);
    free(output);
    return NULL;
}

static int refresh_dashboard(Dashboard *state) {
    const char *const status_args[] = {"status", "--json", NULL};
    const char *const settings_args[] = {"settings", "default", "--json", NULL};
    char *status = run_admin(state, status_args, state->message, sizeof state->message);
    if (!status) return 0;
    JVal *snapshot = json_parse(status, strlen(status));
    const JVal *installations = json_get(snapshot, "installations");
    const JVal *entry = installations && installations->type == J_ARR && installations->count ?
                        installations->items[0] : NULL;
    const JVal *name = json_get(entry, "name");
    const JVal *path = json_get(entry, "path");
    const JVal *sessions = json_get(json_get(entry, "moirae"), "sessions");
    const JVal *conversations = json_get(json_get(entry, "moirai"), "conversations");
    const JVal *processes = json_get(json_get(json_get(snapshot, "processes"), "default"), "count");
    int valid = name && name->type == J_STR && !strcmp(name->str, "default") &&
                path && path->type == J_STR && sessions && sessions->type == J_NUM &&
                conversations && conversations->type == J_NUM && processes && processes->type == J_NUM;
    json_free(snapshot);
    if (!valid) {
        free(status);
        snprintf(state->message, sizeof state->message, "native admin returned invalid status JSON");
        return 0;
    }
    char *settings = run_admin(state, settings_args, state->message, sizeof state->message);
    if (!settings) { free(status); return 0; }
    JVal *info = json_parse(settings, strlen(settings));
    const JVal *proxy = json_get(info, "proxy_port");
    const JVal *idle = json_get(info, "idle_suspend_seconds");
    valid = info && info->type == J_OBJ && proxy && proxy->type == J_NUM && idle && idle->type == J_NUM;
    json_free(info);
    if (!valid) {
        free(status);
        free(settings);
        snprintf(state->message, sizeof state->message, "native admin returned invalid settings JSON");
        return 0;
    }
    free(state->status);
    free(state->settings);
    state->status = status;
    state->settings = settings;
    return 1;
}

static const char *member_string(const JVal *value, const char *name) {
    const char *text = json_str(json_get(value, name));
    return text ? text : "";
}

static void line(int row, int width, const char *text) {
    mbstate_t state = {0};
    int column = 0;
    if (row < 0 || width < 1 || !text) return;
    move(row, 0);
    while (*text && column < width) {
        wchar_t character;
        size_t n = mbrtowc(&character, text, MB_CUR_MAX, &state);
        if (n == (size_t)-1 || n == (size_t)-2) {
            memset(&state, 0, sizeof state);
            addch('?');
            ++text;
            ++column;
            continue;
        }
        if (!n) break;
        int cells = wcwidth(character);
        if (iswcntrl(character) || cells < 0) {
            addch(' ');
            ++column;
        } else {
            if (column + cells > width) break;
            addnstr(text, (int)n);
            column += cells;
        }
        text += n;
    }
}

static void draw(const Dashboard *state) {
    int rows, columns;
    char text[1024];
    JVal *status = state->status ? json_parse(state->status, strlen(state->status)) : NULL;
    JVal *settings = state->settings ? json_parse(state->settings, strlen(state->settings)) : NULL;
    getmaxyx(stdscr, rows, columns);
    erase();
    if (rows < 6 || columns < 2) { refresh(); goto done; }
    attron(A_REVERSE);
    line(0, columns - 1, " Ananke native dashboard (experimental; default installation only) ");
    attroff(A_REVERSE);
    const JVal *installations = json_get(status, "installations");
    const JVal *entry = installations && installations->type == J_ARR && installations->count ?
                        installations->items[0] : NULL;
    snprintf(text, sizeof text, " default: %s", member_string(entry, "path"));
    line(2, columns - 1, text);
    const JVal *moirae = json_get(entry, "moirae");
    const JVal *moirai = json_get(entry, "moirai");
    const JVal *sessions = json_get(moirae, "sessions");
    const JVal *conversations = json_get(moirai, "conversations");
    snprintf(text, sizeof text, " sessions: %.0f   conversations: %.0f",
             sessions && sessions->type == J_NUM ? sessions->num : 0,
             conversations && conversations->type == J_NUM ? conversations->num : 0);
    line(3, columns - 1, text);
    const JVal *processes = json_get(json_get(status, "processes"), "default");
    const JVal *process_count = json_get(processes, "count");
    snprintf(text, sizeof text, " gateway/proxy processes: %.0f   proxy port: %.0f   idle suspend: %.0f s",
             process_count->num, json_get(settings, "proxy_port")->num,
             json_get(settings, "idle_suspend_seconds")->num);
    line(4, columns - 1, text);
    if (rows > 8) line(6, columns - 1, " Sandbox inventory, models, installs, other settings and archives are not yet available.");
    if (rows > 9) line(7, columns - 1, " Use the existing Python dashboard for those operations.");
    snprintf(text, sizeof text, " %s", state->message);
    line(rows - 3, columns - 1, text);
    line(rows - 2, columns - 1, " u start  h stop  p prompt  v approvals  g refresh  r auto  i interval  q quit");
    snprintf(text, sizeof text, " auto-refresh %s, interval %d s", state->auto_refresh ? "on" : "off", state->interval);
    line(rows - 1, columns - 1, text);
    refresh();
done:
    json_free(status);
    json_free(settings);
}

static int confirm(const char *question) {
    int rows, columns;
    getmaxyx(stdscr, rows, columns);
    if (rows < 3 || columns < 2) return 0;
    move(rows - 3, 0);
    clrtoeol();
    line(rows - 3, columns - 1, question);
    refresh();
    timeout(-1);
    int key = getch();
    return key == 'y' || key == 'Y';
}

static void command_action(Dashboard *state, const char *const *command, const char *pending, int start) {
    snprintf(state->message, sizeof state->message, "%s", pending);
    draw(state);
    char *output = run_admin(state, command, state->message, sizeof state->message);
    if (output) {
        if (start) {
            JVal *reply = json_parse(output, strlen(output));
            const JVal *pid = json_get(reply, "pid");
            const JVal *ready = json_get(reply, "ready");
            const JVal *socket = json_get(reply, "socket");
            const JVal *disk = json_get(reply, "disk");
            const JVal *proxy_error = json_get(reply, "proxy_error");
            if (!reply || !pid || pid->type != J_NUM || !ready || ready->type != J_BOOL ||
                !socket || socket->type != J_STR) {
                snprintf(state->message, sizeof state->message, "gateway start returned an invalid reply");
            } else {
                snprintf(state->message, sizeof state->message,
                         "gateway %s, pid %.0f, %s%s%s%s", ready->boolean ? "ready" : "starting",
                         pid->num, socket->str,
                         disk && disk->type == J_OBJ ? "; quota enforced" : "",
                         proxy_error && proxy_error->type == J_STR ? "; proxy: " : "",
                         proxy_error && proxy_error->type == J_STR ? proxy_error->str : "");
            }
            json_free(reply);
        } else snprintf(state->message, sizeof state->message, "%s", *output ? output : "Done");
        free(output);
    }
    char result[sizeof state->message];
    snprintf(result, sizeof result, "%s", state->message);
    if (refresh_dashboard(state)) snprintf(state->message, sizeof state->message, "%s", result);
    else {
        char refresh_error[sizeof state->message];
        snprintf(refresh_error, sizeof refresh_error, "%s", state->message);
        snprintf(state->message, sizeof state->message, "%.480s; refresh: %.480s", result, refresh_error);
    }
}

static void approvals(Dashboard *state) {
    const char *const args[] = {"gateways", "default", "--json", NULL};
    char *output = run_admin(state, args, state->message, sizeof state->message);
    if (!output) return;
    JVal *gateways = json_parse(output, strlen(output));
    free(output);
    if (!gateways || gateways->type != J_ARR) {
        snprintf(state->message, sizeof state->message, "native admin returned invalid gateway JSON");
        json_free(gateways);
        return;
    }
    const char *socket = gateways->count ? member_string(gateways->items[0], "socket") : "";
    if (!*socket) {
        snprintf(state->message, sizeof state->message, "no gateway is running for default");
        json_free(gateways);
        return;
    }
    char path[PATH_MAX];
    const char *slash = strrchr(state->admin, '/');
    int length = slash ? snprintf(path, sizeof path, "%.*s/ananke-approvals", (int)(slash - state->admin), state->admin) :
                         snprintf(path, sizeof path, "ananke-approvals");
    if (length < 0 || (size_t)length >= sizeof path) {
        snprintf(state->message, sizeof state->message, "approval view path is too long");
        json_free(gateways);
        return;
    }
    char *approval_args[] = {path, "--socket", (char *)socket, NULL};
    pid_t child;
    int status;
    def_prog_mode();
    endwin();
    int error = posix_spawnp(&child, path, NULL, NULL, approval_args, environ);
    if (!error && !wait_child(child, &status)) error = errno;
    reset_prog_mode();
    refresh();
    if (error) snprintf(state->message, sizeof state->message, "cannot run approval view: %s", strerror(error));
    else if (!WIFEXITED(status) || WEXITSTATUS(status)) snprintf(state->message, sizeof state->message, "approval view failed");
    else snprintf(state->message, sizeof state->message, "approval view closed");
    json_free(gateways);
}

static int editor_arguments(char *text, char **args, size_t capacity) {
    char *read = text, *write = text;
    size_t count = 0;
    while (*read) {
        while (*read == ' ' || *read == '\t') ++read;
        if (!*read) break;
        if (count + 1 >= capacity) return 0;
        args[count++] = write;
        char quote = 0;
        while (*read && (quote || (*read != ' ' && *read != '\t'))) {
            char c = *read++;
            if (c == '\\' && quote != '\'') {
                if (!*read) return 0;
                *write++ = *read++;
            } else if (c == '\'' || c == '"') {
                if (!quote) quote = c;
                else if (quote == c) quote = 0;
                else *write++ = c;
            } else *write++ = c;
        }
        if (quote) return 0;
        if (*read) ++read;
        *write++ = '\0';
    }
    args[count] = NULL;
    return count && *args[0];
}

static void edit_prompt(Dashboard *state) {
    const char *const get_args[] = {"prompt", "default", "get", NULL};
    char *old = run_admin(state, get_args, state->message, sizeof state->message);
    if (!old) return;
    char directory[] = "/tmp/ananke-tui-edit-XXXXXX";
    char path[PATH_MAX];
    char *editor = NULL;
    int fd = -1;
    if (!mkdtemp(directory)) {
        snprintf(state->message, sizeof state->message, "cannot create editor directory: %s", strerror(errno));
        goto done;
    }
    snprintf(path, sizeof path, "%s/prompt", directory);
    fd = open(path, O_WRONLY | O_CREAT | O_EXCL, 0600);
    if (fd < 0) {
        snprintf(state->message, sizeof state->message, "cannot create editor file: %s", strerror(errno));
        goto cleanup_directory;
    }
    size_t length = strlen(old), written = 0;
    while (written < length) {
        ssize_t n = write(fd, old + written, length - written);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            snprintf(state->message, sizeof state->message, "cannot write editor file: %s", n ? strerror(errno) : "short write");
            goto cleanup_file;
        }
        written += (size_t)n;
    }
    if (close(fd)) {
        fd = -1;
        snprintf(state->message, sizeof state->message, "cannot close editor file: %s", strerror(errno));
        goto cleanup_file;
    }
    fd = -1;
    const char *configured = getenv("VISUAL");
    if (!configured || !*configured) configured = getenv("EDITOR");
    if (!configured || !*configured) configured = "vi";
    editor = strdup(configured);
    char *args[34];
    if (!editor || !editor_arguments(editor, args, 33)) {
        snprintf(state->message, sizeof state->message, "invalid editor command");
        goto cleanup_file;
    }
    size_t count = 0;
    while (args[count]) ++count;
    args[count++] = path;
    args[count] = NULL;
    pid_t child;
    int status, error;
    def_prog_mode();
    endwin();
    error = posix_spawnp(&child, args[0], NULL, NULL, args, environ);
    if (!error && !wait_child(child, &status)) error = errno;
    reset_prog_mode();
    refresh();
    if (error) {
        snprintf(state->message, sizeof state->message, "cannot run editor: %s", strerror(error));
        goto cleanup_file;
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status)) {
        snprintf(state->message, sizeof state->message, "editor failed; system prompt unchanged");
        goto cleanup_file;
    }
    fd = open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) || !S_ISREG(st.st_mode)) {
        snprintf(state->message, sizeof state->message, "cannot read editor file");
        goto cleanup_file;
    }
    char data[65538];
    size_t used = 0;
    while (used < sizeof data) {
        ssize_t n = read(fd, data + used, sizeof data - used);
        if (n < 0 && errno == EINTR) continue;
        if (n < 0) {
            snprintf(state->message, sizeof state->message, "cannot read editor file: %s", strerror(errno));
            goto cleanup_file;
        }
        if (!n) break;
        used += (size_t)n;
    }
    if (used > 65536 || memchr(data, '\0', used)) {
        snprintf(state->message, sizeof state->message, "system prompt must contain no NUL and be at most 65536 bytes");
        goto cleanup_file;
    }
    if (used == length && !memcmp(data, old, length)) {
        snprintf(state->message, sizeof state->message, "system prompt unchanged");
        goto cleanup_file;
    }
    const char *const set_args[] = {"prompt", "default", "set", "--file", path, NULL};
    char *result = run_admin(state, set_args, state->message, sizeof state->message);
    if (result) {
        snprintf(state->message, sizeof state->message, "%s", result);
        free(result);
    }
cleanup_file:
    if (fd >= 0) close(fd);
    if (unlink(path) && errno != ENOENT) {
        snprintf(state->message, sizeof state->message, "cannot remove editor file %s: %s", path, strerror(errno));
    }
cleanup_directory:
    if (rmdir(directory)) snprintf(state->message, sizeof state->message, "cannot remove editor directory %s: %s",
                                   directory, strerror(errno));
done:
    free(editor);
    free(old);
}

static int dashboard_main(Dashboard *state) {
    if (!refresh_dashboard(state)) {
        fprintf(stderr, "ananke-tui: %s\n", state->message);
        return 1;
    }
    if (!initscr()) {
        fprintf(stderr, "ananke-tui: cannot initialize terminal\n");
        return 1;
    }
    cbreak();
    noecho();
    keypad(stdscr, TRUE);
    curs_set(0);
    for (;;) {
        draw(state);
        timeout(state->auto_refresh ? state->interval * 1000 : -1);
        int key = getch();
        if (key == 'q' || key == 27) break;
        if (key == ERR || key == 'g') {
            if (refresh_dashboard(state)) snprintf(state->message, sizeof state->message, "refreshed");
        } else if (key == 'r') {
            state->auto_refresh = !state->auto_refresh;
        } else if (key == 'i') {
            state->interval = state->interval == 1 ? 2 : state->interval == 2 ? 5 : state->interval == 5 ? 10 : 1;
        } else if (key == 'u') {
            if (confirm(" Start the default gateway and configured proxy? [y/N]")) {
                const char *const args[] = {"start", "default", "--json", NULL};
                command_action(state, args, "starting the gateway...", 1);
            }
        } else if (key == 'h') {
            if (confirm(" Stop the default gateway and its proxy? [y/N]")) {
                const char *const args[] = {"stop", "default", NULL};
                command_action(state, args, "stopping the gateway...", 0);
            }
        } else if (key == 'v') {
            approvals(state);
        } else if (key == 'p') {
            edit_prompt(state);
        } else if (key != KEY_RESIZE) {
            snprintf(state->message, sizeof state->message, "This operation is not yet available in the native dashboard");
        }
    }
    endwin();
    return 0;
}

#ifndef ANANKE_TUI_NO_MAIN
int main(int argc, char **argv) {
    Dashboard state = {0};
    char admin_path[PATH_MAX];
    const char *admin = getenv("ANANKE_ADMIN");
    state.auto_refresh = 1;
    state.interval = 2;
    if (argc == 3 && !strcmp(argv[1], "--home") && argv[2][0] == '/') state.home = argv[2];
    else if (argc != 1) {
        fprintf(stderr, "usage: ananke-tui [--home ABSOLUTE_SUITE_HOME]\n");
        return 2;
    }
    if (admin && *admin) state.admin = admin;
    else {
        const char *slash = strrchr(argv[0], '/');
        int length = slash ? snprintf(admin_path, sizeof admin_path, "%.*s/ananke-admin",
                                      (int)(slash - argv[0]), argv[0]) :
                             snprintf(admin_path, sizeof admin_path, "ananke-admin");
        if (length < 0 || (size_t)length >= sizeof admin_path) {
            fprintf(stderr, "ananke-tui: native admin path is too long\n");
            return 2;
        }
        state.admin = admin_path;
    }
    setlocale(LC_ALL, "");
    int result = dashboard_main(&state);
    free(state.status);
    free(state.settings);
    return result;
}
#endif
