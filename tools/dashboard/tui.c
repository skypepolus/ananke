#define _POSIX_C_SOURCE 200809L
#define _DARWIN_C_SOURCE
#include "ananke_dashboard.h"
#include "muse_install.h"
#include "json.h"

#include <curses.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <locale.h>
#include <signal.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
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
    size_t selected;
    int conversations_view;
    size_t conversation;
    char *conversations;
    pid_t install_pid;
    int install_out, install_err;
    char install_model[128], install_error[1024], install_pending[16384];
    char install_phase[128], install_label[256];
    double install_overall;
    size_t install_used;
} Dashboard;

static const char *member_string(const JVal *value, const char *name);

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

static const JVal *selected_entry(const JVal *snapshot, size_t selected) {
    const JVal *installations = json_get(snapshot, "installations");
    if (!installations || installations->type != J_ARR || selected >= installations->count) return NULL;
    return installations->items[selected];
}

static const char *selected_name(const JVal *snapshot, size_t selected) {
    return member_string(selected_entry(snapshot, selected), "name");
}

static const char *gateway_model(const JVal *process) {
    if (process && !strcmp(member_string(process, "kind"), "engine")) {
        const char *model = member_string(process, "model");
        if (*model) return model;
    }
    const JVal *children = json_get(process, "children");
    for (size_t i = 0; children && children->type == J_ARR && i < children->count; ++i) {
        const char *model = gateway_model(children->items[i]);
        if (*model) return model;
    }
    return "";
}

static const char *gateway_default_model(const JVal *processes) {
    const JVal *roots = json_get(processes, "roots");
    for (size_t i = 0; roots && roots->type == J_ARR && i < roots->count; ++i) {
        const JVal *root = roots->items[i];
        if (!strcmp(member_string(root, "kind"), "gateway")) {
            const char *model = member_string(root, "default_model");
            if (*model) return model;
        }
    }
    return "";
}

static const char *running_model(const JVal *processes) {
    const JVal *roots = json_get(processes, "roots");
    for (size_t i = 0; roots && roots->type == J_ARR && i < roots->count; ++i) {
        const char *model = gateway_model(roots->items[i]);
        if (*model) return model;
    }
    return "";
}

static int refresh_dashboard(Dashboard *state) {
    const char *const status_args[] = {"status", "--json", NULL};
    char *status = run_admin(state, status_args, state->message, sizeof state->message);
    if (!status) return 0;
    JVal *snapshot = json_parse_str(status);
    const JVal *installations = json_get(snapshot, "installations");
    if (installations && installations->type == J_ARR && installations->count &&
        state->selected >= installations->count) state->selected = installations->count - 1;
    const JVal *entry = selected_entry(snapshot, state->selected);
    const JVal *name = json_get(entry, "name");
    const JVal *path = json_get(entry, "path");
    const JVal *sessions = json_get(json_get(entry, "moirae"), "sessions");
    const JVal *conversations = json_get(json_get(entry, "moirai"), "conversations");
    int valid = name && name->type == J_STR &&
                path && path->type == J_STR && sessions && sessions->type == J_NUM &&
                conversations && conversations->type == J_NUM;
    if (strcmp(member_string(entry, "state"), "default") &&
        strcmp(member_string(entry, "state"), "attached")) valid = name && name->type == J_STR && path;
    json_free(snapshot);
    if (!valid) {
        free(status);
        snprintf(state->message, sizeof state->message, "native admin returned invalid status JSON");
        return 0;
    }
    JVal *names = json_parse_str(status);
    const char *installation = selected_name(names, state->selected);
    const char *const settings_args[] = {"settings", installation, "--json", NULL};
    char *settings = run_admin(state, settings_args, state->message, sizeof state->message);
    if (!settings) { free(status); json_free(names); return 0; }
    JVal *info = json_parse_str(settings);
    const JVal *proxy = json_get(info, "proxy_port");
    const JVal *idle = json_get(info, "idle_suspend_seconds");
    const JVal *stop_on_tool = json_get(info, "stop_on_tool_call");
    valid = info && info->type == J_OBJ && proxy && proxy->type == J_NUM && idle && idle->type == J_NUM &&
            (!stop_on_tool || stop_on_tool->type == J_BOOL);
    json_free(info);
    if (!valid) {
        free(status);
        free(settings);
        json_free(names);
        snprintf(state->message, sizeof state->message, "native admin returned invalid settings JSON");
        return 0;
    }
    json_free(names);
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

static int dashboard_name(const Dashboard *state, char name[65]) {
    JVal *snapshot = state->status ? json_parse_str(state->status) : NULL;
    const char *value = selected_name(snapshot, state->selected);
    int valid = value && strlen(value) < 65 && *value;
    if (valid) snprintf(name, 65, "%s", value);
    json_free(snapshot);
    return valid;
}

static int refresh_conversations(Dashboard *state) {
    char name[65];
    if (!dashboard_name(state, name)) return 0;
    const char *const args[] = {"sessions", name, "--json", "--limit", "200", NULL};
    char *reply = run_admin(state, args, state->message, sizeof state->message);
    if (!reply) return 0;
    JVal *value = json_parse_str(reply);
    if (!value || value->type != J_ARR) {
        json_free(value);
        free(reply);
        snprintf(state->message, sizeof state->message, "invalid conversation list");
        return 0;
    }
    json_free(value);
    free(state->conversations);
    state->conversations = reply;
    state->conversation = 0;
    return 1;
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
    JVal *status = state->status ? json_parse_str(state->status) : NULL;
    JVal *settings = state->settings ? json_parse_str(state->settings) : NULL;
    getmaxyx(stdscr, rows, columns);
    erase();
    if (rows < 6 || columns < 2) { refresh(); goto done; }
    if (state->conversations_view && state->conversations) {
        JVal *list = json_parse_str(state->conversations);
        attron(A_REVERSE);
        line(0, columns - 1, " Native conversations ");
        attroff(A_REVERSE);
        const JVal *items = list;
        int row = 2;
        for (size_t i = 0; items && items->type == J_ARR && i < items->count &&
             row < rows - 5; ++i, ++row) {
            const JVal *item = items->items[i];
            if (i == state->conversation) attron(A_REVERSE);
            snprintf(text, sizeof text, " %s %.16s  %4s  %-20s %s",
                     i == state->conversation ? ">" : " ",
                     member_string(item, "id"),
                     json_get(item, "messages") && json_get(item, "messages")->type == J_NUM ?
                     "msgs" : "",
                     member_string(item, "model"), member_string(item, "title"));
            line(row, columns - 1, text);
            if (i == state->conversation) attroff(A_REVERSE);
        }
        if (items && items->type == J_ARR && state->conversation < items->count) {
            const JVal *item = items->items[state->conversation];
            snprintf(text, sizeof text, " system: %s", member_string(item, "system"));
            line(rows - 5, columns - 1, text);
            line(rows - 4, columns - 1, member_string(item, "reason"));
        }
        line(rows - 3, columns - 1, state->message);
        line(rows - 2, columns - 1, " up/down select  e edit prompt  g refresh  q back");
        refresh();
        json_free(list);
        goto done;
    }
    attron(A_REVERSE);
    line(0, columns - 1, " Ananke native dashboard (experimental) ");
    attroff(A_REVERSE);
    const JVal *installations = json_get(status, "installations");
    const JVal *entry = selected_entry(status, state->selected);
    int row = 2, visible = rows - 10;
    if (visible < 1) visible = 1;
    size_t first = state->selected >= (size_t)visible ? state->selected - (size_t)visible + 1 : 0;
    for (size_t i = installations && installations->type == J_ARR ? first : 0;
         installations && installations->type == J_ARR && i < installations->count && row < 2 + visible; ++i, ++row) {
        const JVal *candidate = installations->items[i];
        if (i == state->selected) attron(A_REVERSE);
        snprintf(text, sizeof text, " %s %-20s %-9s %s", i == state->selected ? ">" : " ",
                 member_string(candidate, "name"), member_string(candidate, "state"),
                 member_string(candidate, "path"));
        line(row, columns - 1, text);
        if (i == state->selected) attroff(A_REVERSE);
    }
    row += row == 2 ? 0 : 1;
    const JVal *moirae = json_get(entry, "moirae");
    const JVal *moirai = json_get(entry, "moirai");
    const JVal *sessions = json_get(moirae, "sessions");
    const JVal *conversations = json_get(moirai, "conversations");
    snprintf(text, sizeof text, " selected: %s   sessions: %.0f   conversations: %.0f",
             member_string(entry, "name"),
             sessions && sessions->type == J_NUM ? sessions->num : 0,
             conversations && conversations->type == J_NUM ? conversations->num : 0);
    if (row < rows - 6) line(row++, columns - 1, text);
    const JVal *processes = json_get(json_get(status, "processes"), member_string(entry, "name"));
    const JVal *process_count = json_get(processes, "count");
    const char *model = running_model(processes);
    if (*model) {
        snprintf(text, sizeof text, " loaded model: %s", model);
        if (row < rows - 6) line(row++, columns - 1, text);
    } else if (*gateway_default_model(processes)) {
        snprintf(text, sizeof text, " no model loaded; gateway default: %s",
                 gateway_default_model(processes));
        if (row < rows - 6) line(row++, columns - 1, text);
    }
    double idle = json_get(settings, "idle_suspend_seconds")->num;
    const JVal *stop_on_tool_value = json_get(settings, "stop_on_tool_call");
    bool stop_on_tool = stop_on_tool_value && stop_on_tool_value->type == J_BOOL &&
                        stop_on_tool_value->boolean;
    const JVal *stop_on_every_value = json_get(settings, "stop_on_every_turn");
    bool stop_on_every = stop_on_every_value && stop_on_every_value->type == J_BOOL &&
                         stop_on_every_value->boolean;
    if (idle > 0) {
        snprintf(text, sizeof text, " gateway/proxy processes: %.0f   allocator: %s   proxy port: %.0f   idle suspend: %.0f s   tool-call stop: %s   every-turn stop: %s",
                 process_count && process_count->type == J_NUM ? process_count->num : 0,
                 member_string(settings, "allocator"),
                 json_get(settings, "proxy_port")->num, idle, stop_on_tool ? "on" : "off",
                 stop_on_every ? "on" : "off");
    } else {
        snprintf(text, sizeof text, " gateway/proxy processes: %.0f   allocator: %s   proxy port: %.0f   idle suspend: off   tool-call stop: %s   every-turn stop: %s",
                 process_count && process_count->type == J_NUM ? process_count->num : 0,
                 member_string(settings, "allocator"),
                 json_get(settings, "proxy_port")->num, stop_on_tool ? "on" : "off",
                 stop_on_every ? "on" : "off");
    }
    if (row < rows - 6) line(row++, columns - 1, text);
    if (state->install_pid > 0 && columns >= 24 && rows >= 8) {
        int bar_width = columns - 24;
        if (bar_width > 60) bar_width = 60;
        int filled = (int)(state->install_overall * bar_width);
        if (filled < 0) filled = 0;
        if (filled > bar_width) filled = bar_width;
        char bar[61];
        for (int i = 0; i < bar_width; ++i) bar[i] = i < filled ? '#' : '-';
        bar[bar_width] = '\0';
        snprintf(text, sizeof text, " install %3.0f%% [%s]", state->install_overall * 100, bar);
        line(rows - 4, columns - 1, text);
        if (row < rows - 5 && state->install_phase[0])
            line(row, columns - 1, state->install_phase);
    }
    snprintf(text, sizeof text, " %s", state->message);
    line(rows - 3, columns - 1, text);
    line(rows - 2, columns - 1,
         " n models I install x cancel  a attach d detach f forget u start h stop A allocator Z tool-stop Y every-turn p prompt s conversations q quit");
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

static int prompt_line(const char *question, char *answer, size_t size) {
    int rows, columns, cancelled = 0;
    getmaxyx(stdscr, rows, columns);
    echo();
    curs_set(1);
    move(rows - 3, 0);
    clrtoeol();
    line(rows - 3, columns - 1, question);
    refresh();
    timeout(-1);
    if (getnstr(answer, (int)(size - 1)) == ERR) {
        answer[0] = '\0';
        cancelled = 1;
    }
    noecho();
    curs_set(0);
    return !cancelled;
}

static int start_install(Dashboard *state, const char *model, const char *precision) {
    char name[65], *args[16], admin_args[4096] = "";
    int pipes_out[2], pipes_err[2];
    posix_spawn_file_actions_t actions;
    posix_spawnattr_t attributes;
    if (!dashboard_name(state, name) || state->install_pid > 0) return 0;
    size_t argc = 0;
    args[argc++] = (char *)state->admin;
    if (state->home) {
        args[argc++] = "--home";
        args[argc++] = (char *)state->home;
    }
    args[argc++] = "install";
    args[argc++] = name;
    args[argc++] = (char *)model;
    if (*precision) {
        args[argc++] = "--precision";
        args[argc++] = (char *)precision;
    }
    args[argc++] = "--accept-license";
    args[argc++] = "apache-2.0";
    args[argc++] = "--json";
    args[argc] = NULL;
    if (pipe(pipes_out) || pipe(pipes_err)) {
        snprintf(state->message, sizeof state->message, "cannot open installer pipes");
        return 0;
    }
    int error = posix_spawn_file_actions_init(&actions);
    if (!error) error = posix_spawnattr_init(&attributes);
    if (!error) error = posix_spawn_file_actions_addclose(&actions, pipes_out[0]);
    if (!error) error = posix_spawn_file_actions_addclose(&actions, pipes_err[0]);
    if (!error) error = posix_spawn_file_actions_adddup2(&actions, pipes_out[1], STDOUT_FILENO);
    if (!error) error = posix_spawn_file_actions_adddup2(&actions, pipes_err[1], STDERR_FILENO);
    if (!error) error = posix_spawn_file_actions_addclose(&actions, pipes_out[1]);
    if (!error) error = posix_spawn_file_actions_addclose(&actions, pipes_err[1]);
    if (!error) error = posix_spawnattr_setflags(&attributes, POSIX_SPAWN_SETPGROUP);
    if (!error) error = posix_spawnattr_setpgroup(&attributes, 0);
    if (!error) error = posix_spawnp(&state->install_pid, state->admin, &actions, &attributes,
                                     args, environ);
    posix_spawn_file_actions_destroy(&actions);
    posix_spawnattr_destroy(&attributes);
    close(pipes_out[1]);
    close(pipes_err[1]);
    if (error) {
        close(pipes_out[0]); close(pipes_err[0]);
        state->install_pid = 0;
        snprintf(state->message, sizeof state->message, "cannot start installer: %s", strerror(error));
        return 0;
    }
    state->install_out = pipes_out[0];
    state->install_err = pipes_err[0];
    fcntl(state->install_out, F_SETFL, fcntl(state->install_out, F_GETFL) | O_NONBLOCK);
    fcntl(state->install_err, F_SETFL, fcntl(state->install_err, F_GETFL) | O_NONBLOCK);
    state->install_used = 0;
    state->install_error[0] = '\0';
    state->install_phase[0] = '\0';
    state->install_label[0] = '\0';
    state->install_overall = 0;
    snprintf(state->install_model, sizeof state->install_model, "%s", model);
    snprintf(state->message, sizeof state->message, "installing %s into %s", model, name);
    (void)admin_args;
    return 1;
}

static void list_models(Dashboard *state) {
    char name[65];
    if (!dashboard_name(state, name)) return;
    const char *const args[] = {"models", name, "--json", NULL};
    char *reply = run_admin(state, args, state->message, sizeof state->message);
    if (!reply) return;
    JVal *models = json_parse_str(reply);
    if (!models || models->type != J_ARR) {
        free(reply); json_free(models);
        snprintf(state->message, sizeof state->message, "invalid model catalog");
        return;
    }
    char summary[1024] = "";
    size_t used = 0;
    for (size_t i = 0; i < models->count; ++i) {
        const JVal *entry = models->items[i];
        if (i && used + 4 < sizeof summary)
            used += (size_t)snprintf(summary + used, sizeof summary - used, " | ");
        used += (size_t)snprintf(summary + used, sizeof summary - used, "%s [",
                                 member_string(entry, "name"));
        const JVal *installed = json_get(entry, "installed");
        if (installed && installed->type == J_ARR && installed->count) {
            for (size_t j = 0; j < installed->count; ++j) {
                const char *precision = json_str(installed->items[j]);
                if (j && used + 2 < sizeof summary)
                    used += (size_t)snprintf(summary + used, sizeof summary - used, ",");
                if (precision)
                    used += (size_t)snprintf(summary + used, sizeof summary - used, "%s", precision);
            }
        } else used += (size_t)snprintf(summary + used, sizeof summary - used, "not installed");
        if (used + 2 < sizeof summary)
            used += (size_t)snprintf(summary + used, sizeof summary - used, "]");
    }
    snprintf(state->message, sizeof state->message, "%s", *summary ? summary : "no supported models");
    json_free(models);
    free(reply);
}

static void update_install_progress(Dashboard *state, const char *line) {
    JVal *value = json_parse_str(line);
    const JVal *overall = json_get(value, "overall");
    const char *phase = json_str(json_get(value, "phase_name"));
    const char *label = json_str(json_get(value, "label"));
    const char *error = json_str(json_get(value, "error"));
    if (!value || value->type != J_OBJ || !overall || overall->type != J_NUM) {
        json_free(value);
        return;
    }
    state->install_overall = overall->num;
    if (state->install_overall < 0) state->install_overall = 0;
    if (state->install_overall > 1) state->install_overall = 1;
    snprintf(state->install_phase, sizeof state->install_phase, "%s", phase ? phase : "");
    snprintf(state->install_label, sizeof state->install_label, "%s", label ? label : "");
    snprintf(state->message, sizeof state->message, "installing %s: %.0f%% %s%s%s",
             state->install_model, state->install_overall * 100, state->install_phase,
             state->install_label[0] ? " - " : "", state->install_label);
    if (error && *error) {
        snprintf(state->message, sizeof state->message, "installing %s failed: %s",
                 state->install_model, error);
    }
    json_free(value);
}

static void close_install_pipes(Dashboard *state) {
    if (state->install_out >= 0) close(state->install_out);
    if (state->install_err >= 0) close(state->install_err);
    state->install_out = state->install_err = -1;
}

static void poll_install(Dashboard *state) {
    char block[4096];
    if (state->install_pid <= 0) return;
    ssize_t count;
    while ((count = read(state->install_err, block, sizeof block - 1)) > 0) {
        block[count] = '\0';
        snprintf(state->install_error, sizeof state->install_error, "%.*s",
                 (int)count, block);
    }
    while ((count = read(state->install_out, block, sizeof block)) > 0) {
        size_t copy = (size_t)count < sizeof state->install_pending - state->install_used - 1 ?
                      (size_t)count : sizeof state->install_pending - state->install_used - 1;
        memcpy(state->install_pending + state->install_used, block, copy);
        state->install_used += copy;
        state->install_pending[state->install_used] = '\0';
        char *line;
        while ((line = memchr(state->install_pending, '\n', state->install_used))) {
            *line = '\0';
            update_install_progress(state, state->install_pending);
            size_t consumed = (size_t)(line - state->install_pending) + 1;
            memmove(state->install_pending, line + 1, state->install_used - consumed);
            state->install_used -= consumed;
        }
    }
    int status;
    pid_t ended = waitpid(state->install_pid, &status, WNOHANG);
    if (ended == state->install_pid) {
        close_install_pipes(state);
        state->install_pid = 0;
        if (WIFEXITED(status) && WEXITSTATUS(status) == 0)
            snprintf(state->message, sizeof state->message, "installed %s", state->install_model);
        else if (WIFEXITED(status) && WEXITSTATUS(status) == 130)
            snprintf(state->message, sizeof state->message, "install cancelled");
        else
            snprintf(state->message, sizeof state->message, "install failed: %s",
                     *state->install_error ? state->install_error : "installer exited");
    }
}

static void cancel_install(Dashboard *state, int wait) {
    if (state->install_pid <= 0) return;
    pid_t child = state->install_pid;
    kill(-child, SIGTERM);
    snprintf(state->message, sizeof state->message, "cancelling %s...", state->install_model);
    if (!wait) return;
    for (int i = 0; i < 200 && state->install_pid > 0; ++i) {
        poll_install(state);
        if (state->install_pid <= 0) return;
        struct timespec delay = {.tv_nsec = 50000000};
        nanosleep(&delay, NULL);
    }
    kill(-child, SIGKILL);
    int status;
    while (waitpid(child, &status, 0) < 0 && errno == EINTR) {}
    close_install_pipes(state);
    state->install_pid = 0;
    snprintf(state->message, sizeof state->message, "install cancelled");
}

static int dashboard_input_timeout(const Dashboard *state) {
    if (state->install_pid > 0) return 100;
    return state->auto_refresh ? state->interval * 1000 : -1;
}

static void command_action(Dashboard *state, const char *const *command, const char *pending, int start) {
    snprintf(state->message, sizeof state->message, "%s", pending);
    draw(state);
    char *output = run_admin(state, command, state->message, sizeof state->message);
    if (output) {
        if (start) {
            JVal *reply = json_parse_str(output);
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
    char name[65];
    if (!dashboard_name(state, name)) return;
    const char *const args[] = {"gateways", name, "--json", NULL};
    char *output = run_admin(state, args, state->message, sizeof state->message);
    if (!output) return;
    JVal *gateways = json_parse_str(output);
    free(output);
    if (!gateways || gateways->type != J_ARR) {
        snprintf(state->message, sizeof state->message, "native admin returned invalid gateway JSON");
        json_free(gateways);
        return;
    }
    const char *socket = gateways->count ? member_string(gateways->items[0], "socket") : "";
    if (!*socket) {
        snprintf(state->message, sizeof state->message, "no gateway is running for %s", name);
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
    char name[65];
    if (!dashboard_name(state, name)) return;
    const char *const get_args[] = {"prompt", name, "get", NULL};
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
    const char *const set_args[] = {"prompt", name, "set", "--file", path, NULL};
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

static void edit_conversation_prompt(Dashboard *state) {
    JVal *list = state->conversations ? json_parse(state->conversations,
                                                  strlen(state->conversations)) : NULL;
    const JVal *item = list && list->type == J_ARR && state->conversation < list->count ?
                       list->items[state->conversation] : NULL;
    const JVal *editable = json_get(item, "editable");
    const char *id = member_string(item, "id");
    char name[65], old[65537], changed[65537];
    if (!editable || editable->type != J_BOOL || !editable->boolean) {
        snprintf(state->message, sizeof state->message, "cannot edit: %s", member_string(item, "reason"));
        json_free(list);
        return;
    }
    if (!dashboard_name(state, name)) { json_free(list); return; }
    const char *const get[] = {"session-prompt", name, id, "get", NULL};
    char *prompt = run_admin(state, get, state->message, sizeof state->message);
    if (!prompt) { json_free(list); return; }
    snprintf(old, sizeof old, "%s", prompt);
    free(prompt);
    if (!prompt_line(" New system prompt: ", changed, sizeof changed)) { json_free(list); return; }
    if (!strcmp(old, changed)) {
        snprintf(state->message, sizeof state->message, "system prompt unchanged");
        json_free(list);
        return;
    }
    if (*changed) {
        const char *const set[] = {"session-prompt", name, id, "set", "--text", changed, NULL};
        command_action(state, set, "saving conversation prompt...", 0);
    } else {
        const char *const clear[] = {"session-prompt", name, id, "clear", NULL};
        command_action(state, clear, "clearing conversation prompt...", 0);
    }
    refresh_conversations(state);
    json_free(list);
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
        poll_install(state);
        draw(state);
        timeout(dashboard_input_timeout(state));
        int key = getch();
        if (state->conversations_view) {
            if (key == 'q' || key == 27) state->conversations_view = 0;
            else if (key == KEY_UP || key == 'k') {
                if (state->conversation) --state->conversation;
            } else if (key == KEY_DOWN || key == 'j') {
                ++state->conversation;
                JVal *list = json_parse_str(state->conversations);
                if (list && list->type == J_ARR && state->conversation >= list->count)
                    state->conversation = list->count ? list->count - 1 : 0;
                json_free(list);
            } else if (key == 'e') edit_conversation_prompt(state);
            else if (key == 'g') refresh_conversations(state);
            continue;
        }
        if (key == 'q' || key == 27) {
            cancel_install(state, 1);
            break;
        }
        if (key == ERR && state->install_pid > 0) continue;
        if (key == ERR || key == 'g') {
            if (refresh_dashboard(state)) snprintf(state->message, sizeof state->message, "refreshed");
        } else if (key == 'r') {
            state->auto_refresh = !state->auto_refresh;
        } else if (key == 'i') {
            state->interval = state->interval == 1 ? 2 : state->interval == 2 ? 5 : state->interval == 5 ? 10 : 1;
        } else if (key == 'u') {
            char name[65] = "", question[256];
            if (dashboard_name(state, name)) snprintf(question, sizeof question,
                                                     " Start %s and its configured proxy? [y/N]", name);
            if (*name && confirm(question)) {
                const char *const args[] = {"start", name, "--json", NULL};
                command_action(state, args, "starting the gateway...", 1);
            }
        } else if (key == 'h') {
            char name[65] = "", question[256];
            if (dashboard_name(state, name)) snprintf(question, sizeof question,
                                                     " Stop %s and its proxy? [y/N]", name);
            if (*name && confirm(question)) {
                const char *const args[] = {"stop", name, NULL};
                command_action(state, args, "stopping the gateway...", 0);
            }
        } else if (key == KEY_UP || key == 'k') {
            if (state->selected) --state->selected;
            if (refresh_dashboard(state)) state->message[0] = '\0';
        } else if (key == KEY_DOWN || key == 'j') {
            ++state->selected;
            if (refresh_dashboard(state)) state->message[0] = '\0';
        } else if (key == 'v') {
            approvals(state);
        } else if (key == 'p') {
            edit_prompt(state);
        } else if (key == 's') {
            if (refresh_conversations(state)) state->conversations_view = 1;
        } else if (key == 'n') {
            list_models(state);
        } else if (key == 'I') {
            char model[128], precision[32];
            if (prompt_line(" Model (qwen3.8-27b, qwen3.8-27b-512k-q4_k_m, granite-4.2-30b-512k-q4_k_m, "
                            "qwen3.8-27b-512k-kivi8-g128-q4_k_m, "
                            "granite-4.2-30b-512k-kivi8-g128-q4_k_m, " MUSE_MODEL ", " MUSE_KIVI_MODEL ", "
                            MUSE_W4A8_MODEL ", "
                            "or all-MiniLM-L6-v2): ", model, sizeof model) &&
                prompt_line(" Precision (empty uses installer default): ", precision, sizeof precision)) {
                char name[65];
                if (!dashboard_name(state, name)) continue;
                const char *default_precision =
                    (!strcmp(model, MUSE_MODEL) || !strcmp(model, MUSE_KIVI_MODEL) ||
                     !strcmp(model, MUSE_W4A8_MODEL)) ? "q4_k" :
                    (!strcmp(model, "qwen3.8-27b-512k-q4_k_m") ||
                     !strcmp(model, "qwen3.8-27b-512k-kivi8-g128-q4_k_m") ||
                     !strcmp(model, "granite-4.2-30b-512k-q4_k_m") ||
                     !strcmp(model, "granite-4.2-30b-512k-kivi8-g128-q4_k_m")) ?
                    "q4_k_m" : "fp16";
                const char *const check[] = {"preflight", name, model, "--precision",
                                            *precision ? precision : default_precision,
                                            "--json", NULL};
                char *preflight = run_admin(state, check, state->message, sizeof state->message);
                JVal *reply = preflight ? json_parse_str(preflight) : NULL;
                const JVal *problems = json_get(reply, "problems");
                if (!reply || !problems || problems->type != J_ARR) {
                    free(preflight); json_free(reply);
                    snprintf(state->message, sizeof state->message, "invalid preflight reply");
                } else if (problems->count) {
                    snprintf(state->message, sizeof state->message, "preflight: %s",
                             json_str(problems->items[0]));
                    free(preflight); json_free(reply);
                } else {
                    free(preflight); json_free(reply);
                    start_install(state, model, precision);
                }
            }
        } else if (key == 'x' && state->install_pid > 0) {
            cancel_install(state, 0);
        } else if (key == 'd' || key == 'f') {
            char name[65] = "", question[256];
            if (dashboard_name(state, name)) {
                snprintf(question, sizeof question, key == 'd' ?
                         " Detach %s? Its files stay. [y/N]" :
                         " Forget %s? Its files stay. [y/N]", name);
                if (!strcmp(name, "default") || !confirm(question)) continue;
                const char *const args[] = {key == 'd' ? "detach" : "forget", name, NULL};
                command_action(state, args, key == 'd' ? "detaching..." : "forgetting...", 0);
            }
        } else if (key == 'w') {
            char name[65] = "", value[32];
            if (dashboard_name(state, name) && prompt_line(" Proxy port (off for none): ", value, sizeof value)) {
                const char *const args[] = {"proxy", name, value, NULL};
                command_action(state, args, "saving proxy port...", 0);
            }
        } else if (key == 'A') {
            char name[65] = "", value[16];
            if (dashboard_name(state, name) &&
                prompt_line(" Gateway allocator (system/proteus): ", value, sizeof value)) {
                const char *const args[] = {"allocator", name, value, NULL};
                command_action(state, args, "saving gateway allocator...", 0);
            }
        } else if (key == 'z') {
            char name[65] = "", value[32];
            if (dashboard_name(state, name) &&
                prompt_line(" Idle suspend seconds (off for none): ", value, sizeof value)) {
                const char *const args[] = {"idle-suspend", name, value, NULL};
                command_action(state, args, "saving idle suspend...", 0);
            }
        } else if (key == 'Z') {
            char name[65] = "";
            if (dashboard_name(state, name)) {
                JVal *settings = state->settings ? json_parse_str(state->settings) : NULL;
                const JVal *enabled = json_get(settings, "stop_on_tool_call");
                const char *value = enabled && enabled->type == J_BOOL && enabled->boolean ?
                    "off" : "on";
                const char *const args[] = {"stop-on-tool-call", name, value, NULL};
                command_action(state, args, "saving tool-call stop...", 0);
                json_free(settings);
            }
        } else if (key == 'Y') {
            char name[65] = "";
            if (dashboard_name(state, name)) {
                JVal *settings = state->settings ? json_parse_str(state->settings) : NULL;
                const JVal *enabled = json_get(settings, "stop_on_every_turn");
                const char *value = enabled && enabled->type == J_BOOL && enabled->boolean ?
                    "off" : "on";
                const char *const args[] = {"stop-on-every-turn", name, value, NULL};
                command_action(state, args, "saving every-turn stop...", 0);
                json_free(settings);
            }
        } else if (key == 'b') {
            char name[65] = "", value[32];
            if (dashboard_name(state, name) &&
                prompt_line(" Disk quota in GiB (off for none): ", value, sizeof value)) {
                const char *const args[] = {"disk", name, "--quota", value, NULL};
                command_action(state, args, "saving disk quota...", 0);
            }
        } else if (key == 't') {
            char name[65] = "", value[8];
            if (dashboard_name(state, name) &&
                prompt_line(" Tool-call display (on/off): ", value, sizeof value)) {
                const char *const args[] = {"display", name, value, NULL};
                command_action(state, args, "saving display setting...", 0);
            }
        } else if (key == 'm') {
            char name[65] = "", action[8], server[32];
            if (dashboard_name(state, name) &&
                prompt_line(" Built-in MCP action (on/off): ", action, sizeof action) &&
                prompt_line(" Server (clock/timers/reflection): ", server, sizeof server)) {
                const char *const args[] = {"mcp", name, action, server, NULL};
                command_action(state, args, "saving MCP setting...", 0);
            }
        } else if (key == 'a') {
            char path[PATH_MAX], name[65], message[PATH_MAX + 128];
            if (prompt_line(" Sandbox absolute path: ", path, sizeof path) &&
                prompt_line(" Name (empty uses marker/path): ", name, sizeof name)) {
                if (*name) {
                    const char *const args[] = {"attach", path, "--name", name, NULL};
                    snprintf(message, sizeof message, "attaching %s...", path);
                    command_action(state, args, message, 0);
                } else {
                    const char *const args[] = {"attach", path, NULL};
                    snprintf(message, sizeof message, "attaching %s...", path);
                    command_action(state, args, message, 0);
                }
            }
        } else if (key == 'c') {
            char name[65], path[PATH_MAX];
            if (prompt_line(" Sandbox name: ", name, sizeof name) &&
                prompt_line(" Destination absolute path: ", path, sizeof path)) {
                const char *const args[] = {"clone", name, path, NULL};
                command_action(state, args, "cloning...", 0);
            }
        } else if (key == 'o') {
            char name[65], path[PATH_MAX], archive[8];
            if (dashboard_name(state, name) &&
                prompt_line(" Export destination: ", path, sizeof path) &&
                prompt_line(" Archive (yes/no): ", archive, sizeof archive)) {
                if (!strcmp(archive, "no")) {
                    const char *const args[] = {"export", name, path, NULL};
                    command_action(state, args, "exporting...", 0);
                } else {
                    const char *const args[] = {"export", name, path, "--archive", NULL};
                    command_action(state, args, "exporting archive...", 0);
                }
            }
        } else if (key == 'l') {
            char source[PATH_MAX], name[65], path[PATH_MAX];
            if (prompt_line(" Export source: ", source, sizeof source) &&
                prompt_line(" New sandbox name: ", name, sizeof name) &&
                prompt_line(" Destination absolute path: ", path, sizeof path)) {
                const char *const args[] = {"import", source, name, path, NULL};
                command_action(state, args, "importing...", 0);
            }
        } else if (key != KEY_RESIZE) {
            snprintf(state->message, sizeof state->message, "This operation is not yet available in the native dashboard");
        }
    }
    endwin();
    free(state->conversations);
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
