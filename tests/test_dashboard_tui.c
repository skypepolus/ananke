#define ANANKE_TUI_NO_MAIN
#include "../tools/dashboard/tui.c"

#include <assert.h>
#include <poll.h>
#include <signal.h>
#include <util.h>

static void test_admin_commands(void) {
    char home[] = "/tmp/ananke-tui-XXXXXX";
    char error[512] = "";
    char admin[PATH_MAX];
    assert(mkdtemp(home));
    assert(realpath("build/ananke-admin", admin));
    Dashboard state = {.admin = admin, .home = home};
    assert(refresh_dashboard(&state));
    assert(strstr(state.status, "\"name\":\"default\""));
    assert(strstr(state.settings, "\"proxy_port\""));
    state.admin = "/bin/echo";
    assert(!refresh_dashboard(&state));
    assert(strstr(state.message, "invalid status JSON"));
    assert(strstr(state.status, "\"name\":\"default\""));
    free(state.status);
    free(state.settings);

    state.admin = "/not/a/native-admin";
    const char *const command[] = {"status", "--json", NULL};
    assert(!run_admin(&state, command, error, sizeof error));
    assert(strstr(error, "cannot start native admin"));
    assert(rmdir(home) == 0);
}

static void test_editor_arguments(void) {
    char command[] = "editor --wait 'two words' \"three words\" back\\ slash";
    char *args[10];
    assert(editor_arguments(command, args, 10));
    assert(!strcmp(args[0], "editor") && !strcmp(args[1], "--wait"));
    assert(!strcmp(args[2], "two words") && !strcmp(args[3], "three words"));
    assert(!strcmp(args[4], "back slash") && !args[5]);
    char bad[] = "editor 'unterminated";
    assert(!editor_arguments(bad, args, 10));
}

static void test_install_progress(void) {
    Dashboard state = {.install_pid = 123, .interval = 2,
                       .install_model = "all-MiniLM-L6-v2"};
    update_install_progress(&state,
                            "{\"overall\":0.42,\"phase_name\":\"streaming weights\","
                            "\"label\":\"model.safetensors\",\"error\":\"\"}");
    assert(state.install_overall > 0.419 && state.install_overall < 0.421);
    assert(!strcmp(state.install_phase, "streaming weights"));
    assert(!strcmp(state.install_label, "model.safetensors"));
    assert(strstr(state.message, "42%"));
    assert(dashboard_input_timeout(&state) == 100);
    state.install_pid = 0;
    assert(dashboard_input_timeout(&state) == -1);
    state.auto_refresh = 1;
    assert(dashboard_input_timeout(&state) == 2000);
}

static void test_running_model_lookup(void) {
    JVal *processes = json_parse_str(
        "{\"roots\":[{\"kind\":\"gateway\",\"model\":null,"
        "\"default_model\":\"granite-4.2-30b-512k-q4_k_m\","
        "\"children\":[{\"kind\":\"engine\",\"model\":\"qwen3.8-27b\","
        "\"precision\":\"q4_k_m\",\"children\":[]}]}]}");
    assert(processes);
    assert(!strcmp(running_model(processes), "qwen3.8-27b"));
    assert(!strcmp(gateway_default_model(processes),
                   "granite-4.2-30b-512k-q4_k_m"));
    json_free(processes);
}

static void test_install_cancellation(void) {
    posix_spawnattr_t attributes;
    pid_t child;
    char *args[] = {"/bin/sleep", "60", NULL};
    assert(posix_spawnattr_init(&attributes) == 0);
    assert(posix_spawnattr_setflags(&attributes, POSIX_SPAWN_SETPGROUP) == 0);
    assert(posix_spawnattr_setpgroup(&attributes, 0) == 0);
    assert(posix_spawn(&child, args[0], NULL, &attributes, args, environ) == 0);
    posix_spawnattr_destroy(&attributes);
    Dashboard state = {.install_pid = child, .install_out = -1, .install_err = -1,
                       .install_model = "all-MiniLM-L6-v2"};
    cancel_install(&state, 1);
    assert(state.install_pid == 0);
    assert(waitpid(child, NULL, WNOHANG) == -1 && errno == ECHILD);
}

static void test_terminal(int editor_fails) {
    char home[] = "/tmp/ananke-tui-pty-XXXXXX";
    char output[65536] = "";
    char editor[PATH_MAX], prompt[PATH_MAX], settings[PATH_MAX], registry[PATH_MAX];
    int master, slave, status = 0, exited = 0, sent = 0;
    size_t used = 0;
    pid_t child;
    posix_spawn_file_actions_t actions;
    assert(mkdtemp(home));
    char sandbox[PATH_MAX], registration[PATH_MAX];
    assert(snprintf(registry, sizeof registry, "%s/.ananke", home) < (int)sizeof registry);
    assert(snprintf(sandbox, sizeof sandbox, "%s/sandbox", home) < (int)sizeof sandbox);
    assert(snprintf(registration, sizeof registration, "%s/sandbox.toml", registry) < (int)sizeof registration);
    assert(mkdir(registry, 0700) == 0 && mkdir(sandbox, 0700) == 0);
    char sandbox_moirae[PATH_MAX], sandbox_moirai[PATH_MAX];
    assert(snprintf(sandbox_moirae, sizeof sandbox_moirae, "%s/moirae", sandbox) < (int)sizeof sandbox_moirae);
    assert(snprintf(sandbox_moirai, sizeof sandbox_moirai, "%s/moirai", sandbox) < (int)sizeof sandbox_moirai);
    assert(mkdir(sandbox_moirae, 0700) == 0 && mkdir(sandbox_moirai, 0700) == 0);
    int registration_fd = open(registration, O_WRONLY | O_CREAT | O_EXCL, 0600);
    assert(registration_fd >= 0);
    dprintf(registration_fd, "name = \"sandbox\"\npath = \"%s\"\nattached = true\n", sandbox);
    assert(close(registration_fd) == 0);
    assert(snprintf(editor, sizeof editor, "%s/editor", home) < (int)sizeof editor);
    int fd = open(editor, O_WRONLY | O_CREAT | O_EXCL, 0700);
    assert(fd >= 0);
    const char *script = editor_fails ? "#!/bin/sh\nprintf 'discard me\\n' > \"$1\"\nexit 1\n" :
                                        "#!/bin/sh\nprintf 'native prompt\\n' > \"$1\"\n";
    assert(write(fd, script, strlen(script)) == (ssize_t)strlen(script));
    assert(close(fd) == 0);
    assert(openpty(&master, &slave, NULL, NULL, NULL) == 0);
    assert(posix_spawn_file_actions_init(&actions) == 0);
    assert(posix_spawn_file_actions_adddup2(&actions, slave, STDIN_FILENO) == 0);
    assert(posix_spawn_file_actions_adddup2(&actions, slave, STDOUT_FILENO) == 0);
    assert(posix_spawn_file_actions_adddup2(&actions, slave, STDERR_FILENO) == 0);
    assert(posix_spawn_file_actions_addclose(&actions, master) == 0);
    assert(posix_spawn_file_actions_addclose(&actions, slave) == 0);
    assert(setenv("TERM", "xterm", 1) == 0);
    assert(unsetenv("ANANKE_ADMIN") == 0);
    assert(unsetenv("VISUAL") == 0);
    assert(setenv("EDITOR", editor, 1) == 0);
    char *args[] = {"build/ananke-tui", "--home", home, NULL};
    assert(posix_spawn(&child, args[0], &actions, NULL, args, environ) == 0);
    posix_spawn_file_actions_destroy(&actions);
    close(slave);
    for (int i = 0; i < 100; ++i) {
        struct pollfd descriptor = {master, POLLIN, 0};
        int ready = poll(&descriptor, 1, 100);
        assert(ready >= 0 || errno == EINTR);
        if (ready > 0 && (descriptor.revents & POLLIN) && used < sizeof output - 1) {
            ssize_t n = read(master, output + used, sizeof output - 1 - used);
            if (n > 0) { used += (size_t)n; output[used] = '\0'; }
        }
        if (!sent && strstr(output, "Ananke native dashboard")) {
            assert(write(master, "junpsqn?q", 9) == 9);
            sent = 1;
        }
        pid_t result = waitpid(child, &status, WNOHANG);
        if (result == child) { exited = 1; break; }
        assert(result == 0 || (result < 0 && errno == EINTR));
    }
    if (!exited) {
        kill(child, SIGKILL);
        wait_child(child, &status);
    }
    close(master);
    assert(sent && exited && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    assert(strstr(output, "Start sandbox"));
    assert(strstr(output, "Native conversations"));
    assert(strstr(output, "qwen3.8-27b"));
    assert(strstr(output, "not yet available"));
    assert(snprintf(settings, sizeof settings, "%s/settings", registry) < (int)sizeof settings);
    assert(snprintf(prompt, sizeof prompt, "%s/sandbox.system.txt", settings) < (int)sizeof prompt);
    if (editor_fails) {
        assert(strstr(output, "editor failed"));
        assert(access(prompt, F_OK) == -1 && errno == ENOENT);
    } else {
        fd = open(prompt, O_RDONLY);
        assert(fd >= 0);
        char content[64] = {0};
        assert(read(fd, content, sizeof content) == 14);
        assert(!strcmp(content, "native prompt\n"));
        close(fd);
        assert(unlink(prompt) == 0);
        assert(rmdir(settings) == 0);
    }
    assert(unlink(registration) == 0);
    assert(rmdir(registry) == 0);
    assert(unlink(editor) == 0);
    assert(rmdir(sandbox_moirae) == 0 && rmdir(sandbox_moirai) == 0 && rmdir(sandbox) == 0);
    assert(rmdir(home) == 0);
}

int main(void) {
    test_admin_commands();
    test_editor_arguments();
    test_install_progress();
    test_running_model_lookup();
    test_install_cancellation();
    test_terminal(0);
    test_terminal(1);
    return 0;
}
