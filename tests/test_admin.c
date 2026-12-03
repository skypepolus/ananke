#define _DARWIN_C_SOURCE
#define ANANKE_ADMIN_NO_MAIN
#include "../tools/dashboard/admin.c"

#include <assert.h>

static void test_numbers_and_names(void) {
    long number = 0;
    assert(admin_parse_nonnegative("0", 65535, &number) && number == 0);
    assert(admin_parse_nonnegative("8888", 65535, &number) && number == 8888);
    assert(!admin_parse_nonnegative("-1", 65535, &number));
    assert(!admin_parse_nonnegative("65536", 65535, &number));
    assert(admin_valid_name("alpha-2"));
    assert(!admin_valid_name("default"));
    assert(!admin_valid_name("../escape"));
}

static void test_native_prompt(void) {
    char home[] = "/tmp/ananke-prompt-XXXXXX";
    char settings_path[PATH_MAX], path[PATH_MAX], nested[PATH_MAX], nested_settings[PATH_MAX], error[512];
    struct stat st;
    assert(mkdtemp(home));
    assert(snprintf(settings_path, sizeof settings_path, "%s/settings", home) < (int)sizeof settings_path);
    assert(snprintf(path, sizeof path, "%s/default.system.txt", settings_path) < (int)sizeof path);
    char *value = ananke_dashboard_prompt_get(home, "default", error, sizeof error);
    assert(value && !strcmp(value, ""));
    free(value);
    assert(ananke_dashboard_prompt_set(home, "default", "A \xc3\xa9\n", error, sizeof error) == 1);
    assert(stat(path, &st) == 0 && (st.st_mode & 0777) == 0600);
    value = ananke_dashboard_prompt_get(home, "default", error, sizeof error);
    assert(value && !strcmp(value, "A \xc3\xa9\n"));
    free(value);
    assert(ananke_dashboard_prompt_set(home, "default", "\xed\xa0\x80", error, sizeof error) == -1);
    assert(ananke_dashboard_prompt_set(home, "../escape", "bad", error, sizeof error) == -1);
    value = ananke_dashboard_prompt_get(home, "default", error, sizeof error);
    assert(value && !strcmp(value, "A \xc3\xa9\n"));
    free(value);
    char *big = malloc(65538);
    assert(big);
    memset(big, 'x', 65537);
    big[65536] = '\0';
    assert(ananke_dashboard_prompt_set(home, "default", big, error, sizeof error) == 1);
    big[65536] = 'x';
    big[65537] = '\0';
    assert(ananke_dashboard_prompt_set(home, "default", big, error, sizeof error) == -1);
    free(big);
    assert(ananke_dashboard_prompt_set(home, "default", " \t\n", error, sizeof error) == 0);
    assert(access(path, F_OK) == -1 && errno == ENOENT);
    assert(ananke_dashboard_prompt_set(home, "default", "", error, sizeof error) == 0);
    assert(symlink("/dev/null", path) == 0);
    assert(!ananke_dashboard_prompt_get(home, "default", error, sizeof error));
    assert(ananke_dashboard_prompt_set(home, "default", "replacement", error, sizeof error) == 1);
    assert(lstat(path, &st) == 0 && S_ISREG(st.st_mode));
    assert(unlink(path) == 0);
    assert(snprintf(nested, sizeof nested, "%s/nested/home", home) < (int)sizeof nested);
    assert(snprintf(nested_settings, sizeof nested_settings, "%s/settings", nested) < (int)sizeof nested_settings);
    assert(ananke_dashboard_prompt_set(nested, "default", "nested", error, sizeof error) == 1);
    assert(ananke_dashboard_prompt_set(nested, "default", "", error, sizeof error) == 0);
    assert(rmdir(nested_settings) == 0);
    assert(rmdir(nested) == 0);
    assert(snprintf(nested, sizeof nested, "%s/nested", home) < (int)sizeof nested);
    assert(rmdir(nested) == 0);
    assert(rmdir(settings_path) == 0);
    assert(rmdir(home) == 0);
}

static void write_registration(const char *file, const char *text) {
    int fd = open(file, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    assert(fd >= 0);
    size_t length = strlen(text);
    assert(write(fd, text, length) == (ssize_t)length);
    assert(close(fd) == 0);
}

static void test_native_sandbox_registration(void) {
    char home[] = "/tmp/ananke-registry-XXXXXX";
    char file[PATH_MAX], error[512];
    int attached = -1;
    assert(mkdtemp(home));
    assert(snprintf(file, sizeof file, "%s/box.toml", home) < (int)sizeof file);
    write_registration(file,
        "name = \"box\"\npath = \"/tmp/a \\\"quote\\\" \\\\ slash\\u0009tab\"\n"
        "attached = false\ncreated = \"2026-01-01\"\ncloned_from = \"default\"\n");
    char *root = ananke_dashboard_sandbox_root(home, "box", &attached, error, sizeof error);
    assert(root && !strcmp(root, "/tmp/a \"quote\" \\ slash\ttab") && attached == 0);
    free(root);

    write_registration(file, "path = '/tmp/box' # comment\n");
    root = ananke_dashboard_sandbox_root(home, "box", &attached, error, sizeof error);
    assert(root && !strcmp(root, "/tmp/box") && attached == 1);
    free(root);

    const char *invalid[] = {
        "name = \"other\"\npath = \"/tmp/box\"\n",
        "path = \"relative\"\n",
        "path = \"/tmp/box\"\nattached = false\nattached = true\n",
        "path = \"/tmp/box\"\ncreated = \"one\"\ncreated = \"two\"\n",
        "path = \"/tmp/box\"\nunknown = \"value\"\n",
        "path = \"/tmp/box\"\n[table]\n",
        "path = \"/tmp/\\u0000bad\"\n",
        "path = \"/tmp/\\ud800\"\n",
        "path = \"/tmp/\xff\"\n",
        "path = \"/tmp\\/box\"\n"
    };
    for (size_t i = 0; i < sizeof invalid / sizeof invalid[0]; ++i) {
        write_registration(file, invalid[i]);
        assert(!ananke_dashboard_sandbox_root(home, "box", &attached, error, sizeof error));
        assert(*error);
    }
    assert(!ananke_dashboard_sandbox_root(home, "../box", &attached, error, sizeof error));
    assert(!ananke_dashboard_sandbox_root(home, "Default", &attached, error, sizeof error));
    assert(unlink(file) == 0);
    assert(symlink("/dev/null", file) == 0);
    assert(!ananke_dashboard_sandbox_root(home, "box", &attached, error, sizeof error));
    assert(unlink(file) == 0);
    assert(mkfifo(file, 0600) == 0);
    assert(!ananke_dashboard_sandbox_root(home, "box", &attached, error, sizeof error));
    assert(unlink(file) == 0);
    assert(rmdir(home) == 0);
}

static void test_json_and_configuration(void) {
    const char *source =
        "{\"default_model\":\"alpha\",\"models\":{\"alpha\":{},"
        "\"qwen3.8-27b-q4_k_m\":{\"chat_template\":\"qwen3.8-27b\"}}}";
    char *changed;
    char *value = admin_json_member("{\"socket\":\"/a b/moirai.sock\"}", "socket");
    assert(value && strcmp(value, "/a b/moirai.sock") == 0);
    free(value);
    assert(admin_json_models_has(source, "alpha"));
    assert(!admin_json_models_has(source, "missing"));
    changed = admin_add_default_model((char *)source, "alpha");
    assert(changed && strstr(changed, "\"default_model\":\"alpha\""));
    free(changed);
    changed = admin_apply_idle(source, 60);
    assert(changed);
    assert(strstr(changed,
                 "\"qwen3.8-27b-q4_k_m\":{\"chat_template\":\"qwen3.8-27b\","
                 "\"pressure_suspend\":{\"client_tool_idle_seconds\":60}}"));
    assert(strstr(changed, "\"alpha\":{}"));
    free(changed);
}

static void test_command_socket_parsing(void) {
    const char *configured =
        "/h/.moirai/bin/moirai --config /h/.ananke/gateway/default.json --socket /h/sock";
    assert(strcmp(admin_option(configured, "--config"), "/h/.ananke/gateway/default.json") == 0);
    assert(strcmp(admin_option(configured, "--socket"), "/h/sock") == 0);
    assert(admin_program_is(configured, "moirai"));
    assert(!admin_program_is(configured, "moirai-proxy"));
    assert(admin_program_is("/h/.moirai/bin/moirai-proxy --port 9000", "moirai-proxy"));
}

static void test_spawn_preserves_template_and_mcp_settings(void) {
    AdminPaths paths = {0};
    AdminSettings settings = {0};
    char *const arguments[] = {"/usr/bin/env", NULL};
    char *old_templates = getenv("ANANKE_CHAT_TEMPLATES") ? strdup(getenv("ANANKE_CHAT_TEMPLATES")) : NULL;
    char *old_mcp = getenv("MOIRAI_BUILTIN_MCP") ? strdup(getenv("MOIRAI_BUILTIN_MCP")) : NULL;
    paths.suite_home = "/tmp";
    paths.moirae = "/tmp/.moirae";
    paths.moirai = "/tmp/.moirai";
    paths.ananke = "/tmp/.ananke";
    paths.name = "default";
    assert(setenv("ANANKE_CHAT_TEMPLATES", "/custom/chat_templates.json", 1) == 0);
    assert(setenv("MOIRAI_BUILTIN_MCP", "reflection", 1) == 0);
    for (int managed = 0; managed <= 1; managed++) {
        char path[] = "build/test-admin-env-XXXXXX";
        int descriptor = mkstemp(path), status;
        assert(descriptor >= 0);
        settings.managed = managed;
        settings.clock_on = true;
        pid_t child = admin_spawn("/usr/bin/env", arguments, descriptor, &paths, &settings);
        assert(child > 0);
        assert(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
        close(descriptor);
        char *output = admin_read_file(path, 1024 * 1024);
        assert(output && strstr(output, "ANANKE_CHAT_TEMPLATES=/custom/chat_templates.json\n"));
        assert(!strstr(output, "MOIRAI_BUILTIN_MCP=reflection"));
        assert(managed ? strstr(output, "MOIRAI_BUILTIN_MCP=clock\n") != NULL :
                         strstr(output, "MOIRAI_BUILTIN_MCP=") == NULL);
        free(output);
        assert(unlink(path) == 0);
    }
    if (old_templates) { setenv("ANANKE_CHAT_TEMPLATES", old_templates, 1); free(old_templates); }
    else unsetenv("ANANKE_CHAT_TEMPLATES");
    if (old_mcp) { setenv("MOIRAI_BUILTIN_MCP", old_mcp, 1); free(old_mcp); }
    else unsetenv("MOIRAI_BUILTIN_MCP");
}

static void test_settings_defaults_and_overrides(void) {
    AdminPaths paths = {0};
    AdminSettings settings;
    char *path;
    int descriptor;
    const char text[] =
        "[builtin_mcp]\nclock = true\nreflection = false\n"
        "[display]\ntool_calls = true\n"
        "[memory]\nidle_suspend_seconds = 90\n"
        "[proxy]\nport = 0\n";
    assert(!system("rm -rf build/test-admin-state && mkdir -p build/test-admin-state/settings"));
    paths.suite_home = admin_strdup("/suite");
    paths.moirae = admin_strdup("/suite/.moirae");
    paths.moirai = admin_strdup("/suite/.moirai");
    paths.ananke = admin_strdup("build/test-admin-state");
    paths.name = admin_strdup("default");
    assert(admin_settings_load(&paths, &settings));
    assert(settings.idle == 60 && settings.proxy_port == 8888);
    path = admin_format("%s/settings/default.toml", paths.ananke);
    descriptor = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    assert(descriptor >= 0);
    assert(write(descriptor, text, strlen(text)) == (ssize_t)strlen(text));
    close(descriptor);
    assert(admin_settings_load(&paths, &settings));
    assert(settings.managed && settings.clock_on && !settings.reflection_on);
    assert(settings.tool_calls && settings.idle == 90 && settings.proxy_port == 0);
    free(path);
    admin_paths_free(&paths);
    assert(!system("rm -rf build/test-admin-state"));
}

static void test_process_and_status_shapes(void) {
    AdminProcess root = {0};
    AdminProcesses processes = {0};
    AdminBuffer output = {0};
    AdminPaths paths = {0};
    char *session;
    root.pid = 42;
    root.command = admin_strdup("/x/.moirai/bin/moirai --config /x/c.json");
    root.socket = admin_strdup("/x/.moirai/run/moirai.sock");
    root.elapsed = admin_strdup("01:02");
    root.rss = 1234;
    root.gateway = true;
    assert(admin_process_push(&processes, &root));
    admin_json_process_group(&output, &processes);
    assert(strstr(output.text, "\"roots\":[{\"pid\":42"));
    assert(strstr(output.text, "\"rss\":1263616"));
    assert(strstr(output.text, "\"elapsed\":\"01:02\""));
    admin_buffer_free(&output);
    admin_processes_free(&processes);

    assert(!system("rm -rf build/test-admin-status && mkdir -p "
                   "build/test-admin-status/.moirae/session/0123456789ABCDEF "
                   "build/test-admin-status/.moirai/session/ABCDEF0123456789"));
    paths.suite_home = admin_strdup("build/test-admin-status");
    paths.moirae = admin_strdup("build/test-admin-status/.moirae");
    paths.moirai = admin_strdup("build/test-admin-status/.moirai");
    paths.ananke = admin_strdup("build/test-admin-status/.ananke");
    paths.name = admin_strdup("default");
    assert(admin_count_sessions(paths.moirae) == 1);
    assert(admin_count_sessions(paths.moirai) == 1);
    assert(!admin_hex_session_name("short"));
    assert(admin_status_json(&paths, false) == 0);
    session = admin_format("%s/session/not-a-session", paths.moirae);
    free(session);
    admin_paths_free(&paths);
    assert(!system("rm -rf build/test-admin-status"));
}

int main(void) {
    test_numbers_and_names();
    test_native_prompt();
    test_native_sandbox_registration();
    test_json_and_configuration();
    test_command_socket_parsing();
    test_spawn_preserves_template_and_mcp_settings();
    test_settings_defaults_and_overrides();
    test_process_and_status_shapes();
    return 0;
}
