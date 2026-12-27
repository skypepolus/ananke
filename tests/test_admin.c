#define _DARWIN_C_SOURCE
#define ANANKE_ADMIN_NO_MAIN
#include "../tools/dashboard/admin.c"

#include <assert.h>
#include <utime.h>

static const char *test_program;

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

    const char *valid_python[] = {
        "path = \"/tmp/box\"\nattached = false\nattached = true\n",
        "path = \"/tmp/box\"\ncreated = \"one\"\ncreated = \"two\"\n",
        "path = \"/tmp/box\"\nunknown = [\"value\", 1_000, true]\n",
        "path = \"/tmp/box\"\n[table]\nkey = \"value\"\n"
    };
    for (size_t i = 0; i < sizeof valid_python / sizeof valid_python[0]; ++i) {
        write_registration(file, valid_python[i]);
        root = ananke_dashboard_sandbox_root(home, "box", &attached, error, sizeof error);
        assert(root && !strcmp(root, "/tmp/box") && attached == 1);
        free(root);
    }
    char renamed[PATH_MAX];
    assert(snprintf(renamed, sizeof renamed, "%s/not-the-name.toml", home) < (int)sizeof renamed);
    assert(rename(file, renamed) == 0);
    write_registration(renamed, "name = \"box\"\npath = \"/tmp/renamed\"\nattached = false\n");
    root = ananke_dashboard_sandbox_root(home, "box", &attached, error, sizeof error);
    assert(root && !strcmp(root, "/tmp/renamed") && attached == 0);
    free(root);
    assert(rename(renamed, file) == 0);
    const char *invalid[] = {
        "name = \"other\"\npath = \"/tmp/box\"\n",
        "path = \"/tmp/box\"\nunknown = nope\n",
        "path = \"/tmp/\\u0000bad\"\n",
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

static void write_file(const char *directory, const char *name, const char *text) {
    char path[PATH_MAX];
    assert(snprintf(path, sizeof path, "%s/%s", directory, name) < (int)sizeof path);
    int descriptor = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    assert(descriptor >= 0);
    assert(write(descriptor, text, strlen(text)) == (ssize_t)strlen(text));
    assert(close(descriptor) == 0);
}

static void test_native_disk_collection(void) {
    char home[] = "/tmp/ananke-disk-XXXXXX";
    char moirae[PATH_MAX], moirai[PATH_MAX], engine[PATH_MAX], conversation[PATH_MAX], cache[PATH_MAX];
    char archive[PATH_MAX], history[PATH_MAX], error[512];
    assert(mkdtemp(home));
    assert(snprintf(moirae, sizeof moirae, "%s/moirae/session", home) < (int)sizeof moirae);
    assert(snprintf(moirai, sizeof moirai, "%s/moirai/session", home) < (int)sizeof moirai);
    assert(system(admin_format("mkdir -p %s %s", moirae, moirai)) == 0);
    assert(snprintf(engine, sizeof engine, "%s/00000000000000E1", moirae) < (int)sizeof engine);
    assert(snprintf(conversation, sizeof conversation, "%s/0000000000000001", moirai) < (int)sizeof conversation);
    assert(mkdir(engine, 0700) == 0 && mkdir(conversation, 0700) == 0);
    write_file(engine, "history.tokens", "history");
    write_file(engine, "attention.kv", "cache");
    write_file(engine, "mamba.state", "state");
    write_file(conversation, "conversation.json",
               "{\"status\":\"clean\",\"pending\":false,\"links\":[{\"id\":\"00000000000000E1\"}]}");
    write_file(conversation, "conversation.lock", "");
    struct utimbuf old = {.actime = time(NULL) - 86400, .modtime = time(NULL) - 86400};
    char record[PATH_MAX], state[PATH_MAX], lock[PATH_MAX];
    assert(snprintf(record, sizeof record, "%s/conversation.json", conversation) < (int)sizeof record);
    assert(snprintf(state, sizeof state, "%s/mamba.state", engine) < (int)sizeof state);
    assert(snprintf(lock, sizeof lock, "%s/conversation.lock", conversation) < (int)sizeof lock);
    assert(snprintf(cache, sizeof cache, "%s/attention.kv", engine) < (int)sizeof cache);
    assert(snprintf(history, sizeof history, "%s/history.tokens", engine) < (int)sizeof history);
    assert(utime(record, &old) == 0 && utime(state, &old) == 0 && utime(lock, &old) == 0);
    assert(utime(cache, &old) == 0);
    assert(utime(history, &old) == 0);
    assert(utime(engine, &old) == 0 && utime(conversation, &old) == 0);
    AnankeDiskResult result;
    assert(ananke_dashboard_disk_collect(home, "default", admin_format("%s/moirae", home),
                                         admin_format("%s/moirai", home), UINT64_MAX, 0,
                                         &result, error, sizeof error) == 0);
    assert(access(cache, F_OK) == 0 && result.after == result.before);
    ananke_dashboard_disk_free(&result);
    assert(ananke_dashboard_disk_collect(home, "default", admin_format("%s/moirae", home),
                                         admin_format("%s/moirai", home), 1, 0,
                                         &result, error, sizeof error) == 0);
    assert(strstr(result.caches, "0000000000000001"));
    assert(strstr(result.archived, "0000000000000001"));
    assert(access(engine, F_OK) == -1 && access(conversation, F_OK) == -1);
    assert(snprintf(archive, sizeof archive, "%s/archive/default/0000000000000001.tar.gz",
                    home) < (int)sizeof archive);
    assert(access(archive, R_OK) == 0);
    ananke_dashboard_disk_free(&result);
    assert(unlink(archive) == 0);
    char *command = admin_format("rm -rf %s", home);
    assert(command && system(command) == 0);
    free(command);
}

static void test_start_collects_quota_before_gateway_validation(void) {
    char home[] = "/tmp/ananke-start-disk-XXXXXX";
    char path[PATH_MAX], settings_dir[PATH_MAX], settings_file[PATH_MAX];
    char engine[PATH_MAX], cache[PATH_MAX], conversation[PATH_MAX], record[PATH_MAX];
    AdminPaths paths = {0};
    assert(mkdtemp(home));
    assert(snprintf(path, sizeof path, "%s/.moirae/session/00000000000000E1", home) < (int)sizeof path);
    assert(snprintf(engine, sizeof engine, "%s/.moirae/session/00000000000000E1", home) < (int)sizeof engine);
    assert(snprintf(conversation, sizeof conversation, "%s/.moirai/session/0000000000000001", home) <
           (int)sizeof conversation);
    assert(system(admin_format("mkdir -p %s %s", engine, conversation)) == 0);
    write_file(engine, "attention.kv", "cache");
    write_file(engine, "history.tokens", "history");
    write_file(conversation, "conversation.json",
               "{\"status\":\"clean\",\"pending\":false,\"links\":[{\"id\":\"00000000000000E1\"}]}");
    write_file(conversation, "conversation.lock", "");
    struct utimbuf old = {.actime = time(NULL) - 86400, .modtime = time(NULL) - 86400};
    assert(snprintf(cache, sizeof cache, "%s/attention.kv", engine) < (int)sizeof cache);
    assert(snprintf(record, sizeof record, "%s/conversation.json", conversation) < (int)sizeof record);
    assert(utime(cache, &old) == 0 && utime(record, &old) == 0);
    assert(snprintf(settings_dir, sizeof settings_dir, "%s/.ananke/settings", home) < (int)sizeof settings_dir);
    assert(system(admin_format("mkdir -p %s", settings_dir)) == 0);
    assert(snprintf(settings_file, sizeof settings_file, "%s/default.toml", settings_dir) <
           (int)sizeof settings_file);
    write_file(settings_dir, "default.toml", "[disk]\nquota_gib = 0.000000001\n");
    assert(admin_paths_init(&paths, home, "default"));
    assert(admin_start(&paths, 0, true, NULL, true) == 1);
    assert(access(cache, F_OK) == -1 && errno == ENOENT);
    admin_paths_free(&paths);
    assert(system(admin_format("rm -rf %s", home)) == 0);
}

static void test_proxy_arguments_separate_reasoning(void) {
    char *arguments[10];
    char binary[] = "/suite/.moirai/bin/moirai-proxy";
    char socket[] = "/suite/.moirai/run/moirai.sock";
    char port[] = "8888";
    admin_proxy_arguments(arguments, binary, socket, port);
    assert(!strcmp(arguments[0], binary));
    assert(!strcmp(arguments[1], "--socket") && !strcmp(arguments[2], socket));
    assert(!strcmp(arguments[3], "--host") && !strcmp(arguments[4], "127.0.0.1"));
    assert(!strcmp(arguments[5], "--port") && !strcmp(arguments[6], port));
    assert(!strcmp(arguments[7], "--reasoning") && !strcmp(arguments[8], "field"));
    assert(arguments[9] == NULL);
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
    changed = admin_apply_tool_suspension(source, 60, false, false);
    assert(changed);
    assert(strstr(changed,
                 "\"qwen3.8-27b-q4_k_m\":{\"chat_template\":\"qwen3.8-27b\","
                 "\"pressure_suspend\":{\"client_tool_idle_seconds\":60}}"));
    assert(strstr(changed, "\"alpha\":{}"));
    free(changed);
    changed = admin_apply_tool_suspension(source, 0, true, false);
    assert(changed);
    assert(strstr(changed,
                 "\"qwen3.8-27b-q4_k_m\":{\"chat_template\":\"qwen3.8-27b\","
                 "\"pressure_suspend\":{\"client_tool_stop_on_call\":true}}"));
    free(changed);
    changed = admin_apply_tool_suspension(source, 60, true, false);
    assert(changed);
    assert(strstr(changed, "\"client_tool_idle_seconds\":60,\"client_tool_stop_on_call\":true"));
    assert(strstr(changed, "\"alpha\":{}"));
    free(changed);
    changed = admin_apply_tool_suspension(source, 0, false, true);
    assert(changed);
    assert(strstr(changed,
                 "\"qwen3.8-27b-q4_k_m\":{\"chat_template\":\"qwen3.8-27b\","
                 "\"pressure_suspend\":{\"client_tool_stop_on_every_turn\":true}}"));
    free(changed);
    changed = admin_apply_tool_suspension(source, 60, true, true);
    assert(changed);
    assert(strstr(changed, "\"client_tool_idle_seconds\":60,\"client_tool_stop_on_call\":true,"
                           "\"client_tool_stop_on_every_turn\":true"));
    assert(strstr(changed, "\"alpha\":{}"));
    free(changed);

    char directory[] = "/tmp/ananke-model-XXXXXX";
    char path[PATH_MAX];
    char *socket = NULL, *model = NULL;
    assert(mkdtemp(directory));
    write_file(directory, "gateway.json",
               "{\"socket\":\"/tmp/running.sock\","
               "\"default_model\":\"granite-4.2-30b-512k-q4_k_m\"}");
    assert(snprintf(path, sizeof path, "%s/gateway.json", directory) < (int)sizeof path);
    assert(admin_gateway_config(path, &socket, &model));
    assert(socket && !strcmp(socket, "/tmp/running.sock"));
    assert(model && !strcmp(model, "granite-4.2-30b-512k-q4_k_m"));
    free(socket);
    free(model);
    assert(unlink(path) == 0 && rmdir(directory) == 0);

    char engine_home[] = "/tmp/ananke-engine-XXXXXX";
    char session_root[PATH_MAX], session_path[PATH_MAX], metadata_path[PATH_MAX], command[256];
    char *engine_model = NULL, *engine_precision = NULL;
    AdminPaths engine_paths = {.moirae = engine_home};
    unsigned char metadata[296] = {0};
    assert(mkdtemp(engine_home));
    assert(snprintf(session_root, sizeof session_root,
                    "%s/session", engine_home) < (int)sizeof session_root);
    assert(snprintf(session_path, sizeof session_path,
                    "%s/session/0123456789ABCDEF", engine_home) < (int)sizeof session_path);
    assert(mkdir(session_root, 0700) == 0 && mkdir(session_path, 0700) == 0);
    memcpy(metadata, "MOIRAE01", 8);
    uint32_t version = 4, metadata_size = sizeof metadata;
    memcpy(metadata + 8, &version, sizeof version);
    memcpy(metadata + 12, &metadata_size, sizeof metadata_size);
    snprintf((char *)metadata + 200, 64, "qwen3.8-27b");
    snprintf((char *)metadata + 264, 32, "q4_k_m");
    assert(snprintf(metadata_path, sizeof metadata_path,
                    "%s/context.meta", session_path) < (int)sizeof metadata_path);
    int metadata_fd = open(metadata_path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    assert(metadata_fd >= 0);
    assert(write(metadata_fd, &metadata, sizeof metadata) == (ssize_t)sizeof metadata);
    assert(close(metadata_fd) == 0);
    assert(snprintf(command, sizeof command,
                    "qwen3_5_backend --session-id 0123456789ABCDEF") < (int)sizeof command);
    assert(admin_engine_model(&engine_paths, command, &engine_model, &engine_precision));
    assert(!strcmp(engine_model, "qwen3.8-27b"));
    assert(!strcmp(engine_precision, "q4_k_m"));
    free(engine_model);
    free(engine_precision);
    assert(unlink(metadata_path) == 0);
    assert(rmdir(session_path) == 0);
    assert(rmdir(session_root) == 0);
    assert(rmdir(engine_home) == 0);
}

static void test_command_socket_parsing(void) {
    const char *configured =
        "/h/.moirai/bin/moirai --config /h/.ananke/gateway/default.json --socket /h/sock";
    assert(strcmp(admin_option(configured, "--config"), "/h/.ananke/gateway/default.json") == 0);
    assert(strcmp(admin_option(configured, "--socket"), "/h/sock") == 0);
    assert(admin_program_is(configured, "moirai"));
    assert(!admin_program_is(configured, "moirai-proxy"));
    assert(admin_program_is("/h/.moirai/bin/moirai-proxy --port 9000", "moirai-proxy"));
    assert(!strcmp(admin_process_kind("er-state-worker __moirai-state"), "worker"));
    assert(!strcmp(admin_process_kind("er-native-client __moirai-client /s"), "worker"));
    assert(!strcmp(admin_process_kind("er-proxy-client __moirai-proxy-client /s.ipc"), "worker"));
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
        settings.kv_limit = 123456789;
        settings.clock_on = true;
        pid_t child = admin_spawn("/usr/bin/env", arguments, descriptor, &paths, &settings, false);
        assert(child > 0);
        assert(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
        close(descriptor);
        char *output = admin_read_file(path, 1024 * 1024);
        assert(output && strstr(output, "ANANKE_CHAT_TEMPLATES=/custom/chat_templates.json\n"));
        assert(!strstr(output, "MOIRAI_BUILTIN_MCP=reflection"));
        assert(strstr(output, "MOIRAE_KV_CACHE_LIMIT_BYTES=123456789\n"));
        assert(managed ? strstr(output, "MOIRAI_BUILTIN_MCP=clock\n") != NULL :
                         strstr(output, "MOIRAI_BUILTIN_MCP=") == NULL);
        free(output);
        assert(unlink(path) == 0);
    }
#ifdef __APPLE__
    assert(!system("rm -rf build/test-admin-proteus && "
                   "mkdir -p build/test-admin-proteus/.moirai/lib && "
                   "ln -s /usr/lib/libffi-trampolines.dylib "
                   "build/test-admin-proteus/.moirai/lib/libproteus-cr3.dylib"));
    {
        char path[] = "build/test-admin-proteus-env-XXXXXX";
        int descriptor = mkstemp(path), status;
        char *const probe_arguments[] = {(char *)test_program, "--env-probe", NULL};
        assert(descriptor >= 0);
        paths.moirae = "build/test-admin-proteus/.moirae";
        paths.moirai = "build/test-admin-proteus/.moirai";
        settings.proteus = true;
        pid_t child = admin_spawn(test_program, probe_arguments, descriptor, &paths, &settings, true);
        assert(child > 0);
        assert(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
        close(descriptor);
        char *output = admin_read_file(path, 1024 * 1024);
        assert(output && !strcmp(output,
            "build/test-admin-proteus/.moirai/lib/libproteus-cr3.dylib\n"));
        free(output);
        assert(unlink(path) == 0);
    }
    assert(!system("rm -rf build/test-admin-proteus"));
#endif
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
        "[memory]\nidle_suspend_seconds = 90\nstop_on_tool_call = true\nstop_on_every_turn = true\n"
        "[proxy]\nport = 0\n"
        "[gateway]\nallocator = \"proteus\"\n";
    assert(!system("rm -rf build/test-admin-state && mkdir -p build/test-admin-state/settings"));
    paths.suite_home = admin_strdup("/suite");
    paths.moirae = admin_strdup("/suite/.moirae");
    paths.moirai = admin_strdup("/suite/.moirai");
    paths.ananke = admin_strdup("build/test-admin-state");
    paths.name = admin_strdup("default");
    assert(admin_settings_load(&paths, &settings));
    assert(settings.idle == 0 && settings.proxy_port == 8888 && !settings.proteus);
    path = admin_format("%s/settings/default.toml", paths.ananke);
    assert(admin_settings_write_section(
        &paths, "proxy", "port = 9999"));
    char *created = admin_read_file(path, 1024 * 1024);
    assert(created && !strcmp(
        created, "[proxy]\nport = 9999\n"));
    free(created);
    assert(unlink(path) == 0);
    descriptor = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    assert(descriptor >= 0);
    assert(write(descriptor, text, strlen(text)) == (ssize_t)strlen(text));
    close(descriptor);
    assert(admin_settings_load(&paths, &settings));
    assert(settings.managed && settings.clock_on && !settings.reflection_on);
    assert(settings.tool_calls && settings.idle == 90 && settings.stop_on_tool_call &&
           settings.stop_on_every_turn && settings.proxy_port == 0 && settings.proteus);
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

static void test_force_kill_uses_a_detached_process_group(void) {
    int ready[2], child_fd[2];
    assert(pipe(ready) == 0 && pipe(child_fd) == 0);
    pid_t root = fork();
    assert(root >= 0);
    if (root == 0) {
        close(ready[0]);
        close(child_fd[0]);
        assert(setpgid(0, 0) == 0);
        assert(write(ready[1], "r", 1) == 1);
        close(ready[1]);
        pid_t child = fork();
        assert(child >= 0);
        if (child == 0) {
            close(child_fd[1]);
            for (;;) pause();
        }
        assert(write(child_fd[1], &child, sizeof child) == (ssize_t)sizeof child);
        close(child_fd[1]);
        for (;;) pause();
    }
    close(ready[1]);
    close(child_fd[1]);
    char marker;
    pid_t child;
    assert(read(ready[0], &marker, 1) == 1 && marker == 'r');
    assert(read(child_fd[0], &child, sizeof child) == (ssize_t)sizeof child);
    close(ready[0]);
    close(child_fd[0]);
    assert(getpgid(root) == root);
    assert(admin_force_kill(root) == 0);
    int status;
    assert(waitpid(root, &status, 0) == root);
    for (int attempt = 0; attempt < 100; ++attempt) {
        if (kill(child, 0) < 0 && errno == ESRCH) break;
        usleep(50000);
        assert(attempt != 99);
    }
}

static void test_top_level_weights_count_toward_their_family(void) {
    char root[] = "/tmp/ananke-weights-XXXXXX";
    char minilm[PATH_MAX], rwkv[PATH_MAX], weights[PATH_MAX];
    char buffer[512];
    AdminBuffer output = {0};
    assert(mkdtemp(root));
    assert(snprintf(minilm, sizeof minilm, "%s/bin/minilm", root) < (int)sizeof minilm);
    assert(snprintf(rwkv, sizeof rwkv, "%s/bin/rwkv7", root) < (int)sizeof rwkv);
    assert(snprintf(weights, sizeof weights, "%s/weights", root) < (int)sizeof weights);
    assert(system(admin_format("mkdir -p %s %s %s", minilm, rwkv, weights)) == 0);
    write_file(minilm, "minilm", "x");
    assert(chmod(admin_format("%s/minilm", minilm), 0755) >= 0);
    write_file(minilm, "minilm.metallib", "k");
    write_file(rwkv, "rwkv7_backend", "x");
    assert(chmod(admin_format("%s/rwkv7_backend", rwkv), 0755) >= 0);
    memset(buffer, 'w', sizeof buffer);
    buffer[sizeof buffer - 1] = '\0';
    write_file(weights, "all-MiniLM-L6-v2.aot", buffer);            /* 511 bytes */
    write_file(weights, "rwkv7-1.5b-20260805-fp16.aot", buffer);    /* 511 bytes */
    write_file(weights, "unmapped.aot", buffer);                    /* belongs to no family */
    assert(admin_models_json(&output, root) == 0);
    assert(output.text);
    assert(strstr(output.text, "\"name\":\"minilm\""));
    assert(strstr(output.text, "\"aot\":1,\"aot_bytes\":511"));
    assert(strstr(output.text, "\"name\":\"rwkv7\""));
    assert(!strstr(output.text, "unmapped"));
    admin_buffer_free(&output);
    assert(system(admin_format("rm -rf %s", root)) == 0);
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--env-probe")) {
        const char *value = getenv("DYLD_INSERT_LIBRARIES");
        puts(value ? value : "");
        return 0;
    }
    test_program = argc ? argv[0] : "./build/test_admin";
    test_numbers_and_names();
    test_native_prompt();
    test_native_sandbox_registration();
    test_native_disk_collection();
    test_start_collects_quota_before_gateway_validation();
    test_proxy_arguments_separate_reasoning();
    test_json_and_configuration();
    test_top_level_weights_count_toward_their_family();
    test_command_socket_parsing();
    test_spawn_preserves_template_and_mcp_settings();
    test_settings_defaults_and_overrides();
    test_process_and_status_shapes();
    test_force_kill_uses_a_detached_process_group();
    return 0;
}
