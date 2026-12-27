import fcntl
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from dashboard import api, cli, registry, sessions, settings  # noqa: E402
from test_dashboard import HomeCase, make_installation  # noqa: E402

ID = "00000000000000AB"


def conversation(moirai_root, session_id=ID, messages=None, **fields):
    """Writes a conversation record the way the gateways do (a private directory and files)."""
    directory = Path(moirai_root) / "session" / session_id
    directory.mkdir(parents=True, mode=0o700, exist_ok=True)
    os.chmod(Path(moirai_root) / "session", 0o700)
    os.chmod(directory, 0o700)
    data = {"version": 1, "id": session_id, "title": None, "complete": True, "pending": False,
            "pending_user": None, "replayable": True, "status": "clean", "links": [
                {"id": "00000000000000CD", "identity": {"model": "m", "config_hash": "0" * 64, "engine_root": "/x"},
                 "revision": 4, "digest": "a" * 64}],
            "messages": messages if messages is not None else [
                {"role": "system", "content": "Old prompt."}, {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello", "controls": ["think"], "segments": []},
                {"role": "user", "content": "again"}]}
    data.update(fields)
    path = directory / "conversation.json"
    path.write_text(json.dumps(data))
    os.chmod(path, 0o600)
    return path


class SettingsTest(HomeCase):
    def test_native_admin_mutates_the_same_settings(self):
        home = self.root
        moirai = home / ".moirai"
        (moirai / "bin").mkdir(parents=True)
        for server in ("clock", "timers", "reflection"):
            program = moirai / "bin" / ("moirai-" + server)
            program.write_text("#!/bin/sh\n")
            program.chmod(0o755)
        proteus = settings.proteus_path(moirai)
        proteus.parent.mkdir(parents=True)
        proteus.write_bytes(b"proteus placeholder")
        admin = Path(__file__).resolve().parents[1] / "build" / "ananke-admin"
        settings.toml_path("default").parent.mkdir(parents=True, exist_ok=True)
        settings.toml_path("default").write_text("[custom]\nvalue = 7\n")
        environment = dict(os.environ, ANANKE_HOME=str(home / "home"),
                           MOIRAE_PATH=str(home / ".moirae"), MOIRAI_PATH=str(moirai),
                           MYTH_OF_ER_HOME=str(home))

        def run(*arguments):
            subprocess.run([str(admin), *arguments], env=environment, capture_output=True,
                           text=True, check=True)

        run("proxy", "default", "9001")
        run("idle-suspend", "default", "300")
        run("stop-on-tool-call", "default", "on")
        run("display", "default", "on")
        run("disk", "default", "--quota", "2.5")
        run("mcp", "default", "on", "clock", "timers")
        run("mcp", "default", "off", "timers")
        run("allocator", "default", "proteus")
        state = settings.load("default")
        self.assertEqual(state["proxy"]["port"], 9001)
        self.assertEqual(state["memory"]["idle_suspend_seconds"], 300)
        self.assertTrue(state["memory"]["stop_on_tool_call"])
        self.assertTrue(state["display"]["tool_calls"])
        self.assertEqual(state["disk"]["quota_gib"], 2.5)
        self.assertTrue(state["managed"])
        self.assertTrue(state["builtin_mcp"]["clock"])
        self.assertFalse(state["builtin_mcp"]["timers"])
        self.assertEqual(state["gateway"]["allocator"], "proteus")
        self.assertIn("[custom]\nvalue = 7", settings.toml_path("default").read_text())
        self.assertEqual(oct(settings.toml_path("default").stat().st_mode & 0o777), "0o600")

    def test_native_prompt_backend_is_shared_and_preserves_fallback(self):
        admin = Path(__file__).resolve().parents[1] / "build" / "ananke-admin"
        with mock.patch.object(api.tools, "native_admin", return_value=str(admin)):
            with mock.patch.object(settings, "set_prompt", side_effect=AssertionError("unexpected Python fallback")):
                self.assertTrue(api.set_default_prompt("default", "한국어\n"))
                self.assertEqual(settings.get_prompt("default"), "한국어\n")
                self.assertFalse(api.set_default_prompt("default", " \t"))
            self.assertTrue(api.set_default_prompt("default", "x\0y"))
            self.assertEqual(settings.get_prompt("default"), "x\0y")
        with mock.patch.object(api.tools, "native_admin", return_value=None):
            self.assertTrue(api.set_default_prompt("default", "fallback"))
            self.assertEqual(settings.get_prompt("default"), "fallback")

    def test_native_prompt_cli_preserves_input_and_reports_errors(self):
        admin = Path(__file__).resolve().parents[1] / "build" / "ananke-admin"
        def call(*args, data=None):
            return subprocess.run([str(admin), "prompt", "default", *args], input=data,
                                  text=True, capture_output=True, timeout=15)
        result = call("set", data="one\nsecond\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(settings.get_prompt("default"), "one\nsecond\n")
        self.assertEqual(call("get").stdout, "one\nsecond\n")
        source = self.root / "prompt.txt"
        source.write_text("from file\n", encoding="utf-8")
        self.assertEqual(call("set", "--file", str(source)).returncode, 0)
        self.assertEqual(settings.get_prompt("default"), "from file\n")
        result = call("set", data="x" * (settings.MAX_PROMPT_BYTES + 1))
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(settings.get_prompt("default"), "from file\n")
        self.assertEqual(call("clear").stdout, "system prompt cleared\n")

    def test_prompt_round_trip_and_limits(self):
        self.assertFalse(settings.has_prompt("default"))
        self.assertTrue(settings.set_prompt("default", "Be brief.\nAnswer in French.\n"))
        self.assertEqual(settings.get_prompt("default"), "Be brief.\nAnswer in French.\n")
        mode = stat.S_IMODE(os.stat(settings.prompt_path("default")).st_mode)
        self.assertEqual(mode & 0o077, 0)
        self.assertFalse(settings.set_prompt("default", " \n\t"))        # blank removes it
        self.assertFalse(settings.prompt_path("default").exists())
        self.assertFalse(settings.set_prompt("default", ""))           # and removing nothing is fine
        settings.set_prompt("default", "x" * settings.MAX_PROMPT_BYTES)
        with self.assertRaisesRegex(settings.SettingsError, "at most"):
            settings.set_prompt("default", "x" * (settings.MAX_PROMPT_BYTES + 1))
        with self.assertRaisesRegex(settings.SettingsError, "Unicode"):
            settings.set_prompt("default", "bad \ud800")
        with self.assertRaises(registry.RegistryError):
            settings.prompt_path("../escape")

    def test_idle_suspend_is_validated_saved_and_applied_to_qwen_models_only(self):
        self.assertEqual(settings.load("default")["memory"]["idle_suspend_seconds"], settings.DEFAULT_IDLE_SUSPEND,
                         "off until it is explicitly enabled")
        for bad in (-1, 1.5, "60", True, settings.MAX_IDLE_SUSPEND + 1):
            with self.assertRaises(settings.SettingsError):
                settings.set_idle_suspend("default", bad)
        config = {"models": {"qwen3.8-27b-q4_k_m": {"chat_template": "qwen3.8-27b"},
                             "granite": {"chat_template": "granite-4.0-h-small"},
                             "own": {"chat_template": "qwen3.5-27b", "pressure_suspend": {"min_tool_seconds": 20}}}}
        default = settings.apply_to_config("default", json.loads(json.dumps(config)))
        self.assertNotIn("pressure_suspend", default["models"]["qwen3.8-27b-q4_k_m"])
        self.assertNotIn("pressure_suspend", default["models"]["granite"])
        self.assertEqual(settings.set_idle_suspend("default", 120), 120)
        applied = settings.apply_to_config("default", json.loads(json.dumps(config)))
        self.assertEqual(applied["models"]["qwen3.8-27b-q4_k_m"]["pressure_suspend"], {"client_tool_idle_seconds": 120})
        self.assertNotIn("pressure_suspend", applied["models"]["granite"])    # that would switch its tool suspend on
        self.assertEqual(applied["models"]["own"]["pressure_suspend"],
                         {"min_tool_seconds": 20, "client_tool_idle_seconds": 120})    # what the model has is kept
        self.assertEqual(settings.set_idle_suspend("default", 0), 0)
        self.assertEqual(settings.apply_to_config("default", json.loads(json.dumps(config))), config)    # off: untouched
        self.assertEqual(settings.load("default")["memory"]["idle_suspend_seconds"], 0, "0 stays off, it is not unset")

    def test_stop_on_tool_call_is_saved_and_applies_with_other_pressure_settings(self):
        self.assertFalse(settings.load("default")["memory"]["stop_on_tool_call"])
        for bad in (None, 0, 1, "on"):
            with self.assertRaises(settings.SettingsError):
                settings.set_stop_on_tool_call("default", bad)
        settings.set_idle_suspend("default", 120)
        self.assertTrue(settings.set_stop_on_tool_call("default", True))
        config = {"models": {
            "qwen": {"chat_template": "qwen3.8-27b"},
            "other": {"chat_template": "granite-4.0-h-small"},
        }}
        applied = settings.apply_to_config("default", config)
        self.assertEqual(applied["models"]["qwen"]["pressure_suspend"], {
            "client_tool_idle_seconds": 120, "client_tool_stop_on_call": True})
        self.assertNotIn("pressure_suspend", applied["models"]["other"])
        settings.set_idle_suspend("default", 0)
        applied = settings.apply_to_config("default", {"models": {
            "qwen": {"chat_template": "qwen3.8-27b"}}})
        self.assertEqual(applied["models"]["qwen"]["pressure_suspend"],
                         {"client_tool_stop_on_call": True})
        self.assertTrue(settings.load("default")["memory"]["stop_on_tool_call"],
                        "turning idle suspend off preserves the independent option")
        self.assertFalse(settings.set_stop_on_tool_call("default", False))
        self.assertFalse(settings.load("default")["memory"]["stop_on_tool_call"])

    def test_stop_on_every_turn_is_saved_and_applies_with_other_pressure_settings(self):
        self.assertFalse(settings.load("default")["memory"]["stop_on_every_turn"])
        for bad in (None, 0, 1, "on"):
            with self.assertRaises(settings.SettingsError):
                settings.set_stop_on_every_turn("default", bad)
        settings.set_idle_suspend("default", 120)
        settings.set_stop_on_tool_call("default", True)
        self.assertTrue(settings.set_stop_on_every_turn("default", True))
        config = {"models": {
            "qwen": {"chat_template": "qwen3.8-27b"},
            "other": {"chat_template": "granite-4.0-h-small"},
        }}
        applied = settings.apply_to_config("default", config)
        self.assertEqual(applied["models"]["qwen"]["pressure_suspend"], {
            "client_tool_idle_seconds": 120, "client_tool_stop_on_call": True,
            "client_tool_stop_on_every_turn": True})
        self.assertNotIn("pressure_suspend", applied["models"]["other"])
        settings.set_idle_suspend("default", 0)
        settings.set_stop_on_tool_call("default", False)
        applied = settings.apply_to_config("default", {"models": {
            "qwen": {"chat_template": "qwen3.8-27b"}}})
        self.assertEqual(applied["models"]["qwen"]["pressure_suspend"],
                         {"client_tool_stop_on_every_turn": True})
        self.assertTrue(settings.load("default")["memory"]["stop_on_every_turn"],
                        "turning the other options off preserves the independent option")
        self.assertFalse(settings.set_stop_on_every_turn("default", False))
        self.assertFalse(settings.load("default")["memory"]["stop_on_every_turn"])

    def test_environment_follows_what_was_saved(self):
        moirae, moirai = Path("/m1"), Path("/m2")
        catalog = settings.environment("default", moirae, moirai).pop("ANANKE_CHAT_TEMPLATES")    # where a checkout keeps it
        self.assertEqual(Path(catalog), Path(__file__).resolve().parents[1] / "chat_templates.json")
        with mock.patch.dict(os.environ, {"ANANKE_CHAT_TEMPLATES": "/elsewhere.json"}):    # the user's own choice stays
            self.assertEqual(settings.environment("default", moirae, moirai), {"MOIRAE_PATH": "/m1", "MOIRAI_PATH": "/m2"})
        settings.set_prompt("default", "Hi")
        settings.set_builtin("default", {"reflection": True, "clock": True})
        environment = settings.environment("default", moirae, moirai)
        self.assertEqual(environment["MOIRAI_BUILTIN_MCP"], "clock,reflection")
        self.assertEqual(Path(environment["MOIRAI_DEFAULT_SYSTEM_FILE"]), settings.prompt_path("default"))
        settings.set_builtin("default", {"reflection": False, "clock": False})
        self.assertEqual(settings.environment("default", moirae, moirai)["MOIRAI_BUILTIN_MCP"], "")

    def test_allocator_selection_is_saved_and_preload_is_scoped(self):
        moirae, moirai = Path("/m1"), self.root / ".moirai"
        library = settings.proteus_path(moirai)
        self.assertEqual(settings.load("default")["gateway"]["allocator"], settings.DEFAULT_ALLOCATOR)
        with self.assertRaisesRegex(settings.SettingsError, "Proteus is not installed"):
            settings.set_allocator("default", "proteus", moirai)
        library.parent.mkdir(parents=True, exist_ok=True)
        library.write_bytes(b"not loaded in this unit test")
        self.assertEqual(settings.set_allocator("default", "proteus", moirai), "proteus")
        with mock.patch.dict(os.environ, {settings.preload_variable(): ""}):
            environment = settings.environment("default", moirae, moirai)
        variable = settings.preload_variable()
        self.assertEqual(environment[variable], str(library))
        self.assertTrue(settings.proteus_library(moirai))
        environment[variable] += ":/existing-library"
        self.assertEqual(settings.proxy_environment(moirai, environment)[variable], "/existing-library")
        self.assertNotIn(variable, settings.proxy_environment(moirai, {variable: str(library)}))
        settings.set_allocator("default", "system", moirai)
        self.assertNotIn(variable, settings.environment("default", moirae, moirai))
        with self.assertRaisesRegex(settings.SettingsError, "system or proteus"):
            settings.set_allocator("default", "jemalloc", moirai)

    def test_turning_on_needs_the_program(self):
        moirae, moirai = make_installation(self.root / "tree")
        with self.assertRaisesRegex(settings.SettingsError, "moirai-clock is not installed"):
            settings.set_builtin("default", {"clock": True}, moirai)
        self.assertFalse(settings.load("default")["managed"])
        program = moirai / "bin" / "moirai-clock"
        program.write_text("#!/bin/sh\n")
        program.chmod(0o755)
        self.assertEqual(settings.installed(moirai), {"clock": True, "timers": False, "reflection": False})
        self.assertTrue(settings.set_builtin("default", {"clock": True}, moirai)["clock"])
        settings.set_builtin("default", {"timers": True}, moirai, force=True)
        with self.assertRaisesRegex(settings.SettingsError, "unknown"):
            settings.set_builtin("default", {"weather": True})

    def test_a_clone_starts_with_the_defaults_settings(self):
        settings.set_prompt("default", "Shared prompt")
        settings.set_builtin("default", {"clock": True})
        settings.copy("default", "box")
        self.assertEqual(settings.get_prompt("box"), "Shared prompt")
        self.assertTrue(settings.load("box")["builtin_mcp"]["clock"])
        settings.set_prompt("box", "Own prompt")
        self.assertEqual(settings.get_prompt("default"), "Shared prompt")

    def test_the_registry_does_not_mistake_settings_for_sandboxes(self):
        settings.set_builtin("default", {"clock": True})
        settings.set_prompt("default", "x")
        self.assertEqual(registry.sandboxes(), [])


class SessionsTest(HomeCase):
    def test_native_conversation_parity_and_prompt_edit(self):
        picture = "\ue002" + "a" + "a" * 31 + "\ue003"
        path = conversation(self.moirai, messages=[
            {"role": "system", "content": "한글 " * 50},
            {"role": "user", "content": "hello " + picture + " world"},
            {"role": "assistant", "content": "answer"}])
        second = conversation(self.moirai, "00000000000000AC", status="open")
        admin = Path(__file__).resolve().parents[1] / "build" / "ananke-admin"
        environment = dict(os.environ, MYTH_OF_ER_HOME=str(self.root),
                           ANANKE_HOME=str(self.root / "home"),
                           MOIRAE_PATH=str(self.moirae), MOIRAI_PATH=str(self.moirai))
        listed = subprocess.run([admin, "sessions", "default", "--json", "--limit", "10"],
                                env=environment, capture_output=True, text=True, check=True)
        native = {item["id"]: item for item in json.loads(listed.stdout)}
        python = {item["id"]: item for item in sessions.conversations(self.moirai, 10)}
        self.assertEqual(native, python)
        read = subprocess.run([admin, "session-prompt", "default", ID, "get"],
                              env=environment, capture_output=True, text=True, check=True)
        self.assertEqual(read.stdout, "한글 " * 50)
        changed = subprocess.run([admin, "session-prompt", "default", ID, "set", "--text", "New \"prompt\""],
                                 env=environment, capture_output=True, text=True, check=True)
        self.assertIn("changed", changed.stdout)
        data = json.loads(path.read_text())
        self.assertEqual(data["messages"][0], {"role": "system", "content": 'New "prompt"'})
        self.assertTrue(all(link["revision"] is None and link["digest"] is None
                            for link in data["links"]))
        cleared = subprocess.run([admin, "session-prompt", "default", ID, "clear"],
                                  env=environment, capture_output=True, text=True, check=True)
        self.assertIn("changed", cleared.stdout)
        self.assertNotEqual(json.loads(path.read_text())["messages"][0].get("role"), "system")
        refused = subprocess.run([admin, "session-prompt", "default", "00000000000000AC",
                                  "set", "--text", "No"], env=environment,
                                 capture_output=True, text=True)
        self.assertNotEqual(refused.returncode, 0)
        self.assertEqual(json.loads(second.read_text())["messages"][0]["content"], "Old prompt.")

        lock = os.open(path.parent / "conversation.lock", os.O_RDWR | os.O_CREAT, 0o600)
        self.addCleanup(os.close, lock)
        fcntl.flock(lock, fcntl.LOCK_EX)
        busy = subprocess.run([admin, "session-prompt", "default", ID, "set", "--text", "Blocked"],
                              env=environment, capture_output=True, text=True)
        self.assertNotEqual(busy.returncode, 0)
        self.assertIn("open", busy.stderr)
        fcntl.flock(lock, fcntl.LOCK_UN)
        nul = self.root / "prompt-nul"
        nul.write_bytes(b"before\0after")
        invalid = subprocess.run([admin, "session-prompt", "default", ID, "set", "--file", nul],
                                 env=environment, capture_output=True, text=True)
        self.assertNotEqual(invalid.returncode, 0)
        self.assertIn("NUL", invalid.stderr)

    def setUp(self):
        super().setUp()
        self.moirae = self.root / "moirae"
        self.moirai = self.root / "moirai"

    def test_listing_says_what_can_be_edited(self):
        conversation(self.moirai)
        conversation(self.moirai, "00000000000000AC", status="active")
        conversation(self.moirai, "00000000000000AD", messages=[
            {"role": "user", "content": "q"}, {"role": "assistant", "content": "a", "controls": ["<tool_call>"],
                                               "tool_events": [{"name": "n", "arguments": {}, "result": {}}]}])
        conversation(self.moirai, "00000000000000AE", replayable=False)
        found = {c["id"]: c for c in sessions.conversations(self.moirai)}
        self.assertEqual(len(found), 4)
        self.assertTrue(found[ID]["editable"])
        self.assertEqual((found[ID]["system"], found[ID]["model"], found[ID]["messages"]), ("Old prompt.", "m", 4))
        self.assertEqual(found[ID]["title"], "hi")
        self.assertIn("not closed", found["00000000000000AC"]["reason"])
        self.assertIn("tool calls", found["00000000000000AD"]["reason"])
        self.assertIn("replayed", found["00000000000000AE"]["reason"])
        self.assertEqual(len(sessions.conversations(self.moirai, limit=2)), 2)

    def test_a_title_shows_a_picture_as_a_word_and_no_unprintable_character(self):
        picture, video = "\ue002" + "a" * 32 + "\ue003", "\ue002v" + "1" * 31 + "\ue003"
        for content, title in ((picture + "What moves?\n\x00", "[picture] What moves?"),
                               (video + " And now" + "\u200b", "[video] And now"),
                               ("a  b\n\tc", "a b c")):
            conversation(self.moirai, messages=[{"role": "user", "content": content}])
            self.assertEqual(sessions.conversations(self.moirai)[0]["title"], title)

    def test_an_open_conversation_is_reported_and_refused(self):
        path = conversation(self.moirai)
        lock = os.open(path.parent / "conversation.lock", os.O_RDWR | os.O_CREAT, 0o600)
        self.addCleanup(os.close, lock)
        fcntl.flock(lock, fcntl.LOCK_EX)
        listed = sessions.conversations(self.moirai)[0]
        self.assertTrue(listed["active"])
        self.assertFalse(listed["editable"])
        with self.assertRaisesRegex(sessions.SessionError, "has the conversation open"):
            sessions.set_system(self.moirai, ID, "New")
        self.assertEqual(json.loads(path.read_text())["messages"][0]["content"], "Old prompt.")

    def test_edit_replaces_inserts_and_removes_the_system_message(self):
        path = conversation(self.moirai)
        self.assertTrue(sessions.set_system(self.moirai, ID, "New prompt.\nSecond line."))
        data = json.loads(path.read_text())
        self.assertEqual(data["messages"][0], {"role": "system", "content": "New prompt.\nSecond line."})
        self.assertEqual([m["role"] for m in data["messages"]], ["system", "user", "assistant", "user"])
        self.assertEqual(data["links"][0]["revision"], None)    # no engine session that saw the old prompt resumes
        self.assertEqual(data["links"][0]["digest"], None)
        self.assertEqual(stat.S_IMODE(os.stat(path).st_mode) & 0o077, 0)
        self.assertFalse(sessions.set_system(self.moirai, ID, "New prompt.\nSecond line."))   # nothing changes
        self.assertTrue(sessions.set_system(self.moirai, ID, "  "))
        self.assertEqual([m["role"] for m in json.loads(path.read_text())["messages"]], ["user", "assistant", "user"])
        self.assertFalse(sessions.set_system(self.moirai, ID, ""))
        self.assertTrue(sessions.set_system(self.moirai, ID, "Inserted."))
        self.assertEqual(json.loads(path.read_text())["messages"][0]["content"], "Inserted.")
        self.assertEqual(sessions.get_system(self.moirai, ID), "Inserted.")

    def test_refusals_leave_the_record_alone(self):
        path = conversation(self.moirai, status="active")
        before = path.read_text()
        with self.assertRaisesRegex(sessions.SessionError, "not closed"):
            sessions.set_system(self.moirai, ID, "New")
        self.assertEqual(path.read_text(), before)
        with self.assertRaisesRegex(sessions.SessionError, "16 hexadecimal"):
            sessions.set_system(self.moirai, "../x", "New")
        with self.assertRaisesRegex(sessions.SessionError, "no conversation"):
            sessions.set_system(self.moirai, "00000000000000FF", "New")
        with self.assertRaisesRegex(Exception, "at most"):
            sessions.set_system(self.moirai, ID, "x" * (settings.MAX_PROMPT_BYTES + 1))

    def test_a_maintenance_run_blocks_an_edit(self):
        conversation(self.moirai)
        lock = os.open(self.moirai / "session" / ".maintenance.lock", os.O_RDWR | os.O_CREAT, 0o600)
        self.addCleanup(os.close, lock)
        fcntl.flock(lock, fcntl.LOCK_EX)
        with self.assertRaisesRegex(sessions.SessionError, "session store"):
            sessions.set_system(self.moirai, ID, "New")


class ApiSettingsTest(HomeCase):
    def test_view_environment_and_sandbox_rules(self):
        home = self.root / "home"
        home.mkdir()
        moirae, moirai = make_installation(self.root / "staging", ("m",))
        moirae.rename(home / ".moirae")
        moirai.rename(home / ".moirai")
        make_installation(self.root / "box", ("m",))
        registry.attach(self.root / "box", "box")
        api.set_default_prompt("default", "Default prompt", home)
        view = api.settings_view("default", home)
        self.assertEqual(view["prompt"], "Default prompt")
        self.assertEqual(view["environment"]["MOIRAE_PATH"], str(home / ".moirae"))
        self.assertFalse(view["builtin_mcp"]["clock"]["installed"])
        self.assertEqual(view["allocator"], "system")
        self.assertFalse(view["proteus_available"])
        with self.assertRaisesRegex(settings.SettingsError, "not installed"):
            api.set_builtin_mcp("default", {"clock": True}, home=home)
        environment = api.gateway_environment("box", home)
        self.assertEqual(environment["MOIRAI_PATH"], str(self.root / "box" / "moirai"))
        self.assertNotIn("MOIRAI_DEFAULT_SYSTEM_FILE", environment)
        api.clone_default("copy", self.root / "copy", home=home)
        self.assertEqual(api.settings_view("copy", home)["prompt"], "Default prompt")
        registry.detach("box")
        with self.assertRaisesRegex(registry.RegistryError, "detached"):
            api.gateway_environment("box", home)
        with self.assertRaisesRegex(registry.RegistryError, "no sandbox"):
            api.settings_view("nope", home)
        summary = {e["name"]: e["settings"] for e in api.snapshot(home, with_processes=False)["installations"]}
        self.assertTrue(summary["default"]["prompt"])
        self.assertTrue(summary["copy"]["prompt"])
        self.assertFalse(summary["box"]["prompt"])

    def test_run_executes_in_the_installations_environment(self):
        moirae, moirai = make_installation(self.root / "box")
        registry.attach(self.root / "box", "box")
        settings.set_prompt("box", "Hello")
        with mock.patch.object(api.os, "execvpe") as execute:
            api.run_gateway("box", ["moirai", "--port", "1"])
        command, arguments, environment = execute.call_args.args
        self.assertEqual((command, arguments), ("moirai", ["moirai", "--port", "1"]))
        self.assertEqual(environment["MOIRAE_PATH"], str(moirae))
        self.assertEqual(environment["MOIRAI_DEFAULT_SYSTEM_FILE"], str(settings.prompt_path("box")))
        with self.assertRaisesRegex(registry.RegistryError, "no command"):
            api.run_gateway("box", [])


class CliSettingsTest(HomeCase):
    def run_cli(self, *args, stdin=None):
        with mock.patch("builtins.print") as printer, mock.patch("sys.stdout") as stdout:
            if stdin is not None:
                with mock.patch("sys.stdin") as source:
                    source.read.return_value = stdin
                    source.isatty.return_value = False
                    code = cli.main(list(args))
            else:
                code = cli.main(list(args))
        written = "".join(call.args[0] for call in stdout.write.call_args_list)
        return code, [call.args[0] for call in printer.call_args_list if call.args], written

    def test_prompt_commands(self):
        self.assertEqual(self.run_cli("prompt", "default", "set", "--text", "From the command line")[0], 0)
        self.assertEqual(self.run_cli("prompt", "default", "get")[2], "From the command line")
        self.assertEqual(self.run_cli("prompt", "default", "set", stdin="Piped in\n")[0], 0)
        self.assertEqual(self.run_cli("prompt", "default", "get")[2], "Piped in\n")
        file = self.root / "prompt.txt"
        file.write_text("From a file")
        self.run_cli("prompt", "default", "set", "--file", str(file))
        self.assertEqual(self.run_cli("prompt", "default", "get")[2], "From a file")
        self.run_cli("prompt", "default", "clear")
        self.assertEqual(self.run_cli("prompt", "default", "get")[2], "")
        self.assertEqual(self.run_cli("prompt", "default", "set", "--file", str(self.root / "missing"))[0], 1)

    def test_settings_env_and_sessions_commands(self):
        make_installation(self.root / "box")
        registry.attach(self.root / "box", "box")
        conversation(self.root / "box" / "moirai")
        code, out, _ = self.run_cli("settings", "box", "--json")
        self.assertEqual(json.loads(out[0])["environment"]["MOIRAI_PATH"], str(self.root / "box" / "moirai"))
        code, out, _ = self.run_cli("env", "box")
        self.assertTrue(any(line.startswith("export MOIRAI_PATH=") for line in out))
        code, out, _ = self.run_cli("sessions", "box", "--json")
        self.assertEqual([c["id"] for c in json.loads(out[0])], [ID])
        code, out, _ = self.run_cli("session-prompt", "box", ID, "set", "--text", "Changed")
        self.assertEqual(code, 0)
        self.assertEqual(self.run_cli("session-prompt", "box", ID, "get")[2], "Changed")
        self.assertEqual(self.run_cli("session-prompt", "box", "00000000000000FF", "get")[0], 1)
        self.assertEqual(self.run_cli("mcp", "box", "on", "weather")[0], 1)

    def test_idle_suspend_command_and_view(self):
        make_installation(self.root / "box")
        registry.attach(self.root / "box", "box")
        code, out, _ = self.run_cli("idle-suspend", "box", "300")
        self.assertEqual(code, 0)
        self.assertIn("after 300 s", out[0])
        self.assertEqual(api.settings_view("box", self.root)["idle_suspend_seconds"], 300)
        self.assertEqual(settings.summary("box")["idle_suspend_seconds"], 300)
        self.assertIn("off", self.run_cli("idle-suspend", "box", "off")[1][0])
        self.assertEqual(self.run_cli("idle-suspend", "box", "-5")[0], 1)

    def test_stop_on_tool_call_command_and_view(self):
        moirae, moirai = make_installation(self.root / "box")
        registry.attach(self.root / "box", "box")
        code, out, _ = self.run_cli("stop-on-tool-call", "box", "on")
        self.assertEqual(code, 0)
        self.assertIn("on", out[0])
        self.assertTrue(api.settings_view("box", self.root)["stop_on_tool_call"])
        self.assertTrue(settings.summary("box")["stop_on_tool_call"])
        self.assertIn("off", self.run_cli("stop-on-tool-call", "box", "off")[1][0])

    def test_stop_on_every_turn_command_and_view(self):
        moirae, moirai = make_installation(self.root / "box")
        registry.attach(self.root / "box", "box")
        code, out, _ = self.run_cli("stop-on-every-turn", "box", "on")
        self.assertEqual(code, 0)
        self.assertIn("on", out[0])
        self.assertTrue(api.settings_view("box", self.root)["stop_on_every_turn"])
        self.assertTrue(settings.summary("box")["stop_on_every_turn"])
        self.assertIn("off", self.run_cli("stop-on-every-turn", "box", "off")[1][0])

    def test_allocator_command_and_view(self):
        moirae, moirai = make_installation(self.root / "box")
        registry.attach(self.root / "box", "box")
        self.assertEqual(self.run_cli("allocator", "box", "proteus")[0], 1)
        library = settings.proteus_path(moirai)
        library.parent.mkdir(parents=True, exist_ok=True)
        library.write_bytes(b"not loaded in this unit test")
        self.assertEqual(self.run_cli("allocator", "box", "proteus")[0], 0)
        view = json.loads(self.run_cli("settings", "box", "--json")[1][0])
        self.assertEqual((view["allocator"], view["proteus_available"]), ("proteus", True))
        self.assertEqual(self.run_cli("allocator", "box", "system")[0], 0)


class TuiSettingsTest(HomeCase):
    def state(self):
        from dashboard import tui
        make_installation(self.root / "box")
        registry.attach(self.root / "box", "box")
        state = tui.State(self.root)
        state.scan = api.snapshot(self.root, with_processes=False)
        state.selected = 1
        return tui, state

    def test_main_view_shows_the_settings(self):
        tui, state = self.state()
        settings.set_prompt("box", "Hello")
        settings.set_builtin("box", {"reflection": True}, force=True)
        state.scan = api.snapshot(self.root, with_processes=False)
        text = "\n".join(t for t, _ in tui.render(state, 110, 24))
        self.assertIn("system prompt: set    built-in MCP: reflection", text)
        self.assertIn("not chosen", "\n".join(t for t, _ in tui.render(self.unchosen(tui), 110, 24)))
        self.assertIn("q quit", tui.render(state, 100, 24)[-1][0])

    def unchosen(self, tui):
        state = tui.State(self.root)
        state.scan = api.snapshot(self.root, with_processes=False)
        return state

    def test_sessions_view_lists_and_explains(self):
        tui, state = self.state()
        conversation(self.root / "box" / "moirai")
        conversation(self.root / "box" / "moirai", "00000000000000AC", status="active")
        state.conversations = api.conversations("box", home=self.root)
        state.view = "sessions"
        lines = tui.render(state, 100, 24)
        self.assertEqual(len(lines), 24)
        text = "\n".join(t for t, _ in lines)
        self.assertIn("Conversations of box (2 shown)", text)
        self.assertIn("editable", text)
        self.assertIn("system prompt: Old prompt.", text)
        state.conversation = 0    # the newest, which is not closed
        self.assertIn("cannot be edited:", "\n".join(t for t, _ in tui.render(state, 100, 24)))
        self.assertTrue(all(len(t) <= 100 for t, _ in tui.render(state, 100, 24)))

    def test_the_editor_round_trip(self):
        from dashboard import tui
        script = "sh -c 'cat \"$0\" > /dev/null; printf %s \"$0\" > /dev/null; printf edited > \"$0\"'"
        with mock.patch.dict(os.environ, {"VISUAL": script}), mock.patch.object(tui.curses, "def_prog_mode"), \
                mock.patch.object(tui.curses, "endwin"), mock.patch.object(tui.curses, "reset_prog_mode"):
            self.assertEqual(tui._edit_text(mock.Mock(), "original"), "edited")
        with mock.patch.dict(os.environ, {"VISUAL": "false"}), mock.patch.object(tui.curses, "def_prog_mode"), \
                mock.patch.object(tui.curses, "endwin"), mock.patch.object(tui.curses, "reset_prog_mode"):
            with self.assertRaisesRegex(settings.SettingsError, "exited with status"):
                tui._edit_text(mock.Mock(), "original")

    def test_editing_a_conversation_from_the_list(self):
        tui, state = self.state()
        path = conversation(self.root / "box" / "moirai")
        state.conversations = api.conversations("box", home=self.root)
        state.view = "sessions"
        with mock.patch.object(tui, "_edit_text", return_value="Edited here"):
            tui._act_session(state, mock.Mock())
        self.assertEqual(json.loads(path.read_text())["messages"][0]["content"], "Edited here")
        self.assertIn("replays", state.message)
        state.conversations = api.conversations("box", home=self.root)
        with mock.patch.object(tui, "_edit_text", return_value="Edited here"):
            tui._act_session(state, mock.Mock())
        self.assertEqual(state.message, "system prompt unchanged")


if __name__ == "__main__":
    unittest.main()
