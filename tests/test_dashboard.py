import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from dashboard import api, clone, procs, registry, scan, settings, tomlio, tui  # noqa: E402
from dashboard import cli  # noqa: E402

try:
    import tomllib
except ImportError:     # Python before 3.11
    tomllib = None


def make_installation(root, models=("qwen3.5-27b",), aot_size=1000):
    """A small installation: a program, kernels and an AOT per precision per model, plus a gateway program."""
    moirae, moirai = Path(root) / "moirae", Path(root) / "moirai"
    for model in models:
        for precision in ("fp16", "q4_k_m"):
            directory = moirae / "bin" / model / precision
            directory.mkdir(parents=True)
            (directory / "weights_aot.bin").write_bytes(b"w" * aot_size)
        program = moirae / "bin" / model / "backend"
        program.write_bytes(b"#!/bin/sh\n")
        program.chmod(0o755)
        (moirae / "bin" / model / "kernels.metallib").write_bytes(b"k")
    (moirae / "session" / "0123456789ABCDEF").mkdir(parents=True)
    (moirai / "bin").mkdir(parents=True)
    gateway = moirai / "bin" / "moirai"
    gateway.write_bytes(b"#!/bin/sh\n")
    gateway.chmod(0o755)
    (moirai / "session" / "FEDCBA9876543210").mkdir(parents=True)
    return moirae, moirai


class HomeCase(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir="/tmp")   # a short path: sockets are limited to 104 bytes
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(os.path.realpath(self.temporary.name))
        patcher = mock.patch.dict(os.environ, {"ANANKE_HOME": str(self.root / "home")})
        patcher.start()
        self.addCleanup(patcher.stop)


class TomlTest(unittest.TestCase):
    DATA = {"name": "a \"quoted\" name\\path", "count": 3, "ratio": 0.5, "on": True, "off": False,
            "list": ["x", "y z"], "nested": {"key": "v", "n": 7}, "unicode": "한국어 ✓", "empty": ""}

    def test_round_trip(self):
        self.assertEqual(tomlio.loads(tomlio.dumps(self.DATA)), self.DATA)

    @unittest.skipIf(tomllib is None, "tomllib needs Python 3.11")
    def test_matches_the_standard_parser(self):
        text = tomlio.dumps(self.DATA)
        self.assertEqual(tomllib.loads(text), self.DATA)
        self.assertEqual(tomlio.loads(text), tomllib.loads(text))

    def test_comments_and_bad_input(self):
        self.assertEqual(tomlio.loads("# note\nname = 'x'  # trailing\n"), {"name": "x"})
        with self.assertRaises(tomlio.TomlError):
            tomlio.loads("name = \n")


class RegistryTest(HomeCase):
    def sandbox_dir(self, name="box"):
        path = self.root / name
        make_installation(path)
        return path

    def test_attach_detach_forget(self):
        path = self.sandbox_dir()
        sandbox = registry.attach(path)
        self.assertEqual((sandbox.name, sandbox.attached, sandbox.present), ("box", True, True))
        self.assertTrue((self.root / "home" / "box.toml").is_file())
        registry.detach("box")
        self.assertFalse(registry.get("box").attached)
        registry.attach(path)
        self.assertTrue(registry.get("box").attached)
        registry.forget("box")
        self.assertEqual(registry.sandboxes(), [])
        self.assertTrue(path.is_dir())

    def test_native_gateway_models_skip_spacing_between_discovery_entries(self):
        moirae, moirai = make_installation(self.root / "default")
        gateway = moirai / "bin" / "moirai"
        gateway.write_text(
            "#!/bin/sh\n"
            "cat <<'JSON'\n"
            "{\n"
            "  \"default_model\": \"alpha-q4_k_m\",\n"
            "  \"models\": {\n"
            "    \"alpha-q4_k_m\": {\"chat_template\": \"alpha\"},\n"
            "    \"beta-fp16\": {\"chat_template\": \"beta\"},\n"
            "    \"granite-4.2-30b-512k-kivi8-g128-q4_k_m\": "
            "{\"chat_template\": \"granite-4.2-30b-512k-kivi8-g128\"}\n"
            "  }\n"
            "}\n"
            "JSON\n")
        gateway.chmod(0o755)
        admin = Path(__file__).resolve().parents[1] / "build" / "ananke-admin"
        environment = dict(
            os.environ, MYTH_OF_ER_HOME=str(self.root),
            ANANKE_HOME=str(self.root / "home"),
            MOIRAE_PATH=str(moirae), MOIRAI_PATH=str(moirai))
        completed = subprocess.run(
            [admin, "gateway-models", "default", "--json"],
            env=environment, capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(completed.stdout), {
            "default": "alpha-q4_k_m",
            "models": ["alpha-q4_k_m", "beta-fp16",
                       "granite-4.2-30b-512k-kivi8-g128-q4_k_m"],
        })

    def test_native_clone_matches_structure_and_registration(self):
        make_installation(self.root / "default")
        settings.set_prompt("default", "Inherited")
        settings.set_builtin("default", {"clock": True}, force=True)
        (self.root / "default" / "moirae" / "bin").mkdir(exist_ok=True)
        admin = Path(__file__).resolve().parents[1] / "build" / "ananke-admin"
        environment = dict(os.environ, MYTH_OF_ER_HOME=str(self.root),
                           ANANKE_HOME=str(self.root / "home"),
                           MOIRAE_PATH=str(self.root / "default" / "moirae"),
                           MOIRAI_PATH=str(self.root / "default" / "moirai"))
        destination = self.root / "clone"
        subprocess.run([admin, "clone", "box", destination], env=environment,
                       capture_output=True, text=True, check=True)
        self.assertTrue((destination / "moirae" / "session").is_dir())
        self.assertTrue((destination / "moirai" / "session").is_dir())
        self.assertTrue((destination / "moirae" / "bin" / "qwen3.5-27b" /
                         "fp16" / "weights_aot.bin").is_symlink())
        self.assertEqual(registry.get("box").path, destination)
        self.assertEqual(settings.get_prompt("box"), "Inherited")
        self.assertTrue(settings.load("box")["builtin_mcp"]["clock"])

    def test_native_attach_detach_forget_matches_python(self):
        path = self.sandbox_dir()
        registry.write_marker(path, "box", "default")
        admin = Path(__file__).resolve().parents[1] / "build" / "ananke-admin"
        environment = dict(os.environ, ANANKE_HOME=str(self.root / "home"),
                           MYTH_OF_ER_HOME=str(self.root))
        completed = subprocess.run([admin, "attach", str(path)], env=environment,
                                   capture_output=True, text=True, check=True)
        native = json.loads(completed.stdout)
        python = registry.get("box")
        self.assertEqual((native["name"], native["path"], native["attached"]),
                         ("box", str(python.path), python.attached))
        self.assertEqual(python.cloned_from, "default")
        subprocess.run([admin, "detach", "box"], env=environment,
                       capture_output=True, text=True, check=True)
        self.assertFalse(registry.get("box").attached)
        subprocess.run([admin, "attach", str(path)], env=environment,
                       capture_output=True, text=True, check=True)
        subprocess.run([admin, "forget", "box"], env=environment,
                       capture_output=True, text=True, check=True)
        self.assertEqual(registry.sandboxes(), [])
        self.assertTrue(path.is_dir())

    def test_refusals(self):
        path = self.sandbox_dir()
        with self.assertRaisesRegex(registry.RegistryError, "absolute"):
            registry.attach("relative/path")
        with self.assertRaisesRegex(registry.RegistryError, "not a directory"):
            registry.attach(self.root / "nowhere")
        (self.root / "empty").mkdir()
        with self.assertRaisesRegex(registry.RegistryError, "neither"):
            registry.attach(self.root / "empty")
        with self.assertRaises(registry.RegistryError):
            registry.attach(path, name="default")
        registry.attach(path, name="one")
        with self.assertRaisesRegex(registry.RegistryError, "already registered as one"):
            registry.attach(path, name="two")
        other = self.sandbox_dir("other")
        with self.assertRaisesRegex(registry.RegistryError, "is attached at"):
            registry.attach(other, name="one")

    def test_a_sandbox_on_an_absent_volume_is_missing_not_lost(self):
        path = self.sandbox_dir()
        registry.attach(path)
        moved = self.root / "unmounted"
        path.rename(moved)
        self.assertFalse(registry.get("box").present)
        states = {e["name"]: e["state"] for e in api.snapshot(self.root, with_processes=False)["installations"]}
        self.assertEqual(states["box"], "missing")
        moved.rename(path)
        self.assertTrue(registry.get("box").present)

    def test_marker_names_a_moved_sandbox(self):
        path = self.sandbox_dir()
        registry.write_marker(path, "traveller", "default")
        sandbox = registry.attach(path)
        self.assertEqual((sandbox.name, sandbox.cloned_from), ("traveller", "default"))

    def test_socket_path_length(self):
        long_path = self.root / ("x" * 60)
        make_installation(long_path)
        with self.assertRaisesRegex(registry.RegistryError, "too long"):
            registry.attach(long_path)
        self.assertEqual(registry.attach(long_path, name="long", force=True).name, "long")

    def test_unreadable_registration_is_skipped(self):
        (self.root / "home").mkdir()
        (self.root / "home" / "broken.toml").write_text("name = \n")
        self.assertEqual(registry.sandboxes(), [])

    def test_native_status_matches_python_sandbox_inventory(self):
        default_moirae, default_moirai = make_installation(self.root / "default")
        (self.root / ".moirae").parent.mkdir(parents=True, exist_ok=True)
        default_moirae.rename(self.root / ".moirae")
        default_moirai.rename(self.root / ".moirai")
        model = self.root / ".moirae" / "bin" / "qwen3.5-27b" / "fp16"
        os.symlink(self.root / "missing-aot.bin", model / "broken_aot.bin")
        (self.root / ".moirae" / "weights").mkdir()
        (self.root / ".moirae" / "weights" / "vocab.bin").write_bytes(b"v")
        (self.root / ".moirae" / "models" / "source-model").mkdir(parents=True)
        attached = self.sandbox_dir("attached")
        detached = registry.attach(attached, name="different-file-name")
        registry.detach(detached.name)
        registry.attach(self.sandbox_dir("live"))
        missing = self.sandbox_dir("missing")
        registry.attach(missing, name="missing")
        shutil.rmtree(missing)
        shutil.copytree(self.root / "home", self.root / ".ananke")
        admin = Path(__file__).resolve().parents[1] / "build" / "ananke-admin"
        completed = subprocess.run([admin, "--home", self.root, "status", "--json", "--no-processes"],
                                   capture_output=True, text=True, check=True)
        native = json.loads(completed.stdout)["installations"]
        python = api.snapshot(self.root, with_processes=False)["installations"]
        self.assertEqual([item["name"] for item in native],
                         [item["name"] for item in python])
        self.assertEqual({item["name"]: item["state"] for item in native},
                         {item["name"]: item["state"] for item in python})
        self.assertEqual({item["name"]: item["path"] for item in native},
                         {item["name"]: item["path"] for item in python})
        native_default = native[0]
        python_default = python[0]
        self.assertEqual(native_default["moirae"], python_default["moirae"])
        self.assertEqual(native_default["moirai"], python_default["moirai"])
        completed = subprocess.run([admin, "--home", self.root, "processes", "--json"],
                                   capture_output=True, text=True, check=True)
        self.assertEqual(set(json.loads(completed.stdout)), {"default", "live"})

        completed = subprocess.run([admin, "--home", self.root, "status", "--json"],
                                   capture_output=True, text=True, check=True)
        native = json.loads(completed.stdout)
        python = api.snapshot(self.root, with_processes=True)
        self.assertEqual(native["installations"], python["installations"])


class ScanTest(HomeCase):
    def test_models_and_links(self):
        moirae, moirai = make_installation(self.root / "tree", models=("a", "b"))
        target = self.root / "elsewhere.bin"
        target.write_bytes(b"z" * 50)
        os.symlink(target, moirae / "bin" / "a" / "fp16" / "linked_aot.bin")
        os.symlink(self.root / "gone", moirae / "bin" / "b" / "fp16" / "dangling_aot.bin")
        found = {m["name"]: m for m in scan.models(moirae)}
        self.assertEqual(found["a"]["precisions"], ["fp16", "q4_k_m"])
        self.assertEqual((found["a"]["aot"], found["a"]["linked"], found["a"]["broken"]), (3, 1, 0))
        self.assertEqual(found["a"]["aot_bytes"], 2050)
        self.assertEqual((found["b"]["broken"], found["b"]["programs"]), (1, 1))
        info = scan.installation(moirae, moirai)
        self.assertEqual((info["moirae"]["sessions"], info["moirai"]["conversations"], info["moirae"]["broken"]), (1, 1, 1))
        self.assertEqual([p["path"] for p in info["moirai"]["programs"]], ["moirai"])

    def test_a_missing_tree_is_empty(self):
        self.assertEqual(scan.models(self.root / "none"), [])
        self.assertFalse(scan.moirae(self.root / "none")["exists"])


class CloneTest(HomeCase):
    def setUp(self):
        super().setUp()
        self.moirae, self.moirai = make_installation(self.root / "default")

    def test_programs_are_copied_and_aots_linked(self):
        seen = []
        summary = clone.clone(self.moirae, self.moirai, self.root / "box", "box",
                              progress=lambda done, total, text: seen.append((done, total)))
        target = self.root / "box" / "moirae" / "bin" / "qwen3.5-27b"
        weights = target / "fp16" / "weights_aot.bin"
        self.assertTrue(weights.is_symlink())
        self.assertEqual(os.path.realpath(weights), os.path.realpath(self.moirae / "bin" / "qwen3.5-27b" / "fp16" / "weights_aot.bin"))
        self.assertFalse((target / "backend").is_symlink())
        self.assertTrue(os.access(target / "backend", os.X_OK))
        self.assertTrue((target / "kernels.metallib").is_file())
        self.assertTrue((self.root / "box" / "moirai" / "bin" / "moirai").is_file())
        self.assertEqual(os.listdir(self.root / "box" / "moirae" / "session"), [])
        self.assertEqual((summary["linked"], summary["linked_bytes"]), (2, 2000))
        self.assertEqual(seen[-1][0], seen[-1][1])
        self.assertEqual(registry.get("box").cloned_from, "default")
        self.assertEqual(registry.read_marker(self.root / "box")["name"], "box")

    def test_a_chain_of_clones_points_at_the_original(self):
        clone.clone(self.moirae, self.moirai, self.root / "one", "one")
        clone.clone(self.root / "one" / "moirae", self.root / "one" / "moirai", self.root / "two", "two")
        link = self.root / "two" / "moirae" / "bin" / "qwen3.5-27b" / "fp16" / "weights_aot.bin"
        self.assertEqual(os.path.realpath(link), os.path.realpath(self.moirae / "bin" / "qwen3.5-27b" / "fp16" / "weights_aot.bin"))

    def test_refusals_leave_nothing(self):
        clone.clone(self.moirae, self.moirai, self.root / "box", "box")
        with self.assertRaisesRegex(clone.CloneError, "already registered"):
            clone.clone(self.moirae, self.moirai, self.root / "other", "box")
        (self.root / "full").mkdir()
        (self.root / "full" / "file").write_text("x")
        with self.assertRaisesRegex(clone.CloneError, "not empty"):
            clone.clone(self.moirae, self.moirai, self.root / "full", "full")
        with self.assertRaisesRegex(clone.CloneError, "absolute"):
            clone.clone(self.moirae, self.moirai, "relative", "rel")
        with self.assertRaisesRegex(clone.CloneError, "nothing installed"):
            clone.clone(self.root / "none", self.root / "none", self.root / "x", "x")
        with self.assertRaises(registry.RegistryError):
            clone.clone(self.moirae, self.moirai, self.root / "y", "default")
        self.assertEqual([s.name for s in registry.sandboxes()], ["box"])
        self.assertFalse((self.root / "x").exists())

    def test_failure_removes_what_it_made(self):
        def fail(done, total, text):
            raise OSError("disk full")
        with self.assertRaises(Exception):
            clone.clone(self.moirae, self.moirai, self.root / "box", "box", progress=fail)
        self.assertFalse((self.root / "box").exists())
        self.assertEqual(registry.sandboxes(), [])


class ProcsTest(unittest.TestCase):
    FOOTPRINT = (
        "python [10]: 64-bit    Footprint: 1073741824 B (16384 bytes per page)\n"
        "\n"
        "  Dirty      Clean  Reclaimable    Regions    Category\n"
        "    ---        ---          ---        ---    ---\n"
        "900 B      0 B      0 B         3    IOAccelerator\n"
        "100 B      0 B      0 B         9    MALLOC_LARGE\n"
        "\n"
        "backend [11]: 64-bit    Footprint: 200 B (16384 bytes per page)\n")

    def test_footprint_parsing(self):
        completed = mock.Mock(stdout=self.FOOTPRINT)
        with mock.patch.object(procs.subprocess, "run", return_value=completed):
            result = procs.footprints([10, 11])
        self.assertEqual(result[10], {"footprint": 1073741824, "graphics": 900})
        self.assertEqual(result[11], {"footprint": 200, "graphics": 0})

    def test_kind_of(self):
        for command, kind in (("/x/moirai --port 1", "gateway"), ("/usr/bin/python3 -m moirai --config c", "gateway"),
                              ("/Python.app/Contents/MacOS/Python -m moirai", "gateway"),
                              ("er-state-worker __moirai-state --config c.json", "worker"),
                              ("er-native-client __moirai-client /s", "worker"),
                              ("er-proxy-client __moirai-proxy-client /s.ipc", "worker"),
                              ("/usr/bin/python3 tools/history_mcp.py", "mcp"), ("/usr/bin/python3 other.py", ""),
                              ("/bin/zsh", ""), ("", "")):
            self.assertEqual(procs.kind_of(command), kind, command)

    def test_trees_are_attributed_by_session_and_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            box = Path(directory) / "box"
            (box / "moirae" / "session" / "AAAAAAAAAAAAAAAA").mkdir(parents=True)
            default = Path(directory) / "default"
            (default / "session" / "BBBBBBBBBBBBBBBB").mkdir(parents=True)
            rows = [(1, 0, 100, "01:00", "/x/moirai --port 1"),
                    (2, 7, 200, "01:00", "/x/moirae/bin/qwen3.5-27b/qwen_backend --session-id AAAAAAAAAAAAAAAA"),
                    (3, 1, 300, "01:00", "/usr/bin/python3 tools/history_mcp.py"),
                    (4, 0, 400, "01:00", "/x/moirai --port 2"),
                    (5, 4, 500, "01:00", "/x/moirae/bin/m/qwen_backend --session-id BBBBBBBBBBBBBBBB"),
                    (6, 0, 1, "01:00", "/bin/zsh"),
                    (7, 1, 50, "00:01", "er-state-worker __moirai-state --config c.json")]
            environments = {1: {"MOIRAE_PATH": str(box / "moirae")},
                            3: {"MOIRAE_PATH": str(box / "moirae")}, 4: {},
                            7: {"MOIRAE_PATH": str(box / "moirae")}}
            installations = {"default": {"moirae": default, "moirai": default},
                             "box": {"moirae": box / "moirae", "moirai": box / "moirai"}}
            with mock.patch.object(procs, "_ps", return_value=rows), \
                    mock.patch.object(procs, "_environment", side_effect=lambda pid: environments.get(pid, {})):
                result = procs.snapshot(installations, measure=False)
        self.assertEqual((result["box"]["count"], result["box"]["rss"]), (4, 650 * 1024))
        self.assertEqual([r["pid"] for r in result["box"]["roots"]], [1])
        self.assertEqual(sorted(c["pid"] for c in result["box"]["roots"][0]["children"]), [3, 7])
        self.assertEqual([c["pid"] for c in next(
            c for c in result["box"]["roots"][0]["children"] if c["pid"] == 7)["children"]], [2])
        self.assertEqual((result["default"]["count"], [r["pid"] for r in result["default"]["roots"]]), (2, [4]))


class ApiTest(HomeCase):
    def test_snapshot_and_detach_refusal(self):
        # the default installation lives at <home>/.moirae and <home>/.moirai
        home = self.root / "home_dir"
        home.mkdir()
        moirae, moirai = make_installation(self.root / "staging", ("m",))
        moirae.rename(home / ".moirae")
        moirai.rename(home / ".moirai")
        shared = make_installation(self.root / "sbx", ("m",))
        registry.attach(self.root / "sbx", "sbx")
        data = api.snapshot(home, with_processes=False)
        self.assertEqual([e["name"] for e in data["installations"]], ["default", "sbx"])
        entry = data["installations"][1]
        self.assertEqual(entry["state"], "attached")
        self.assertNotIn("files", entry["moirae"]["models"][0])
        rows = [(2, 0, 1, "01:00", "%s/bin/m/qwen_backend --session-id 0123456789ABCDEF" % shared[0])]
        with mock.patch.object(procs, "_ps", return_value=rows), mock.patch.object(procs, "_environment", return_value={}):
            with self.assertRaisesRegex(registry.RegistryError, "running"):
                api.detach_sandbox("sbx", home=home)
            self.assertTrue(registry.get("sbx").attached)
            api.detach_sandbox("sbx", force=True, home=home)
        self.assertFalse(registry.get("sbx").attached)
        with self.assertRaises(registry.RegistryError):
            api.detach_sandbox("nope", home=home)


class CliTest(HomeCase):
    def run_cli(self, *args):
        with mock.patch("builtins.print") as printer:
            code = cli.main(list(args))
        return code, [call.args[0] for call in printer.call_args_list if call.args]

    def test_attach_status_forget(self):
        make_installation(self.root / "box")
        code, out = self.run_cli("attach", str(self.root / "box"))
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out[0])["name"], "box")
        code, out = self.run_cli("status", "--json", "--no-processes")
        data = json.loads(out[0])
        self.assertEqual([e["name"] for e in data["installations"]][-1], "box")
        code, _ = self.run_cli("forget", "box")
        self.assertEqual(code, 0)
        code, _ = self.run_cli("forget", "box")
        self.assertEqual(code, 1)

    def test_human_sizes(self):
        self.assertEqual((cli.human(0), cli.human(1536), cli.human(3 * 1024 ** 3)), ("0 B", "1.5 KiB", "3.0 GiB"))


class TuiTest(HomeCase):
    def test_render_fits_and_shows_the_selection(self):
        make_installation(self.root / "box")
        registry.attach(self.root / "box", "box")
        state = tui.State(self.root)
        state.scan = api.snapshot(self.root, with_processes=False)
        state.processes = {"box": {"count": 2, "footprint": 3 * 1024 ** 3, "rss": 1024, "roots": [
            {"pid": 7, "kind": "gateway", "name": "moirai",
             "default_model": "granite-4.2-30b-512k-q4_k_m",
             "footprint": 1024 ** 3, "rss": 1, "children": [
                {"pid": 8, "kind": "engine", "name": "qwen_backend",
                 "model": "qwen3.8-27b", "precision": "q4_k_m",
                 "footprint": 2 * 1024 ** 3, "rss": 1, "children": []}]}]}}
        state.selected = 1
        lines = tui.render(state, 100, 24)
        self.assertEqual(len(lines), 24)
        self.assertTrue(all(len(text) <= 100 for text, _ in lines))
        self.assertEqual([t for t, a in lines if a == "selected"][0].split()[1], "box")
        text = "\n".join(t for t, _ in lines)
        self.assertIn("processes: 2, footprint 3.0 GiB", text)
        self.assertIn("loaded model: qwen3.8-27b", text)
        self.assertIn("engine", text)
        self.assertIn("q quit", lines[-1][0])
        self.assertEqual(len(tui.render(state, 40, 6)), 6)

    def test_missing_sandbox_is_called_out(self):
        make_installation(self.root / "box")
        registry.attach(self.root / "box", "box")
        (self.root / "box").rename(self.root / "gone")
        state = tui.State(self.root)
        state.scan = api.snapshot(self.root, with_processes=False)
        state.selected = 1
        self.assertIn("volume mounted", "\n".join(t for t, _ in tui.render(state, 100, 20)))


if __name__ == "__main__":
    unittest.main()
