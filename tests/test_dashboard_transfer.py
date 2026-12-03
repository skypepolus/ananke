import fcntl
import io
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tarfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from dashboard import api, cli, registry, settings, transfer  # noqa: E402
from test_dashboard import HomeCase, make_installation  # noqa: E402
from test_dashboard_settings import conversation  # noqa: E402

ONE, TWO, THREE = "00000000000000A1", "00000000000000A2", "00000000000000A3"


class TransferCase(HomeCase):
    def setUp(self):
        super().setUp()
        self.home = self.root / "home"
        self.home.mkdir()
        moirae, moirai = make_installation(self.root / "staging", ("m",))
        moirae.rename(self.home / ".moirae")
        moirai.rename(self.home / ".moirai")
        self.moirai = self.home / ".moirai"

    def export(self, name="bundle", **options):
        return api.export_installation("default", self.root / name, home=self.home, **options)


class ExportTest(TransferCase):
    def test_native_clone_export_and_inspect_folder(self):
        conversation(self.moirai, ONE, title="Native")
        settings.set_prompt("default", "Native prompt")
        admin = Path(__file__).resolve().parents[1] / "build" / "ananke-admin"
        environment = dict(os.environ, MYTH_OF_ER_HOME=str(self.home),
                           ANANKE_HOME=str(self.home / ".ananke"))
        destination = self.root / "native-export"
        completed = subprocess.run([admin, "export", "default", destination],
                                   env=environment, capture_output=True, text=True, check=True)
        self.assertTrue(json.loads(completed.stdout)["archive"] is False)
        inspected = subprocess.run([admin, "inspect", destination, "--json"],
                                   env=environment, capture_output=True, text=True, check=True)
        manifest = json.loads(inspected.stdout)
        self.assertEqual(manifest["source"], "default")
        self.assertIn("conversation.json", json.dumps(manifest))
        python_info = api.inspect_export(destination, self.home)
        self.assertEqual(python_info["source"], "default")

    def test_native_folder_import(self):
        conversation(self.moirai, ONE, title="Native")
        settings.set_prompt("default", "Native prompt")
        self.export()
        admin = Path(__file__).resolve().parents[1] / "build" / "ananke-admin"
        environment = dict(os.environ, MYTH_OF_ER_HOME=str(self.home),
                           ANANKE_HOME=str(self.root / "home"),
                           MOIRAE_PATH=str(self.home / ".moirae"),
                           MOIRAI_PATH=str(self.home / ".moirai"))
        completed = subprocess.run([admin, "import", self.root / "bundle",
                                    "native-import", self.root / "native-import"],
                                   env=environment, capture_output=True, text=True,
                                   check=True)
        self.assertEqual(json.loads(completed.stdout)["name"], "native-import")
        self.assertTrue((self.root / "native-import" / "moirai" / "session" /
                         ONE / "conversation.json").is_file())
        self.assertEqual(settings.get_prompt("native-import"), "Native prompt")

    def test_native_archive_inspect_and_import(self):
        conversation(self.moirai, ONE)
        self.export("archive", archive=True)
        admin = Path(__file__).resolve().parents[1] / "build" / "ananke-admin"
        environment = dict(os.environ, MYTH_OF_ER_HOME=str(self.home),
                           ANANKE_HOME=str(self.root / "home"),
                           MOIRAE_PATH=str(self.home / ".moirae"),
                           MOIRAI_PATH=str(self.home / ".moirai"))
        archive = self.root / "archive.tar.gz"
        inspected = subprocess.run([admin, "inspect", archive, "--json"], env=environment,
                                   capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(inspected.stdout)["source"], "default")
        imported = subprocess.run([admin, "import", archive, "archive-import",
                                   self.root / "archive-import"], env=environment,
                                  capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(imported.stdout)["name"], "archive-import")
    def test_exports_the_clean_conversations_and_the_settings(self):
        conversation(self.moirai, ONE, title="First")
        conversation(self.moirai, TWO, status="active")
        conversation(self.moirai, THREE, pending=True, pending_user="hello?")
        locked = conversation(self.moirai, "00000000000000A4").parent
        descriptor = os.open(locked / "conversation.lock", os.O_RDWR | os.O_CREAT, 0o600)
        self.addCleanup(os.close, descriptor)
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        settings.set_prompt("default", "Be brief.")
        settings.set_display("default", True)
        summary = self.export()
        self.assertEqual(summary["conversations"], 1)
        self.assertEqual(sorted(item["id"] for item in summary["skipped"]), [TWO, THREE, "00000000000000A4"])
        self.assertTrue(summary["settings"])
        bundle = self.root / "bundle"
        self.assertEqual(sorted(path.relative_to(bundle).as_posix() for path in bundle.rglob("*") if path.is_file()),
                         [f"conversations/{ONE}/conversation.json", "export.json", "settings/settings.toml",
                          "settings/system.txt"])
        for path in bundle.rglob("*"):
            self.assertEqual(stat.S_IMODE(path.stat().st_mode) & 0o077, 0, path)
        manifest = json.loads((bundle / "export.json").read_text())
        self.assertEqual(manifest["models"], [{"name": "m", "precisions": ["fp16", "q4_k_m"]}])
        self.assertEqual(manifest["conversations"][0]["model"], "m")

    def test_options_and_refusals(self):
        conversation(self.moirai, ONE)
        with self.assertRaisesRegex(transfer.TransferError, "nothing to export"):
            self.export("empty", contents=("settings",))
        (self.root / "taken").mkdir()
        (self.root / "taken" / "file").write_text("x")
        with self.assertRaisesRegex(transfer.TransferError, "not empty"):
            self.export("taken")
        with self.assertRaisesRegex(transfer.TransferError, "absolute"):
            api.export_installation("default", "relative", home=self.home)
        with self.assertRaisesRegex(transfer.TransferError, "what to export"):
            self.export("other", contents=("programs",))
        self.assertEqual(self.export("only", contents=("conversations",))["settings"], False)

    def test_archive_is_one_private_file(self):
        conversation(self.moirai, ONE)
        summary = self.export("moves", archive=True)
        archive = Path(summary["destination"])
        self.assertEqual(archive.name, "moves.tar.gz")
        self.assertEqual(stat.S_IMODE(archive.stat().st_mode), 0o600)
        self.assertEqual([path.name for path in self.root.iterdir() if path.name.startswith(".")], [])
        info = api.inspect_export(archive, self.home)
        self.assertTrue(info["archive"])
        self.assertEqual([item["id"] for item in info["conversations"]], [ONE])


class ImportTest(TransferCase):
    def test_round_trip_into_a_new_sandbox(self):
        conversation(self.moirai, ONE, title="Kept")
        settings.set_prompt("default", "Be brief.")
        settings.set_display("default", True)
        self.export()
        # The other Mac has a different default prompt and one more model's weights missing.
        settings.set_prompt("default", "Something else")
        summary = api.import_export(self.root / "bundle", "moved", self.root / "moved", home=self.home)
        self.assertEqual(summary["conversations"], 1)
        self.assertEqual(summary["missing_models"], [])
        sandbox = registry.get("moved")
        self.assertEqual(sandbox.path, self.root / "moved")
        directory = self.root / "moved" / "moirai" / "session" / ONE
        record = json.loads((directory / "conversation.json").read_text())
        self.assertEqual(record["title"], "Kept")
        self.assertEqual(record["messages"][-1]["content"], "again")
        self.assertEqual([(link["revision"], link["digest"]) for link in record["links"]], [(None, None)])
        self.assertEqual(record["links"][0]["identity"]["model"], "m")
        self.assertEqual(record["links"][0]["identity"]["engine_root"], str(self.root / "moved" / "moirae" / "session"))
        self.assertEqual(stat.S_IMODE(directory.stat().st_mode), 0o700)
        self.assertEqual(stat.S_IMODE((directory / "conversation.json").stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE((self.root / "moved" / "moirai" / "session").stat().st_mode), 0o700)
        self.assertEqual(settings.get_prompt("moved"), "Be brief.")
        self.assertTrue(settings.load("moved")["display"]["tool_calls"])
        self.assertEqual(settings.get_prompt("default"), "Something else")
        # What the gateway reads must stay valid.
        self.assertEqual(transfer._check_record(record, ONE), None)

    def test_archive_and_missing_models(self):
        conversation(self.moirai, ONE)
        self.export("moves", archive=True)
        # A Mac whose default installation has no weights for the conversation's model.
        for path in sorted((self.home / ".moirae" / "bin" / "m").rglob("*"), reverse=True):
            path.rmdir() if path.is_dir() else path.unlink()
        (self.home / ".moirae" / "bin" / "m").rmdir()
        info = api.inspect_export(self.root / "moves.tar.gz", self.home)
        self.assertEqual(info["missing_models"], [{"name": "m", "precisions": ["fp16", "q4_k_m"]}])
        summary = api.import_export(self.root / "moves.tar.gz", "moved", self.root / "moved", home=self.home)
        self.assertEqual(summary["missing_models"], info["missing_models"])
        self.assertTrue((self.root / "moved" / "moirai" / "session" / ONE / "conversation.json").is_file())

    def test_settings_only_export_leaves_conversations_alone(self):
        conversation(self.moirai, ONE)
        settings.set_prompt("default", "Only this")
        self.export(contents=("settings",))
        api.import_export(self.root / "bundle", "moved", self.root / "moved", home=self.home)
        self.assertEqual(settings.get_prompt("moved"), "Only this")
        self.assertEqual(list((self.root / "moved" / "moirai" / "session").iterdir()), [])

    def test_conversations_only_export_gives_the_default_settings(self):
        conversation(self.moirai, ONE)
        settings.set_prompt("default", "Inherited")
        self.export(contents=("conversations",))
        api.import_export(self.root / "bundle", "moved", self.root / "moved", home=self.home)
        self.assertEqual(settings.get_prompt("moved"), "Inherited")

    def test_a_builtin_server_this_install_lacks_is_turned_off(self):
        conversation(self.moirai, ONE)
        settings.set_builtin("default", {"clock": True}, force=True)
        self.export()
        summary = api.import_export(self.root / "bundle", "moved", self.root / "moved", home=self.home)
        self.assertFalse(settings.load("moved")["builtin_mcp"]["clock"])
        self.assertIn("clock", summary["warnings"][0])

    def test_a_refused_import_leaves_nothing(self):
        conversation(self.moirai, ONE)
        self.export()
        bundle = self.root / "bundle"
        record = bundle / "conversations" / ONE / "conversation.json"
        original = record.read_text()
        record.write_text(original + " ")
        with self.assertRaisesRegex(transfer.TransferError, "checksum"):
            api.import_export(bundle, "moved", self.root / "moved", home=self.home)
        self.assertFalse((self.root / "moved").exists())
        self.assertEqual([s.name for s in registry.sandboxes()], [])
        record.write_text(original)
        with self.assertRaises(registry.RegistryError):
            api.import_export(bundle, "bad name", self.root / "other", home=self.home)
        self.assertFalse((self.root / "other").exists())

    def test_a_taken_name_or_path_is_refused_before_anything_is_made(self):
        conversation(self.moirai, ONE)
        self.export()
        api.import_export(self.root / "bundle", "moved", self.root / "moved", home=self.home)
        with self.assertRaises(Exception):
            api.import_export(self.root / "bundle", "moved", self.root / "again", home=self.home)
        self.assertFalse((self.root / "again").exists())
        self.assertTrue((self.root / "moved" / "moirai" / "session" / ONE / "conversation.json").is_file())


class SafetyTest(TransferCase):
    def make_archive(self, members):
        path = self.root / "evil.tar.gz"
        with tarfile.open(path, "w:gz") as archive:
            for info, content in members:
                archive.addfile(info, io.BytesIO(content) if content is not None else None)
        return path

    def test_archive_members_are_confined_to_plain_files(self):
        def info(name, kind=tarfile.REGTYPE, link=""):
            member = tarfile.TarInfo(name)
            member.type = kind
            member.linkname = link
            return member
        for member, text in ((info("../outside"), "outside the bundle"),
                             (info("/etc/outside"), "outside the bundle"),
                             (info("link", tarfile.SYMTYPE, "/etc/passwd"), "not a plain file"),
                             (info("device", tarfile.CHRTYPE), "not a plain file")):
            path = self.make_archive([(member, b"" if member.isreg() else None)])
            with self.assertRaisesRegex(transfer.TransferError, text):
                api.inspect_export(path, self.home)
        self.assertFalse((self.root / "outside").exists())

    def test_a_bundle_must_account_for_its_files(self):
        conversation(self.moirai, ONE)
        self.export()
        bundle = self.root / "bundle"
        (bundle / "extra.txt").write_text("unlisted")
        with self.assertRaisesRegex(transfer.TransferError, "does not list"):
            api.inspect_export(bundle, self.home)
        (bundle / "extra.txt").unlink()
        manifest = json.loads((bundle / "export.json").read_text())
        manifest["version"] = 99
        (bundle / "export.json").write_text(json.dumps(manifest))
        with self.assertRaisesRegex(transfer.TransferError, "version 99"):
            api.inspect_export(bundle, self.home)
        with self.assertRaisesRegex(transfer.TransferError, "does not exist"):
            api.inspect_export(self.root / "nothing", self.home)
        (self.root / "plain.txt").write_text("hello")
        with self.assertRaisesRegex(transfer.TransferError, "not a readable export"):
            api.inspect_export(self.root / "plain.txt", self.home)

    def test_a_record_the_gateways_would_refuse_is_not_imported(self):
        conversation(self.moirai, ONE)
        self.export()
        bundle = self.root / "bundle"
        record = bundle / "conversations" / ONE / "conversation.json"
        data = json.loads(record.read_text())
        data["links"][0]["id"] = "lowercase0000000a"
        text = json.dumps(data).encode()
        record.write_bytes(text)
        manifest = json.loads((bundle / "export.json").read_text())
        import hashlib
        manifest["files"][f"conversations/{ONE}/conversation.json"] = {"size": len(text),
                                                                      "sha256": hashlib.sha256(text).hexdigest()}
        (bundle / "export.json").write_text(json.dumps(manifest))
        with self.assertRaisesRegex(transfer.TransferError, "not a valid conversation record"):
            api.import_export(bundle, "moved", self.root / "moved", home=self.home)
        self.assertFalse((self.root / "moved").exists())


class CommandLineTest(TransferCase):
    def run_cli(self, *argv):
        out = io.StringIO()
        with mock.patch("sys.stdout", out), mock.patch("sys.stderr", io.StringIO()), mock.patch.object(api, "default_install",
                                                              lambda home=None: {"moirae": self.home / ".moirae",
                                                                                 "moirai": self.moirai}):
            code = cli.main(list(argv))
        return code, out.getvalue()

    def test_export_inspect_import(self):
        conversation(self.moirai, ONE, title="Hello there")
        code, out = self.run_cli("export", "default", str(self.root / "b"), "--archive")
        self.assertEqual((code, json.loads(out)["conversations"]), (0, 1))
        code, out = self.run_cli("inspect", str(self.root / "b.tar.gz"))
        self.assertEqual(code, 0)
        self.assertIn("1 conversation(s)", out)
        self.assertIn("Hello there", out)
        code, out = self.run_cli("import", str(self.root / "b.tar.gz"), "moved", str(self.root / "moved"))
        self.assertEqual((code, json.loads(out)["name"]), (0, "moved"))
        code, _ = self.run_cli("import", str(self.root / "b.tar.gz"), "moved", str(self.root / "moved2"))
        self.assertEqual(code, 1)


if __name__ == "__main__":
    unittest.main()
