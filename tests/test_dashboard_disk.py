"""A quota on what an installation keeps on disk: the least recently used KV caches go first, then whole conversations are
archived, nothing is deleted, and anything in use is left alone."""
import fcntl
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from dashboard import api, cli, disk, settings, tui  # noqa: E402
from test_dashboard import HomeCase, make_installation  # noqa: E402

MIB = 1 << 20
GIB = 1 << 30
DAY = 86400


class DiskCase(HomeCase):
    def setUp(self):
        super().setUp()
        self.moirae, self.moirai = make_installation(self.root)
        # make_installation leaves a session directory in each root; the tests make their own
        for root in (self.moirae, self.moirai):
            for entry in (root / "session").iterdir():
                entry.rmdir()
        patcher = mock.patch.object(api, "default_install", lambda home=None: {"moirae": self.moirae, "moirai": self.moirai})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.now = time.time()

    def engine(self, identifier, kv_mib=0, age_days=10, history=1):
        directory = self.moirae / "session" / identifier
        directory.mkdir(parents=True, mode=0o700, exist_ok=True)
        (directory / "history.tokens").write_bytes(b"h" * (history * 4096))
        (directory / "context.meta").write_bytes(b"MOIRAE01" + b"m" * 300)
        if kv_mib:
            (directory / "attention.kv").write_bytes(b"k" * (kv_mib * MIB))
            (directory / "mamba.state").write_bytes(b"s" * 4096)
        self.age(directory, age_days)
        return directory

    def conversation(self, identifier, engines=(), age_days=10, **fields):
        directory = self.moirai / "session" / identifier
        directory.mkdir(parents=True, mode=0o700, exist_ok=True)
        data = {"version": 1, "id": identifier, "status": "clean", "pending": False,
                "links": [{"id": e, "identity": {"model": "m"}, "revision": 1, "digest": "a" * 64} for e in engines],
                "messages": [{"role": "user", "content": "hello " + identifier}]}
        data.update(fields)
        (directory / "conversation.json").write_text(json.dumps(data))
        (directory / "conversation.lock").write_bytes(b"")
        self.age(directory, age_days)
        return directory

    def age(self, directory, days):
        stamp = self.now - days * DAY
        for current, _, files in os.walk(directory):
            for file in files:
                os.utime(os.path.join(current, file), (stamp, stamp))

    def group(self, identifier, kv_mib, age_days, engine_id, history=1):
        self.engine(engine_id, kv_mib, age_days, history)
        self.conversation(identifier, [engine_id], age_days)

    def scan(self):
        return disk.scan("default", self.moirai, self.moirae)


class ScanTests(DiskCase):
    def test_a_conversation_and_its_engine_sessions_are_one_group_and_the_least_recently_used_is_first(self):
        self.group("0000000000000001", 4, 30, "00000000000000E1")
        self.group("0000000000000002", 4, 5, "00000000000000E2")
        self.engine("00000000000000E3", kv_mib=2, age_days=20)    # no conversation links to it
        report = self.scan()
        self.assertEqual([g["id"] for g in report["groups"]], ["0000000000000001", "00000000000000E3", "0000000000000002"])
        self.assertEqual([g["kind"] for g in report["groups"]], ["conversation", "engine", "conversation"])
        self.assertEqual(report["groups"][0]["engines"], ["00000000000000E1"])
        self.assertGreaterEqual(report["cache"], 10 * MIB)
        self.assertEqual(report["total"], sum(g["bytes"] for g in report["groups"]))
        self.assertGreater(report["groups"][0]["cache_bytes"], 4 * MIB - 1)
        self.assertEqual(report["archives"], 0)

    def test_the_limit_the_engines_get_is_what_the_quota_leaves(self):
        self.group("0000000000000001", 8, 3, "00000000000000E1")
        report = self.scan()
        other = report["total"] - report["cache"]
        self.assertEqual(disk.kv_limit(other + 5 * MIB, report), 5 * MIB)
        self.assertEqual(disk.kv_limit(1, report), 1, "never 0, which would mean no limit")


class CollectTests(DiskCase):
    def test_under_the_quota_nothing_is_done(self):
        self.group("0000000000000001", 4, 30, "00000000000000E1")
        result = disk.collect("default", 10 * GIB, self.moirai, self.moirae, now=self.now)
        self.assertEqual((result["caches"], result["archived"], result["over"]), ([], [], 0))
        self.assertTrue((self.moirae / "session" / "00000000000000E1" / "attention.kv").exists())

    def test_caches_go_least_recently_used_first_and_only_as_many_as_needed(self):
        for number, age in enumerate((30, 20, 10), 1):
            self.group("000000000000000%d" % number, 6, age, "00000000000000E%d" % number)
        total = self.scan()["total"]
        result = disk.collect("default", total - 10 * MIB, self.moirai, self.moirae, now=self.now)    # two caches go
        self.assertEqual(result["caches"], ["0000000000000001", "0000000000000002"])
        self.assertEqual(result["archived"], [])
        self.assertFalse((self.moirae / "session" / "00000000000000E1" / "attention.kv").exists())
        self.assertFalse((self.moirae / "session" / "00000000000000E1" / "mamba.state").exists())
        self.assertTrue((self.moirae / "session" / "00000000000000E1" / "history.tokens").exists(), "the session stays")
        self.assertTrue((self.moirae / "session" / "00000000000000E3" / "attention.kv").exists())
        self.assertLessEqual(result["after"], total - 10 * MIB)
        self.assertEqual(result["over"], 0)

    def test_a_dry_run_changes_nothing(self):
        self.group("0000000000000001", 6, 30, "00000000000000E1")
        result = disk.collect("default", 1, self.moirai, self.moirae, dry_run=True, now=self.now)
        self.assertEqual(result["caches"], ["0000000000000001"])
        self.assertEqual(result["archived"], ["0000000000000001"])
        self.assertTrue((self.moirae / "session" / "00000000000000E1" / "attention.kv").exists())
        self.assertTrue((self.moirai / "session" / "0000000000000001").exists())
        self.assertEqual(disk.archives("default"), [])

    def test_when_the_caches_are_not_enough_the_least_recently_used_conversation_is_archived_and_can_be_restored(self):
        self.group("0000000000000001", 2, 30, "00000000000000E1")
        self.group("0000000000000002", 2, 20, "00000000000000E2")
        self.group("0000000000000003", 2, 1, "00000000000000E3")
        before = self.scan()
        original = (self.moirai / "session" / "0000000000000001" / "conversation.json").read_bytes()
        history = (self.moirae / "session" / "00000000000000E1" / "history.tokens").read_bytes()
        small = before["total"] - before["cache"] - 1    # every cache goes, and still it is over: one conversation too
        result = disk.collect("default", small - 1024, self.moirai, self.moirae, now=self.now)
        self.assertEqual(result["archived"], ["0000000000000001"], result)
        self.assertEqual(set(result["caches"]), {"0000000000000001", "0000000000000002", "0000000000000003"})
        self.assertFalse((self.moirai / "session" / "0000000000000001").exists())
        self.assertFalse((self.moirae / "session" / "00000000000000E1").exists())
        self.assertTrue((self.moirai / "session" / "0000000000000002").exists(), "more recent ones stay")
        archived = disk.archives("default")
        self.assertEqual([a["id"] for a in archived], ["0000000000000001"])
        # the archive counts toward the quota, and it holds the files without the caches
        self.assertEqual(self.scan()["archives"], archived[0]["bytes"])
        with tarfile.open(archived[0]["file"]) as bundle:
            names = bundle.getnames()
        self.assertIn("moirai/0000000000000001/conversation.json", names)
        self.assertIn("moirae/00000000000000E1/history.tokens", names)
        self.assertFalse([n for n in names if n.endswith(("attention.kv", "mamba.state"))])
        restored = disk.restore("default", "0000000000000001", self.moirai, self.moirae)
        self.assertEqual(restored["directories"], ["moirae/00000000000000E1", "moirai/0000000000000001"])
        self.assertEqual((self.moirai / "session" / "0000000000000001" / "conversation.json").read_bytes(), original)
        self.assertEqual((self.moirae / "session" / "00000000000000E1" / "history.tokens").read_bytes(), history)
        self.assertEqual(disk.archives("default"), [], "a restored archive is removed")
        self.assertEqual(oct((self.moirai / "session" / "0000000000000001" / "conversation.json").stat().st_mode & 0o777),
                         "0o600")

    def test_nothing_in_use_is_touched_and_what_is_over_is_reported_not_deleted(self):
        self.group("0000000000000001", 4, 30, "00000000000000E1")    # a gateway has the conversation open
        self.group("0000000000000002", 4, 29, "00000000000000E2")    # a backend runs on the engine session
        self.group("0000000000000003", 4, 28, "00000000000000E3")    # not closed cleanly
        (self.moirai / "session" / "0000000000000003" / "conversation.json").write_text(json.dumps(
            {"status": "open", "pending": False, "links": [{"id": "00000000000000E3"}], "messages": []}))
        self.age(self.moirai / "session" / "0000000000000003", 28)
        self.group("0000000000000004", 4, 0, "00000000000000E4")    # used just now
        self.group("0000000000000005", 4, 27, "00000000000000E5")    # nothing wrong with it
        gateway = os.open(self.moirai / "session" / "0000000000000001" / "conversation.lock", os.O_RDWR)
        backend = os.open(self.moirae / "session" / "00000000000000E2" / "backend.lock", os.O_RDWR | os.O_CREAT)
        self.addCleanup(os.close, gateway)
        self.addCleanup(os.close, backend)
        fcntl.flock(gateway, fcntl.LOCK_EX)
        fcntl.flock(backend, fcntl.LOCK_EX)
        result = disk.collect("default", 1, self.moirai, self.moirae, now=self.now)
        self.assertEqual(result["archived"], ["0000000000000005"], result)
        self.assertIn("a gateway has the conversation open", result["skipped"]["0000000000000001"])
        self.assertIn("a backend runs", result["skipped"]["0000000000000002"])
        self.assertIn("not closed cleanly", result["skipped"]["0000000000000003"])
        self.assertIn("used in the last", result["skipped"]["0000000000000004"])
        for number in (1, 2, 3, 4):
            self.assertTrue((self.moirai / "session" / ("000000000000000%d" % number)).exists())
        self.assertTrue((self.moirae / "session" / "00000000000000E2" / "attention.kv").exists(), "a running backend's cache")
        self.assertGreater(result["over"], 0)
        self.assertEqual(len(disk.archives("default")), 1, "and nothing was deleted")

    def test_a_failed_archive_leaves_the_conversation_whole(self):
        self.group("0000000000000001", 1, 30, "00000000000000E1")
        original = disk.archive_directory
        self.addCleanup(setattr, disk, "archive_directory", original)
        blocked = self.root / "not-a-directory"
        blocked.write_text("a file where the archive directory should be")
        disk.archive_directory = lambda name: blocked / name
        result = disk.collect("default", 1, self.moirai, self.moirae, now=self.now)
        self.assertEqual(result["archived"], [])
        self.assertIn("0000000000000001", result["skipped"])
        self.assertTrue((self.moirai / "session" / "0000000000000001" / "conversation.json").exists())
        self.assertTrue((self.moirae / "session" / "00000000000000E1" / "history.tokens").exists())


class RestoreTests(DiskCase):
    def archive(self, members, manifest_files=None):
        directory = disk.archive_directory("default")
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "0000000000000009.tar.gz"
        manifest = {"format": disk.FORMAT, "version": 1, "id": "0000000000000009", "engines": [],
                    "files": manifest_files if manifest_files is not None else {name: {"sha256": "0" * 64, "bytes": 1}
                                                                                for name in members}}
        with tarfile.open(path, "w:gz") as bundle:
            for name, data in [(disk.MANIFEST, json.dumps(manifest).encode())] + [(n, b"x") for n in members]:
                info = tarfile.TarInfo(name)
                info.size = len(data)
                bundle.addfile(info, io.BytesIO(data))
        return path

    def test_a_name_outside_a_session_directory_is_refused(self):
        for bad in ("moirai/0000000000000009/../../escape", "/etc/passwd", "moirai/not-an-id/conversation.json",
                    "other/0000000000000009/conversation.json", "moirai/0000000000000009"):
            with self.subTest(name=bad):
                self.archive([bad])
                with self.assertRaises(disk.DiskError):
                    disk.restore("default", "0000000000000009", self.moirai, self.moirae)
                self.assertFalse((self.root / "escape").exists())
                disk.archive_directory("default").joinpath("0000000000000009.tar.gz").unlink()

    def test_an_existing_directory_is_not_overwritten_and_a_damaged_file_is_caught(self):
        self.conversation("0000000000000009")
        self.archive(["moirai/0000000000000009/conversation.json"])
        with self.assertRaisesRegex(disk.DiskError, "already exists"):
            disk.restore("default", "0000000000000009", self.moirai, self.moirae)
        (self.moirai / "session" / "0000000000000009" / "conversation.json").unlink()
        (self.moirai / "session" / "0000000000000009" / "conversation.lock").unlink()
        (self.moirai / "session" / "0000000000000009").rmdir()
        with self.assertRaisesRegex(disk.DiskError, "does not read back"):    # the manifest's digest is not the file's
            disk.restore("default", "0000000000000009", self.moirai, self.moirae)
        self.assertFalse((self.moirai / "session" / "0000000000000009").exists(), "a failed restore leaves nothing behind")

    def test_an_unknown_id(self):
        with self.assertRaisesRegex(disk.DiskError, "no archive"):
            disk.restore("default", "00000000000000AA", self.moirai, self.moirae)
        with self.assertRaisesRegex(disk.DiskError, "16 hexadecimal"):
            disk.restore("default", "../x", self.moirai, self.moirae)


class SettingAndCommandTests(DiskCase):
    def test_native_disk_json_matches_python_view(self):
        self.group("0000000000000001", 4, 30, "00000000000000E1")
        settings.set_quota("default", 1)
        admin = Path(__file__).resolve().parents[1] / "build" / "ananke-admin"
        environment = dict(os.environ, MYTH_OF_ER_HOME=str(self.root),
                           ANANKE_HOME=str(self.root / "home"),
                           MOIRAE_PATH=str(self.moirae), MOIRAI_PATH=str(self.moirai))
        completed = subprocess.run([admin, "disk", "default", "--json"],
                                   env=environment, capture_output=True, text=True, check=True)
        native = json.loads(completed.stdout)
        python = api.disk_view("default")
        self.assertEqual(native, python)

    def test_native_restore_accepts_python_archive(self):
        self.group("0000000000000001", 2, 30, "00000000000000E1")
        disk.collect("default", 1, self.moirai, self.moirae, now=self.now)
        original = disk.archives("default")[0]
        admin = Path(__file__).resolve().parents[1] / "build" / "ananke-admin"
        environment = dict(os.environ, MYTH_OF_ER_HOME=str(self.root),
                           ANANKE_HOME=str(self.root / "home"),
                           MOIRAE_PATH=str(self.moirae), MOIRAI_PATH=str(self.moirai))
        completed = subprocess.run([admin, "disk", "default", "--restore",
                                    "0000000000000001"], env=environment,
                                   capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(completed.stdout)["id"], "0000000000000001")
        self.assertTrue((self.moirai / "session" / "0000000000000001" /
                         "conversation.json").is_file())
        self.assertFalse(Path(original["file"]).exists())

    def test_native_collection_writes_an_archive_python_can_restore(self):
        self.group("0000000000000001", 2, 30, "00000000000000E1")
        (self.moirae / "session" / "00000000000000E1" / 'odd"name.txt').write_text("quoted")
        (self.moirai / "session" / "0000000000000001" / "attention.kv").write_text("conversation data")
        self.age(self.moirai / "session" / "0000000000000001", 30)
        self.age(self.moirae / "session" / "00000000000000E1", 30)
        settings.set_quota("default", 0.00001)
        admin = Path(__file__).resolve().parents[1] / "build" / "ananke-admin"
        self.assertTrue(admin.exists(), "build/ananke-admin")
        environment = dict(os.environ, MYTH_OF_ER_HOME=str(self.root), MOIRAE_PATH=str(self.moirae),
                           MOIRAI_PATH=str(self.moirai), ANANKE_HOME=str(self.root / "home"))
        completed = subprocess.run([admin, "disk", "default", "--collect", "--json"],
                                   env=environment, capture_output=True, text=True, check=True)
        result = json.loads(completed.stdout)
        self.assertEqual(result["caches"], ["0000000000000001"])
        self.assertEqual(result["archived"], ["0000000000000001"])
        archived = disk.archives("default")
        self.assertEqual(len(archived), 1)
        with tarfile.open(archived[0]["file"]) as bundle:
            names = bundle.getnames()
            manifest = json.load(bundle.extractfile(disk.MANIFEST))
        self.assertEqual(manifest["id"], "0000000000000001")
        self.assertIn("moirai/0000000000000001/conversation.json", names)
        self.assertIn("moirae/00000000000000E1/history.tokens", names)
        self.assertIn('moirae/00000000000000E1/odd"name.txt', names)
        self.assertIn("moirai/0000000000000001/attention.kv", names)
        self.assertFalse([name for name in names if name.startswith("moirae/") and
                          name.endswith(("attention.kv", "mamba.state"))])
        restored = disk.restore("default", manifest["id"], self.moirai, self.moirae)
        self.assertEqual(restored["directories"],
                         ["moirae/00000000000000E1", "moirai/0000000000000001"])

    def test_the_quota_is_validated_and_saved(self):
        self.assertEqual(settings.load("default")["disk"]["quota_gib"], 0, "none until set")
        for bad in (-1, "5", True, settings.MAX_QUOTA_GIB + 1):
            with self.assertRaises(settings.SettingsError):
                settings.set_quota("default", bad)
        self.assertEqual(settings.set_quota("default", 2.5), 2.5)
        self.assertEqual(settings.quota_bytes("default"), int(2.5 * GIB))
        self.assertEqual(settings.summary("default")["disk_quota_gib"], 2.5)
        self.assertEqual(settings.set_quota("default", 0), 0)
        self.assertEqual(settings.quota_bytes("default"), 0)

    def test_the_gateway_is_told_the_limit_for_the_kv_caches_that_the_quota_leaves(self):
        self.group("0000000000000001", 8, 3, "00000000000000E1")
        self.assertNotIn("MOIRAE_KV_CACHE_LIMIT_BYTES", api.gateway_environment("default"))
        report = self.scan()
        api.set_disk_quota("default", 1)
        limit = int(api.gateway_environment("default")["MOIRAE_KV_CACHE_LIMIT_BYTES"])
        self.assertEqual(limit, max(GIB - (report["total"] - report["cache"]), 1))
        with self.assertRaisesRegex(disk.DiskError, "no disk quota"):
            api.set_disk_quota("default", 0)
            api.collect_disk("default")

    def test_a_gateway_start_collects_first_and_gets_the_limit_that_is_left(self):
        self.group("0000000000000001", 6, 30, "00000000000000E1")
        api.set_disk_quota("default", 0.004)    # 4 MiB: the 6 MiB cache has to go
        seen = {}

        def start(name, moirae, moirai, environment, *rest, **options):
            seen["cache_exists"] = (self.moirae / "session" / "00000000000000E1" / "attention.kv").exists()
            seen["environment"] = environment
            return {"pid": 1}

        with mock.patch.object(api.gateway, "start", start), mock.patch.object(api, "gateways", lambda *a, **k: []):
            started = api.start_gateway("default")
        self.assertFalse(seen["cache_exists"])
        self.assertEqual(started["disk"]["caches"], ["0000000000000001"])
        report = self.scan()
        self.assertEqual(int(seen["environment"]["MOIRAE_KV_CACHE_LIMIT_BYTES"]),
                         int(0.004 * GIB) - (report["total"] - report["cache"]))

    def test_the_window_key_sets_the_quota_and_shows_the_usage(self):
        self.group("0000000000000001", 4, 30, "00000000000000E1")
        state = tui.State(self.root / "home")
        state.scan = {"installations": [{"name": "default", "state": "default"}]}
        state.refresh = lambda force=False: None
        state.read_scan = lambda: None
        screen = mock.MagicMock()
        screen.getmaxyx.return_value = (24, 100)
        for answer, expected in (("", "quota none"), ("0.001", "quota 1.0 MiB"), ("off", "quota none")):
            with mock.patch.object(tui, "_prompt", lambda screen, label, default="": answer):
                tui._act(state, screen, ord("b"))
            self.assertIn("default keeps", state.message)
            self.assertIn(expected, state.message)
        with mock.patch.object(tui, "_prompt", lambda screen, label, default="": "-3"):
            tui._act(state, screen, ord("b"))
        self.assertTrue(state.message.startswith("!"), state.message)
        self.assertIn("allocator: system", tui._settings_line({"settings": {"disk_quota_gib": 2}}))
        self.assertIn("disk quota: 2 GiB", tui._settings_line({"settings": {"disk_quota_gib": 2}}))
        self.assertIn("disk quota: none", tui._settings_line({}))

    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch("sys.stdout", out), mock.patch("sys.stderr", err):
            code = cli.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_the_command_shows_sets_collects_lists_and_restores(self):
        self.group("0000000000000001", 4, 30, "00000000000000E1", history=512)
        code, out, _ = self.run_cli("disk", "default")
        self.assertEqual(code, 0)
        self.assertIn("keeps", out)
        self.assertIn("quota: none", out)
        self.assertEqual(self.run_cli("disk", "default", "--collect")[0], 1, "no quota to collect for")
        self.assertIn("disk quota 0.001 GiB", self.run_cli("disk", "default", "--quota", "0.001")[1])
        code, out, _ = self.run_cli("disk", "default", "--collect", "--dry-run")
        self.assertIn("would remove the KV caches of 1 session(s)", out)
        code, out, _ = self.run_cli("disk", "default", "--collect")
        self.assertEqual(code, 0)
        self.assertIn("remove the KV caches of 1 session(s), archive 1 conversation(s)", out)
        self.assertIn("0000000000000001", self.run_cli("disk", "default", "--archives")[1])
        view = json.loads(self.run_cli("disk", "default", "--json")[1])
        self.assertEqual((view["archived"], view["conversations"]), (1, 0))
        self.assertIn("restored 0000000000000001", self.run_cli("disk", "default", "--restore", "0000000000000001")[1])
        self.assertTrue((self.moirai / "session" / "0000000000000001" / "conversation.json").exists())
        self.assertEqual(self.run_cli("disk", "default", "--restore", "00000000000000AA")[0], 1)
        self.assertIn("disk quota off", self.run_cli("disk", "default", "--quota", "off")[1])


if __name__ == "__main__":
    unittest.main()
