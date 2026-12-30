import io
import json
import os
from pathlib import Path
import select
import socket as sockets
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from dashboard import api, cli, procs, settings, tools, tui  # noqa: E402
from test_dashboard import HomeCase  # noqa: E402

CALL = {"type": "tool_call", "sequence": 1, "time": "2026-11-29T13:40:02-06:00", "call": 3, "conversation": "A" * 16,
        "model": "granite", "tool": "local/echo", "arguments": '{"text":"hi"}', "truncated": False}
RESULT = dict(CALL, type="tool_result", sequence=2, ok=True, seconds=0.1234, result='{"isError":false}')
REASONING = {"type": "reasoning", "sequence": 3, "time": "2026-11-29T13:40:03-06:00",
             "conversation": "A" * 16, "model": "qwen", "text": "Plan it.\nThen read the file."}
ASKED = {"id": "00000000000000A1", "conversation": "A" * 16, "tool": "run_command", "summary": "run: make test",
         "detail": "--- a\n+++ b", "can_suspend": True, "state": "pending", "by": ""}


def wait_for(condition, seconds=5):
    deadline = time.time() + seconds
    while time.time() < deadline:
        if condition():
            return True
        time.sleep(0.02)
    return False


class NativeServer:
    """A gateway's native socket, as far as the dashboard uses it: the questions, answers and the event stream.

    `events` are sent to every subscriber, which is then held until it goes away; with `rounds` (a list of event lists) each
    subscription gets the next round and is closed after it, until the rounds are used up. `refuse` is an error object
    that `events.subscribe` answers instead."""

    def __init__(self, directory, events=(), asked=None, rounds=(), refuse=None):
        self.path = os.path.join(directory, "g.sock")
        self.events, self.rounds, self.refuse = list(events), list(rounds), refuse
        self.approval = dict(asked or ASKED, state="pending")
        self.requests = []
        self.subscriptions = 0
        self.server = sockets.socket(sockets.AF_UNIX, sockets.SOCK_STREAM)
        self.server.bind(self.path)
        self.server.listen(8)
        self.closing = False
        threading.Thread(target=self.accept, daemon=True).start()

    def accept(self):
        while not self.closing:
            try:
                conn, _ = self.server.accept()
            except OSError:
                return
            threading.Thread(target=self.serve, args=(conn,), daemon=True).start()

    @staticmethod
    def send(conn, frame):
        body = json.dumps(frame).encode()
        conn.sendall(struct.pack(">I", len(body)) + body)

    def serve(self, conn):
        try:
            length = struct.unpack(">I", conn.recv(4))[0]
            request = json.loads(conn.recv(length))
            self.requests.append(request)
            if request["op"] == "approval.list":
                self.send(conn, {"ok": True, "approvals": [self.approval] if self.approval["state"] == "pending" else []})
            elif request["op"] == "approval.decide":
                if self.approval["state"] != "pending":
                    self.send(conn, {"ok": False, "error": {"code": "conflict", "message": "already " + self.approval["state"],
                                                             "approval": self.approval}})
                else:
                    state = {"approve": "approved", "deny": "denied"}.get(request["decision"], request["decision"])
                    self.approval = dict(self.approval, state=state, by=request.get("by"))
                    self.send(conn, {"ok": True, "approval": self.approval})
            elif request["op"] == "events.subscribe":
                self.subscriptions += 1
                if self.refuse:
                    self.send(conn, {"ok": False, "error": self.refuse})
                    return
                self.send(conn, {"event": "subscribed"})
                held = not self.rounds
                for event in (self.events if held else self.rounds.pop(0)):
                    self.send(conn, dict(event, event="gateway"))
                if held:
                    conn.recv(1)    # until the client goes away
        except (OSError, ValueError, struct.error):
            pass
        finally:
            conn.close()

    def close(self):
        self.closing = True
        self.server.close()


class FastRetryCase(unittest.TestCase):
    def setUp(self):
        super().setUp()
        patcher = mock.patch.object(tools, "RETRY_SECONDS", 0.05)
        patcher.start()
        self.addCleanup(patcher.stop)


class FormatTest(unittest.TestCase):
    def test_lines(self):
        self.assertEqual(tools.format_event(CALL), '13:40:02 > #3 local/echo {"text":"hi"}')
        self.assertEqual(tools.format_event(dict(CALL, owner="client")),
                         '13:40:02 > client #3 local/echo {"text":"hi"}')
        self.assertEqual(tools.format_event(RESULT), '13:40:02 ok   #3 local/echo 0.12s {"isError":false}')
        self.assertIn("FAIL", tools.format_event(dict(RESULT, ok=False)))
        self.assertEqual(tools.format_event(REASONING),
                         "13:40:03 ~ reasoning [AAAA] Plan it. Then read the file.")
        self.assertEqual(tools.format_event(dict(
                             REASONING, purpose="compaction")),
                         "13:40:03 ~ compaction reasoning [AAAA] Plan it. Then read the file.")
        self.assertTrue(tools.is_tool_event(CALL))
        self.assertTrue(tools.is_tool_event(REASONING))
        compaction = {
            "type": "compaction_progress", "time": "2026-12-01T09:40:00-06:00",
            "conversation": "A" * 16, "phase": "summarizing", "mode": "runs",
            "part": 2, "parts": 5, "tokens": 120, "seconds": 41.2,
        }
        self.assertTrue(tools.is_tool_event(compaction))
        self.assertEqual(tools.format_event(compaction),
                         "09:40:00 compacting AAAAAAAA: summarizing, part 2 of 5 (120 pieces), 41 s")
        usage = {
            "type": "context_usage", "time": "2026-12-01T09:40:01-06:00",
            "conversation": "A" * 16, "model": "qwen", "used_tokens": 131072,
            "context_tokens": 262144, "percent": 50.0,
        }
        self.assertTrue(tools.is_tool_event(usage))
        self.assertEqual(tools.format_event(usage),
                         "09:40:01 context AAAA: 50.0% (131072 / 262144 tokens) qwen")
        self.assertFalse(tools.is_tool_event({"type": "wakeup"}))

    def test_the_proxy_port_comes_from_the_command_or_the_configuration(self):
        self.assertEqual(tools._port_of("python3 -m moirai.proxy --socket /s --port 9001"), ("127.0.0.1", 9001))
        self.assertEqual(tools._port_of("moirai-proxy --host 10.0.0.2 --port 7"), ("10.0.0.2", 7))
        self.assertEqual(tools._port_of("moirai-proxy --host 0.0.0.0 --port 7"), ("127.0.0.1", 7))
        self.assertEqual(tools._port_of("moirai-proxy --config /nowhere.json"), ("127.0.0.1", tools.DEFAULT_PROXY_PORT))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "c.json"
            path.write_text(json.dumps({"host": "127.0.0.2", "port": 8123}))
            self.assertEqual(tools._port_of("python -m moirai.proxy --config %s" % path), ("127.0.0.2", 8123))
            self.assertEqual(tools._port_of("python -m moirai.proxy --config %s --port 5" % path), ("127.0.0.2", 5))


class NativeToolsTest(FastRetryCase):
    def setUp(self):
        super().setUp()
        self.directory = tempfile.TemporaryDirectory(prefix="ad-")
        self.addCleanup(self.directory.cleanup)

    def server(self, **options):
        server = NativeServer(self.directory.name, **options)
        self.addCleanup(server.close)
        return server, "unix:" + server.path

    def test_the_socket_comes_from_the_command_or_the_configuration(self):
        root = "/m/.moirai"
        self.assertIsNone(tools._socket_of("/x/moirai --config /nowhere.json", root))
        self.assertEqual(tools._socket_of("moirai --socket /s/g.sock", root), "/s/g.sock")
        self.assertEqual(tools._socket_of("moirai --config c.json --socket", root), "/m/.moirai/run/moirai.sock")
        path = os.path.join(self.directory.name, "c.json")
        for value, expected in (("default", "/m/.moirai/run/moirai.sock"), ("/c/g.sock", "/c/g.sock"), (None, None)):
            Path(path).write_text(json.dumps({"socket": value} if value else {}))
            self.assertEqual(tools._socket_of("moirai --config %s" % path, root), expected)
        with mock.patch.dict(os.environ, {"MYTH_OF_ER_HOME": "/h"}):
            self.assertEqual(tools._socket_of("moirai --socket ~/.moirai/run/x.sock", root), "/h/.moirai/run/x.sock")

    def test_gateways_are_their_pid_socket_and_target_and_the_default_socket_when_none_is_named(self):
        def node(pid, kind, command):
            return {"pid": pid, "kind": kind, "command": command, "children": []}

        configured = Path(self.directory.name) / "gateway.json"
        configured.write_text(json.dumps({
            "socket": "default",
            "default_model": "granite-4.2-30b-512k-q4_k_m",
        }))
        qwen = node(5, "engine", "qwen3_5_backend --session-id 0123456789ABCDEF")
        qwen.update(model="qwen3.8-27b", precision="q4_k_m")
        first = node(4, "gateway",
                     "/m/.moirai/bin/moirai --config %s --socket /s/g.sock" % configured)
        first.update(default_model="granite-4.2-30b-512k-q4_k_m", children=[qwen])
        roots = [node(9, "gateway", "/m/.moirai/bin/moirai --config /nowhere.json"),
                 first,
                 node(6, "proxy", "python3 -m moirai.proxy --socket /s/g.sock --port 8888")]
        paths = {"moirae": "/m/.moirae", "moirai": "/m/.moirai"}
        with mock.patch.object(tools.procs, "snapshot", return_value={"default": {"roots": roots}}):
            self.assertEqual(tools.gateways("default", paths), [
                {"pid": 4, "socket": "/s/g.sock", "target": "unix:/s/g.sock",
                 "model": "qwen3.8-27b", "precision": "q4_k_m",
                 "default_model": "granite-4.2-30b-512k-q4_k_m"},
                {"pid": 9, "socket": "/m/.moirai/run/moirai.sock",
                 "target": "unix:/m/.moirai/run/moirai.sock",
                 "model": None, "precision": None, "default_model": None}])
            self.assertEqual([item["port"] for item in tools.proxies("default", paths)], [8888])

    def test_engine_model_comes_from_its_session_metadata(self):
        session = Path(self.directory.name) / "session" / "0123456789ABCDEF"
        session.mkdir(parents=True)
        metadata = bytearray(296)
        metadata[:8] = b"MOIRAE01"
        struct.pack_into("<II", metadata, 8, 4, 296)
        metadata[200:200 + len(b"qwen3.8-27b\0")] = b"qwen3.8-27b\0"
        metadata[264:264 + len(b"q4_k_m\0")] = b"q4_k_m\0"
        (session / "context.meta").write_bytes(metadata)
        self.assertEqual(
            procs._engine_model(
                "qwen3_5_backend --session-id 0123456789ABCDEF",
                self.directory.name),
            ("qwen3.8-27b", "q4_k_m"))

    def test_events_target(self):
        self.assertEqual(tools.events_target("unix:/s/g.sock"), "unix:/s/g.sock")
        self.assertEqual(tools.events_target("/s/g.sock"), "unix:/s/g.sock", "a bare path is a socket")
        self.assertEqual(tools.events_target("unix:/s/g.sock", "abcdef0123456789"),
                         "unix:/s/g.sock?conversation=ABCDEF0123456789")
        with self.assertRaisesRegex(tools.FeedError, "16 hexadecimal"):
            tools.events_target("unix:/s/g.sock", "nope")
        with self.assertRaisesRegex(tools.FeedError, "named by its socket"):
            tools.events_target("http://127.0.0.1:8888")

    def test_the_questions_are_listed_and_answered_through_the_socket(self):
        server, target = self.server()
        self.assertEqual(tools.list_approvals(target), [server.approval])
        done = tools.answer_approval(target, ASKED["id"].lower(), "suspend")
        self.assertEqual((done["state"], done["by"]), ("suspend", "dashboard"))
        self.assertEqual(server.requests[-1]["id"], ASKED["id"])
        with self.assertRaisesRegex(tools.FeedError, "conflict: already suspend"):
            tools.answer_approval(target, ASKED["id"], "deny")    # too late: the first answer won
        with self.assertRaisesRegex(tools.FeedError, "approve, deny or suspend"):
            tools.answer_approval(target, ASKED["id"], "maybe")
        with self.assertRaisesRegex(tools.FeedError, "16 hexadecimal"):
            tools.answer_approval(target, "nope", "approve")
        with self.assertRaisesRegex(tools.FeedError, "cannot reach"):
            tools.list_approvals("unix:" + os.path.join(self.directory.name, "nobody.sock"))

    def test_native_admin_approval_core(self):
        server, _ = self.server()
        binary = Path(__file__).resolve().parents[1] / "build" / "ananke-admin"

        def call(*args):
            return subprocess.run([str(binary), "approvals", "--socket", server.path, "--json", *args],
                                  text=True, capture_output=True, timeout=15)

        listed = call()
        self.assertEqual(listed.returncode, 0, listed.stderr)
        self.assertEqual(json.loads(listed.stdout)["approvals"], [server.approval])
        decided = call("--approve", ASKED["id"].lower())
        self.assertEqual(decided.returncode, 0, decided.stderr)
        self.assertEqual(json.loads(decided.stdout)["approval"]["state"], "approved")
        self.assertEqual(server.requests[-1]["id"], ASKED["id"])
        self.assertEqual(server.requests[-1]["by"], "dashboard")
        conflict = call("--deny", ASKED["id"])
        self.assertNotEqual(conflict.returncode, 0)
        self.assertIn("conflict: already approved", conflict.stderr)
        invalid = call("--suspend", "not-an-id")
        self.assertNotEqual(invalid.returncode, 0)
        self.assertIn("16 hexadecimal", invalid.stderr)

    def test_approval_socket_fallback_when_admin_unavailable(self):
        server, target = self.server()
        with mock.patch.object(tools, "native_admin", return_value=None):
            self.assertEqual(tools.list_approvals(target), [server.approval])
            self.assertEqual(tools.answer_approval(target, ASKED["id"], "deny")["state"], "denied")

    def test_native_admin_rejects_bad_gateway_frames(self):
        binary = Path(__file__).resolve().parents[1] / "build" / "ananke-admin"
        wrong_shape = b'{"ok":true,"approvals":{}}'
        for index, frame in enumerate((struct.pack(">I", 0), struct.pack(">I", 32 * 1024 * 1024 + 1),
                                       struct.pack(">I", 2) + b"{}",
                                       struct.pack(">I", len(wrong_shape)) + wrong_shape)):
            with self.subTest(frame=index):
                path = os.path.join(self.directory.name, "bad%d.sock" % index)
                listener = sockets.socket(sockets.AF_UNIX, sockets.SOCK_STREAM)
                listener.bind(path)
                listener.listen(1)

                def serve():
                    conn, _ = listener.accept()
                    with conn:
                        header = b""
                        while len(header) < 4:
                            header += conn.recv(4 - len(header))
                        remaining = struct.unpack(">I", header)[0]
                        while remaining:
                            remaining -= len(conn.recv(remaining))
                        conn.sendall(frame)
                    listener.close()

                thread = threading.Thread(target=serve)
                thread.start()
                result = subprocess.run([str(binary), "approvals", "--socket", path, "--json"],
                                        text=True, capture_output=True, timeout=15)
                thread.join(5)
                self.assertFalse(thread.is_alive())
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertTrue(result.stderr)

    def test_native_approvals_tui_answers_without_python_backend(self):
        server, _ = self.server(asked=dict(ASKED, detail="diff\n\x1b]0;bad\x07"))
        binary = Path(__file__).resolve().parents[1] / "build" / "ananke-approvals"
        master, slave = os.openpty()
        env = dict(os.environ, TERM="xterm")
        try:
            process = subprocess.Popen([str(binary), "--socket", server.path], stdin=slave, stdout=slave,
                                       stderr=slave, env=env)
        finally:
            os.close(slave)
        output = bytearray()

        def wait_output(needle):
            deadline = time.monotonic() + 8
            while needle not in output and time.monotonic() < deadline:
                ready, _, _ = select.select([master], [], [], 0.1)
                if ready:
                    try:
                        chunk = os.read(master, 8192)
                    except OSError:
                        break
                    if not chunk:
                        break
                    output.extend(chunk)
            self.assertIn(needle, output)

        try:
            wait_output(b"run: make test")
            os.write(master, b"y")
            wait_output(b"Answered")
            os.write(master, b"q")
            deadline = time.monotonic() + 8
            while process.poll() is None and time.monotonic() < deadline:
                ready, _, _ = select.select([master], [], [], 0.1)
                if ready:
                    try:
                        output.extend(os.read(master, 8192))
                    except OSError:
                        break
            self.assertEqual(process.wait(timeout=1), 0)
            self.assertEqual(server.approval["state"], "approved")
            self.assertEqual(server.approval["by"], "dashboard")
            self.assertNotIn(b"\x1b]0;bad", output)
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            os.close(master)

    def test_the_feed_follows_the_socket(self):
        later = dict(ASKED, id="00000000000000B2", type="approval_request", approval="00000000000000B2", sequence=1,
                     time="2026-11-30T13:40:02-06:00")
        wakeup = {"type": "wakeup", "sequence": 3}
        server, target = self.server(events=[CALL, wakeup, RESULT, later,
                                             {"type": "compaction_progress", "sequence": 4, "conversation": "A" * 16,
                                              "phase": "summarizing"}])
        feed = tools.ToolFeed(target)
        feed.start()
        self.addCleanup(feed.stop)
        self.assertTrue(wait_for(lambda: len(feed.snapshot()[0]) == 3))
        self.assertEqual(feed.snapshot()[1], "connected")
        self.assertEqual([event["type"] for event in feed.snapshot()[0]], ["tool_call", "tool_result", "approval_request"])
        self.assertNotIn("event", feed.snapshot()[0][0], "the frame's own marker is not part of the event")
        self.assertEqual(sorted(item["id"] for item in feed.pending()), [ASKED["id"], "00000000000000B2"])
        self.assertEqual(len(feed.compacting()), 1)
        feed.stop()
        feed.join(5)
        self.assertFalse(feed.is_alive(), "stopping wakes the reader")

    def test_the_feed_reconnects_and_stops_promptly(self):
        server, target = self.server(rounds=[[CALL], [RESULT]])
        feed = tools.ToolFeed(target)
        feed.start()
        self.assertTrue(wait_for(lambda: len(feed.snapshot()[0]) == 2), feed.snapshot())
        self.assertTrue(wait_for(lambda: server.subscriptions >= 3))    # the third is held open
        started = time.time()
        feed.stop()
        feed.join(timeout=5)
        self.assertFalse(feed.is_alive())
        self.assertLess(time.time() - started, 3)

    def test_the_feed_keeps_the_questions_that_wait(self):
        later = dict(ASKED, id="00000000000000B2", type="approval_request", approval="00000000000000B2", sequence=1,
                     time="2026-11-30T13:40:02-06:00")
        answered = {"type": "approval_decided", "sequence": 2, "conversation": "A" * 16, "approval": ASKED["id"],
                    "state": "approved", "by": "terminal", "time": "2026-11-30T13:40:09-06:00"}
        _, target = self.server(events=[later, answered])
        feed = tools.ToolFeed(target)
        feed.start()
        self.addCleanup(feed.stop)
        self.assertTrue(wait_for(lambda: [i["id"] for i in feed.pending()] == ["00000000000000B2"]))    # A1 is answered
        lines = [tools.format_event(event) for event in feed.snapshot()[0]]
        self.assertIn("asks 00000000000000B2 run_command run: make test  (can suspend the model)", lines[0])
        self.assertIn("answered 00000000000000A1: approved by terminal", lines[1])

    def test_the_feed_keeps_the_compactions_that_go_on_until_they_end(self):
        def step(phase, **more):
            return dict({"type": "compaction_progress", "conversation": "A" * 16, "mode": "runs", "part": 1,
                         "parts": 2, "seconds": 3.0, "time": "2026-12-01T09:40:00-06:00", "phase": phase}, **more)
        feed = tools.ToolFeed("unix:/nowhere.sock")
        feed._handle("compaction_progress", dict(step("summarizing", tokens=10), sequence=1))
        feed._handle("compaction_progress", dict(step("starting"), sequence=2))
        self.assertEqual([event["phase"] for event in feed.compacting()], ["starting"], "the latest of the conversation")
        self.assertEqual(feed.snapshot()[0], [], "they are not tool calls")
        feed._handle("compaction_progress", dict(step("done"), sequence=3))
        self.assertEqual(feed.compacting(), [])
        feed._handle("compaction_progress", dict(step("summarizing"), sequence=4))
        feed._handle("compaction_progress", dict(step("failed"), sequence=5))
        self.assertEqual(feed.compacting(), [])
        self.assertEqual(tools.format_compaction(step("reading")), "compacting AAAAAAAA: the new session reads the summary, 3 s")

    def test_the_feed_keeps_the_latest_context_usage(self):
        feed = tools.ToolFeed("unix:/nowhere.sock")
        first = {"type": "context_usage", "conversation": "A" * 16,
                 "used_tokens": 100, "context_tokens": 1000, "percent": 10}
        second = dict(first, used_tokens=500, percent=50, sequence=2)
        feed._handle("context_usage", dict(first, sequence=1))
        feed._handle("context_usage", second)
        self.assertEqual(feed.latest_context(), second)
        self.assertEqual(feed.snapshot()[0], [], "context usage is a status, not a tool call")

    def test_a_refusal_says_why(self):
        _, target = self.server(refuse={"code": "unsupported", "message": "no events here"})
        feed = tools.ToolFeed(target)
        feed.start()
        self.addCleanup(feed.stop)
        self.assertTrue(wait_for(lambda: "refused: no events here" in feed.snapshot()[1]), feed.snapshot())

    def test_the_feed_says_when_there_is_no_socket(self):
        feed = tools.ToolFeed("unix:" + os.path.join(self.directory.name, "nobody.sock"))
        feed.start()
        self.addCleanup(feed.stop)
        self.assertTrue(wait_for(lambda: feed.snapshot()[1].startswith("not connected")), feed.snapshot())

    def test_the_command_line_lists_answers_and_follows_through_the_socket(self):
        server, target = self.server(events=[CALL, RESULT])
        out = io.StringIO()
        with mock.patch("sys.stdout", out):
            self.assertEqual(cli.main(["approvals", "default", "--url", target]), 0)
        text = out.getvalue()
        self.assertIn("00000000000000A1 run_command run: make test", text)
        self.assertIn("[can suspend the model]", text)
        self.assertIn("    +++ b", text)    # what the call would do
        out = io.StringIO()
        with mock.patch("sys.stdout", out):
            self.assertEqual(cli.main(["approvals", "default", "--url", target, "--approve", ASKED["id"]]), 0)
            cli.main(["approvals", "default", "--url", target])
        self.assertIn("00000000000000A1: approved", out.getvalue())
        self.assertIn("no question is waiting", out.getvalue())
        with mock.patch("sys.stderr", io.StringIO()) as err:
            self.assertEqual(cli.main(["approvals", "default", "--url", target, "--deny", ASKED["id"]]), 1)
        self.assertIn("already approved", err.getvalue())
        out = io.StringIO()
        with mock.patch("sys.stdout", out), mock.patch("sys.stderr", io.StringIO()):
            self.assertEqual(cli.main(["tools", "default", "--url", target, "--json", "--count", "2"]), 0)
        self.assertEqual([json.loads(line)["type"] for line in out.getvalue().splitlines()], ["tool_call", "tool_result"])


class DisplaySettingTest(HomeCase):
    def test_the_option_is_kept_beside_the_mcp_selection(self):
        self.assertFalse(settings.load("default")["display"]["tool_calls"])
        settings.set_builtin("default", {"clock": True}, force=True)
        settings.set_display("default", True)
        state = settings.load("default")
        self.assertTrue(state["display"]["tool_calls"])
        self.assertTrue(state["builtin_mcp"]["clock"])
        settings.set_builtin("default", {"reflection": True}, force=True)
        self.assertTrue(settings.load("default")["display"]["tool_calls"])       # saving the MCP selection keeps it
        self.assertTrue(settings.summary("default")["tool_calls"])
        settings.set_display("default", False)
        self.assertTrue(settings.load("default")["managed"])
        self.assertFalse(settings.summary("default")["tool_calls"])
        self.assertEqual(settings.summary("default")["allocator"], "system")

    def test_the_option_alone_does_not_choose_an_mcp_selection(self):
        settings.set_display("default", True)
        self.assertFalse(settings.load("default")["managed"])
        self.assertNotIn("MOIRAI_BUILTIN_MCP", settings.environment("default", Path("/a"), Path("/b")))


class CliToolsTest(FastRetryCase, HomeCase):
    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch("sys.stdout", out), mock.patch("sys.stderr", err):
            code = cli.main(list(args))
        return code, out.getvalue(), err.getvalue()

    def server(self, **options):
        server = NativeServer(str(self.root), **options)
        self.addCleanup(server.close)
        return server, "unix:" + server.path

    def test_display_and_follow(self):
        self.assertEqual(self.run_cli("display", "default", "on")[0], 0)
        self.assertTrue(settings.load("default")["display"]["tool_calls"])
        _, target = self.server(events=[CALL, RESULT])
        code, out, err = self.run_cli("tools", "default", "--url", target, "--count", "2")
        self.assertEqual(code, 0)
        self.assertEqual(out.splitlines(), [tools.format_event(CALL), tools.format_event(RESULT)])
        self.assertIn("following " + target, err)

    def test_follow_options(self):
        server, target = self.server(events=[CALL])
        code, out, _ = self.run_cli("tools", "default", "--url", target, "--json", "--count", "1",
                                    "--conversation", "aaaaaaaaaaaaaaaa")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["tool"], "local/echo")
        self.assertEqual(server.requests[0], {"v": 1, "op": "events.subscribe", "conversation": "AAAAAAAAAAAAAAAA"})
        self.assertEqual(self.run_cli("tools", "default", "--url", "unix:" + str(self.root / "nobody.sock"))[0], 1)
        self.assertEqual(self.run_cli("tools", "default", "--url", "http://127.0.0.1:1")[0], 1)
        self.assertEqual(self.run_cli("tools", "default", "--url", target, "--conversation", "nope")[0], 1)

    def test_without_a_gateway(self):
        with mock.patch.object(api.tools, "gateways", return_value=[]):
            code, _, err = self.run_cli("tools", "default")
        self.assertEqual(code, 1)
        self.assertIn("no gateway is running", err)


class TuiToolsTest(HomeCase):
    def state(self):
        state = tui.State(self.root)
        state.scan = {"installations": [{
            "name": "default", "state": "default", "path": "/m", "cloned_from": "",
            "settings": {"prompt": False, "managed": False, "builtin_mcp": [], "tool_calls": True},
            "moirae": None, "moirai": None}]}
        return state

    def test_tool_calls_are_listed_under_the_processes(self):
        state = self.state()
        state.feed = mock.Mock()
        state.feed.snapshot.return_value = ([CALL, dict(RESULT, ok=False)], "connected")
        state.feed.compacting.return_value = [{"type": "compaction_progress", "conversation": "ABCDEF0123456789",
                                               "phase": "summarizing", "mode": "runs", "part": 2, "parts": 5,
                                               "tokens": 120, "seconds": 41.2}]
        state.feed.latest_context.return_value = {
            "type": "context_usage", "conversation": "ABCDEF0123456789", "model": "qwen",
            "used_tokens": 131072, "context_tokens": 262144, "percent": 50.0,
        }
        text = "\n".join(t for t, _ in tui.render(state, 110, 30))
        self.assertIn("context 6789: 50.0% (131072 / 262144 tokens) qwen", text)
        self.assertIn("compacting ABCDEF01: summarizing, part 2 of 5 (120 pieces), 41 s", text)
        self.assertIn("model activity (connected)", text)
        self.assertIn("> #3 local/echo", text)
        self.assertIn("FAIL", text)
        self.assertIn("live activity: shown", text)
        state.feed = None
        state.feed_note = "no gateway is running against default"
        self.assertIn("model activity (no gateway is running against default)",
                      "\n".join(t for t, _ in tui.render(state, 110, 30)))
        state.scan["installations"][0]["settings"]["tool_calls"] = False
        self.assertNotIn("model activity (", "\n".join(t for t, _ in tui.render(state, 110, 30)))
        self.assertIn("t activity", tui.render(state, 100, 30)[-2][0])

    def test_the_feed_follows_the_gateway_and_the_option(self):
        state = self.state()
        started = []

        class Feed:
            def __init__(self, target):
                self.target, self.stopped = target, False
                started.append(self)

            def start(self):
                pass

            def stop(self):
                self.stopped = True

        def gateways(path):
            return [{"pid": 1, "socket": path, "target": "unix:" + path}]

        with mock.patch.object(tui.tools, "ToolFeed", Feed), mock.patch.object(api, "gateways", return_value=gateways("/s/a")):
            state.sync_feed()
            state.sync_feed()
            self.assertEqual([f.target for f in started], ["unix:/s/a"])      # one connection, not two
            with mock.patch.object(api, "gateways", return_value=gateways("/s/b")):
                state.sync_feed()
            self.assertTrue(started[0].stopped)
            self.assertEqual(started[1].target, "unix:/s/b")
            state.scan["installations"][0]["settings"]["tool_calls"] = False
            state.sync_feed()
            self.assertTrue(started[1].stopped)
            self.assertIsNone(state.feed)
        with mock.patch.object(api, "gateways", return_value=[]):
            state.scan["installations"][0]["settings"]["tool_calls"] = True
            state.sync_feed()
            self.assertIn("no gateway", state.feed_note)
            self.assertIsNone(state.feed)

    def test_the_terminal_view_lists_and_answers(self):
        server = NativeServer(str(self.root))
        self.addCleanup(server.close)
        running = [{"pid": 1, "socket": server.path, "target": "unix:" + server.path}]
        binary = Path(__file__).resolve().parents[1] / "build" / "ananke-admin"
        with mock.patch.object(api, "gateways", return_value=running), \
             mock.patch.object(tools, "native_admin", return_value=str(binary)), \
             mock.patch.object(tools, "_native_call", side_effect=AssertionError("unexpected Python fallback")):
            state = tui.State(self.root)
            state.scan = api.snapshot(self.root, with_processes=False)
            state.selected = 0
            tui._read_approvals(state)
            state.view = "approvals"
            screen = "\n".join(text for text, _ in tui.render(state, 100, 30))
            self.assertIn("run: make test", screen)
            self.assertIn("+++ b", screen)
            tui._answer_approval(state, "approve")
        self.assertIn("00000000000000A1: approved", state.message)
        self.assertEqual(state.approvals, [])

    def test_every_key_the_main_view_handles_is_one_the_loop_sends_it(self):
        import inspect
        import re
        handled = set(re.findall(r'ord\("(.)"\)', inspect.getsource(tui._act)))
        self.assertEqual(handled, {chr(key) for key in tui.ACT_KEYS})


if __name__ == "__main__":
    unittest.main()
