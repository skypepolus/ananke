import http.server
import io
import json
import os
from pathlib import Path
import sys
import threading
import time
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from dashboard import api, cli, settings, tools, tui  # noqa: E402
from test_dashboard import HomeCase  # noqa: E402

CALL = {"type": "tool_call", "sequence": 1, "time": "2026-11-29T13:40:02-06:00", "call": 3, "conversation": "A" * 16,
        "model": "granite", "tool": "local/echo", "arguments": '{"text":"hi"}', "truncated": False}
RESULT = dict(CALL, type="tool_result", sequence=2, ok=True, seconds=0.1234, result='{"isError":false}')


def frames(*events):
    out = [": moirai events\n\n"]
    for event in events:
        out.append("id: %d\nevent: %s\ndata: %s\n\n" % (event["sequence"], event["type"], json.dumps(event)))
    return "".join(out).encode()


class EventServer:
    """Serves GET /v1/moirai/events like a gateway: `rounds` is a list of byte strings, one per connection."""

    def __init__(self, rounds, hold=0.0, status=200):
        self.rounds, self.hold, self.status = list(rounds), hold, status
        self.connections = 0
        self.requests = []
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path == "/v1/moirai/approvals":    # the feed asks which questions wait, apart from the stream
                    data = b'{"approvals": []}'
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                outer.requests.append((self.path, self.headers.get("Authorization")))
                outer.connections += 1
                if outer.status != 200:
                    self.send_response(outer.status)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                body = outer.rounds.pop(0) if outer.rounds else b": nothing\n\n"
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                try:
                    self.wfile.write(body)
                    self.wfile.flush()
                    time.sleep(outer.hold)
                except OSError:
                    pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = "http://127.0.0.1:%d" % self.server.server_port
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def wait_for(condition, seconds=5):
    deadline = time.time() + seconds
    while time.time() < deadline:
        if condition():
            return True
        time.sleep(0.02)
    return False


class StreamTest(unittest.TestCase):
    def test_parse_stream_reads_events_and_skips_comments(self):
        text = frames(CALL, RESULT).decode() + ": keepalive\n\nevent: broken\ndata: {nope\n\n"
        parsed = list(tools.parse_stream(io.StringIO(text)))
        self.assertEqual([(name, data["call"]) for name, data in parsed], [("tool_call", 3), ("tool_result", 3)])
        self.assertEqual(list(tools.parse_stream([b"data: {\"type\": \"x\"}\n", b"\n"])), [("x", {"type": "x"})])

    def test_lines(self):
        self.assertEqual(tools.format_event(CALL), '13:40:02 > #3 local/echo {"text":"hi"}')
        self.assertEqual(tools.format_event(RESULT), '13:40:02 ok   #3 local/echo 0.12s {"isError":false}')
        self.assertIn("FAIL", tools.format_event(dict(RESULT, ok=False)))
        self.assertTrue(tools.is_tool_event(CALL))
        self.assertFalse(tools.is_tool_event({"type": "wakeup"}))

    def test_the_port_comes_from_the_command_or_the_configuration(self):
        self.assertEqual(tools._port_of("/x/moirai --config c.json --port 9001"), ("127.0.0.1", 9001))
        self.assertEqual(tools._port_of("moirai --host 10.0.0.2 --port 7"), ("10.0.0.2", 7))
        self.assertEqual(tools._port_of("moirai --host 0.0.0.0 --port 7"), ("127.0.0.1", 7))
        self.assertEqual(tools._port_of("moirai --config /nowhere.json"), ("127.0.0.1", tools.DEFAULT_PORT))
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "c.json"
            path.write_text(json.dumps({"host": "127.0.0.2", "port": 8123}))
            self.assertEqual(tools._port_of("python -m moirai --config %s" % path), ("127.0.0.2", 8123))
            self.assertEqual(tools._port_of("python -m moirai --config %s --port 5" % path), ("127.0.0.2", 5))

    def test_events_url(self):
        self.assertEqual(tools.events_url("http://h:1/"), "http://h:1/v1/moirai/events")
        self.assertTrue(tools.events_url("http://h:1", "abcdef0123456789").endswith("?conversation=ABCDEF0123456789"))
        with self.assertRaises(tools.FeedError):
            tools.events_url("http://h:1", "nope")


class NativeServer:
    """A gateway's native socket, as far as the dashboard uses it: the questions, answers and the event stream."""

    def __init__(self, directory, events=(), asked=None):
        import socket as sockets
        import struct
        self.sockets, self.struct = sockets, struct
        self.path = os.path.join(directory, "g.sock")
        self.events = list(events)
        self.approval = dict(asked or ASKED, state="pending")
        self.requests = []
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

    def send(self, conn, frame):
        body = json.dumps(frame).encode()
        conn.sendall(self.struct.pack(">I", len(body)) + body)

    def serve(self, conn):
        try:
            length = self.struct.unpack(">I", conn.recv(4))[0]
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
                self.send(conn, {"event": "subscribed"})
                for event in self.events:
                    self.send(conn, dict(event, event="gateway"))
                conn.recv(1)    # until the client goes away
        except (OSError, ValueError, self.struct.error):
            pass
        finally:
            conn.close()

    def close(self):
        self.closing = True
        self.server.close()


class NativeToolsTest(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.directory = tempfile.TemporaryDirectory(prefix="ad-")
        self.addCleanup(self.directory.cleanup)
        patcher = mock.patch.object(tools, "RETRY_SECONDS", 0.05)
        patcher.start()
        self.addCleanup(patcher.stop)

    def server(self, **options):
        server = NativeServer(self.directory.name, **options)
        self.addCleanup(server.close)
        return server, "unix:" + server.path

    def test_the_socket_comes_from_the_command_or_the_configuration(self):
        root = "/m/.moirai"
        self.assertIsNone(tools._socket_of("/x/moirai --config /nowhere.json --port 9", root))
        self.assertEqual(tools._socket_of("moirai --socket /s/g.sock --port 9", root), "/s/g.sock")
        self.assertEqual(tools._socket_of("moirai --port 9 --socket", root), "/m/.moirai/run/moirai.sock")
        self.assertEqual(tools._socket_of("moirai --socket --port 9", root), "/m/.moirai/run/moirai.sock")
        path = os.path.join(self.directory.name, "c.json")
        for value, expected in (("default", "/m/.moirai/run/moirai.sock"), ("/c/g.sock", "/c/g.sock"), (None, None)):
            Path(path).write_text(json.dumps({"socket": value} if value else {}))
            self.assertEqual(tools._socket_of("moirai --config %s" % path, root), expected)
        with mock.patch.dict(os.environ, {"MYTH_OF_ER_HOME": "/h"}):
            self.assertEqual(tools._socket_of("moirai --socket ~/.moirai/run/x.sock", root), "/h/.moirai/run/x.sock")

    def test_events_url_of_a_socket(self):
        self.assertEqual(tools.events_url("unix:/s/g.sock"), "unix:/s/g.sock")
        self.assertEqual(tools.events_url("unix:/s/g.sock", "abcdef0123456789"), "unix:/s/g.sock?conversation=ABCDEF0123456789")

    def test_the_questions_are_listed_and_answered_through_the_socket(self):
        server, target = self.server()
        self.assertEqual(tools.list_approvals(target), [server.approval])
        done = tools.answer_approval(target, ASKED["id"].lower(), "suspend")
        self.assertEqual((done["state"], done["by"]), ("suspend", "dashboard"))
        self.assertEqual(server.requests[-1]["id"], ASKED["id"])
        with self.assertRaisesRegex(tools.FeedError, "conflict: already suspend"):
            tools.answer_approval(target, ASKED["id"], "deny")
        with self.assertRaisesRegex(tools.FeedError, "cannot reach"):
            tools.list_approvals("unix:" + os.path.join(self.directory.name, "nobody.sock"))

    def test_the_feed_follows_the_socket(self):
        later = dict(ASKED, id="00000000000000B2", type="approval_request", approval="00000000000000B2", sequence=1,
                     time="2026-11-30T13:40:02-06:00")
        server, target = self.server(events=[CALL, RESULT, later,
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

    def test_the_feed_says_when_there_is_no_socket(self):
        feed = tools.ToolFeed("unix:" + os.path.join(self.directory.name, "nobody.sock"))
        feed.start()
        self.addCleanup(feed.stop)
        self.assertTrue(wait_for(lambda: feed.snapshot()[1].startswith("not connected")))

    def test_the_command_line_lists_answers_and_follows_through_the_socket(self):
        server, target = self.server(events=[CALL, RESULT])
        out = io.StringIO()
        with mock.patch("sys.stdout", out):
            self.assertEqual(cli.main(["approvals", "default", "--url", target]), 0)
            self.assertEqual(cli.main(["approvals", "default", "--url", target, "--approve", ASKED["id"]]), 0)
        self.assertIn("00000000000000A1 run_command run: make test", out.getvalue())
        self.assertIn("00000000000000A1: approved", out.getvalue())
        out = io.StringIO()
        with mock.patch("sys.stdout", out), mock.patch("sys.stderr", io.StringIO()):
            self.assertEqual(cli.main(["tools", "default", "--url", target, "--json", "--count", "2"]), 0)
        self.assertEqual([json.loads(line)["type"] for line in out.getvalue().splitlines()], ["tool_call", "tool_result"])


class FeedTest(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(tools, "RETRY_SECONDS", 0.05)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_collects_tool_events_and_reports_its_state(self):
        server = EventServer([frames(CALL, {"type": "wakeup", "sequence": 3}, RESULT)], hold=2)
        self.addCleanup(server.close)
        feed = tools.ToolFeed(server.url + "/v1/moirai/events", token="secret")
        feed.start()
        self.addCleanup(feed.stop)
        self.assertTrue(wait_for(lambda: len(feed.snapshot()[0]) == 2))
        events, status = feed.snapshot()
        self.assertEqual([e["type"] for e in events], ["tool_call", "tool_result"])    # the wake-up is not shown
        self.assertEqual(status, "connected")
        self.assertEqual(server.requests[0][1], "Bearer secret")

    def test_it_reconnects_and_stops_promptly(self):
        server = EventServer([frames(CALL), frames(RESULT)], hold=0.2)
        self.addCleanup(server.close)
        feed = tools.ToolFeed(server.url + "/v1/moirai/events")
        feed.start()
        self.assertTrue(wait_for(lambda: len(feed.snapshot()[0]) == 2), feed.snapshot())
        self.assertGreaterEqual(server.connections, 2)
        server.hold = 30
        server.rounds = [b": quiet\n\n"]
        wait_for(lambda: server.connections >= 3)
        started = time.time()
        feed.stop()
        feed.join(timeout=5)
        self.assertFalse(feed.is_alive())
        self.assertLess(time.time() - started, 3)

    def test_a_refusal_says_why(self):
        server = EventServer([], status=401)
        self.addCleanup(server.close)
        feed = tools.ToolFeed(server.url + "/v1/moirai/events")
        feed.start()
        self.addCleanup(feed.stop)
        self.assertTrue(wait_for(lambda: "bearer token" in feed.snapshot()[1]), feed.snapshot())

    def test_no_gateway_listening(self):
        feed = tools.ToolFeed("http://127.0.0.1:1/v1/moirai/events")
        feed.start()
        self.addCleanup(feed.stop)
        self.assertTrue(wait_for(lambda: feed.snapshot()[1].startswith("not connected")), feed.snapshot())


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

    def test_the_option_alone_does_not_choose_an_mcp_selection(self):
        settings.set_display("default", True)
        self.assertFalse(settings.load("default")["managed"])
        self.assertNotIn("MOIRAI_BUILTIN_MCP", settings.environment("default", Path("/a"), Path("/b")))


class CliToolsTest(HomeCase):
    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch("sys.stdout", out), mock.patch("sys.stderr", err):
            code = cli.main(list(args))
        return code, out.getvalue(), err.getvalue()

    def test_display_and_follow(self):
        self.assertEqual(self.run_cli("display", "default", "on")[0], 0)
        self.assertTrue(settings.load("default")["display"]["tool_calls"])
        server = EventServer([frames(CALL, RESULT)], hold=0.5)
        self.addCleanup(server.close)
        code, out, err = self.run_cli("tools", "default", "--url", server.url, "--count", "2")
        self.assertEqual(code, 0)
        self.assertEqual(out.splitlines(), [tools.format_event(CALL), tools.format_event(RESULT)])
        self.assertIn("following " + server.url, err)

    def test_follow_options(self):
        server = EventServer([frames(CALL), frames(CALL)], hold=0.3)
        self.addCleanup(server.close)
        with mock.patch.dict(os.environ, {"MY_TOKEN": "tok"}):
            code, out, _ = self.run_cli("tools", "default", "--url", server.url, "--json", "--count", "1",
                                        "--conversation", "aaaaaaaaaaaaaaaa", "--token-env", "MY_TOKEN")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["tool"], "local/echo")
        self.assertEqual(server.requests[0], ("/v1/moirai/events?conversation=AAAAAAAAAAAAAAAA", "Bearer tok"))
        self.assertEqual(self.run_cli("tools", "default", "--url", server.url, "--token-env", "UNSET_TOKEN_VAR")[0], 1)
        self.assertEqual(self.run_cli("tools", "default", "--url", "http://127.0.0.1:1")[0], 1)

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
        text = "\n".join(t for t, _ in tui.render(state, 110, 30))
        self.assertIn("compacting ABCDEF01: summarizing, part 2 of 5 (120 pieces), 41 s", text)
        self.assertIn("tool calls (connected)", text)
        self.assertIn("> #3 local/echo", text)
        self.assertIn("FAIL", text)
        self.assertIn("tool calls: shown", text)
        state.feed = None
        state.feed_note = "no gateway is running against default"
        self.assertIn("tool calls (no gateway is running against default)",
                      "\n".join(t for t, _ in tui.render(state, 110, 30)))
        state.scan["installations"][0]["settings"]["tool_calls"] = False
        self.assertNotIn("tool calls (", "\n".join(t for t, _ in tui.render(state, 110, 30)))
        self.assertIn("t tools", tui.render(state, 100, 30)[-2][0])

    def test_the_feed_follows_the_gateway_and_the_option(self):
        state = self.state()
        started = []

        class Feed:
            def __init__(self, url, token=None):
                self.url, self.stopped = url, False
                started.append(self)

            def start(self):
                pass

            def stop(self):
                self.stopped = True

        with mock.patch.object(tui.tools, "ToolFeed", Feed), \
                mock.patch.object(api, "gateways", return_value=[{"url": "http://127.0.0.1:9", "target": "http://127.0.0.1:9"}]):
            state.sync_feed()
            state.sync_feed()
            self.assertEqual([f.url for f in started], ["http://127.0.0.1:9"])      # one connection, not two
            with mock.patch.object(api, "gateways", return_value=[{"url": "http://127.0.0.1:10", "target": "http://127.0.0.1:10"}]):
                state.sync_feed()
            self.assertTrue(started[0].stopped)
            self.assertEqual(started[1].url, "http://127.0.0.1:10")
            state.scan["installations"][0]["settings"]["tool_calls"] = False
            state.sync_feed()
            self.assertTrue(started[1].stopped)
            self.assertIsNone(state.feed)
        with mock.patch.object(api, "gateways", return_value=[]):
            state.scan["installations"][0]["settings"]["tool_calls"] = True
            state.sync_feed()
            self.assertIn("no gateway", state.feed_note)
            self.assertIsNone(state.feed)


if __name__ == "__main__":
    unittest.main()


ASKED = {"id": "00000000000000A1", "conversation": "A" * 16, "tool": "run_command", "summary": "run: make test",
         "detail": "--- a\n+++ b", "can_suspend": True, "state": "pending", "by": ""}


class ApprovalServer:
    """A gateway's /v1/moirai/approvals: the pending questions, and an answer that the first caller gets."""

    def __init__(self, pending=(), events=b": nothing\n\n"):
        self.pending = [dict(item) for item in pending]
        self.events = events
        self.requests = []
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reply(self, status, body):
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                outer.requests.append(("GET", self.path, self.headers.get("Authorization")))
                if self.path == "/v1/moirai/approvals":
                    return self.reply(200, {"approvals": [i for i in outer.pending if i["state"] == "pending"]})
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(outer.events)
                self.wfile.flush()
                time.sleep(0.5)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                outer.requests.append(("POST", self.path, body))
                found = [i for i in outer.pending if self.path.endswith(i["id"])]
                if not found:
                    return self.reply(404, {"error": {"message": "no such approval"}})
                if found[0]["state"] != "pending":
                    return self.reply(409, {"error": {"message": "already " + found[0]["state"]},
                                            "approval": found[0]})
                found[0]["state"] = {"approve": "approved", "deny": "denied", "suspend": "suspend"}[body["decision"]]
                found[0]["by"] = body["by"]
                self.reply(200, found[0])

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = "http://127.0.0.1:%d" % self.server.server_port
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class ApprovalTest(HomeCase):
    def setUp(self):
        super().setUp()
        self.server = ApprovalServer([ASKED])
        self.addCleanup(self.server.close)

    def test_the_questions_are_listed_and_answered_through_the_gateway(self):
        self.assertEqual(tools.list_approvals(self.server.url, "secret"), [ASKED])
        self.assertEqual(self.server.requests[0][2], "Bearer secret")
        done = tools.answer_approval(self.server.url, ASKED["id"].lower(), "suspend", "secret")
        self.assertEqual((done["state"], done["by"]), ("suspend", "dashboard"))
        with self.assertRaisesRegex(tools.FeedError, "HTTP 409: already suspend"):
            tools.answer_approval(self.server.url, ASKED["id"], "deny")    # too late: the first answer won
        with self.assertRaisesRegex(tools.FeedError, "approve, deny or suspend"):
            tools.answer_approval(self.server.url, ASKED["id"], "maybe")
        with self.assertRaisesRegex(tools.FeedError, "16 hexadecimal"):
            tools.answer_approval(self.server.url, "nope", "approve")
        with self.assertRaisesRegex(tools.FeedError, "cannot reach"):
            tools.list_approvals("http://127.0.0.1:9")

    def test_the_command_line_lists_and_answers(self):
        out = io.StringIO()
        with mock.patch("sys.stdout", out):
            self.assertEqual(cli.main(["approvals", "default", "--url", self.server.url]), 0)
        text = out.getvalue()
        self.assertIn("00000000000000A1 run_command run: make test", text)
        self.assertIn("[can suspend the model]", text)
        self.assertIn("    +++ b", text)    # what the call would do
        out = io.StringIO()
        with mock.patch("sys.stdout", out):
            self.assertEqual(cli.main(["approvals", "default", "--url", self.server.url, "--approve", ASKED["id"]]), 0)
        self.assertIn("00000000000000A1: approved", out.getvalue())
        out = io.StringIO()
        with mock.patch("sys.stdout", out):
            cli.main(["approvals", "default", "--url", self.server.url])
        self.assertIn("no question is waiting", out.getvalue())
        with mock.patch("sys.stderr", io.StringIO()) as err:
            self.assertEqual(cli.main(["approvals", "default", "--url", self.server.url, "--deny", ASKED["id"]]), 1)
        self.assertIn("already approved", err.getvalue())

    def test_the_feed_keeps_the_compactions_that_go_on_until_they_end(self):
        def step(phase, **more):
            return dict({"type": "compaction_progress", "conversation": "A" * 16, "mode": "runs", "part": 1,
                         "parts": 2, "seconds": 3.0, "time": "2026-12-01T09:40:00-06:00", "phase": phase}, **more)
        feed = tools.ToolFeed("http://127.0.0.1:1/v1/moirai/events")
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

    def test_the_feed_keeps_the_questions_that_wait(self):
        later = dict(ASKED, id="00000000000000B2", type="approval_request", approval="00000000000000B2", sequence=1,
                     time="2026-11-30T13:40:02-06:00")
        answered = {"type": "approval_decided", "sequence": 2, "conversation": "A" * 16, "approval": ASKED["id"],
                    "state": "approved", "by": "terminal", "time": "2026-11-30T13:40:09-06:00"}
        server = ApprovalServer([ASKED], events=frames(later, answered))
        self.addCleanup(server.close)
        feed = tools.ToolFeed(server.url + "/v1/moirai/events", "t")
        feed.start()
        self.addCleanup(feed.stop)
        self.assertTrue(wait_for(lambda: [i["id"] for i in feed.pending()] == ["00000000000000B2"]))    # A1 is answered
        lines = [tools.format_event(event) for event in feed.snapshot()[0]]
        self.assertIn("asks 00000000000000B2 run_command run: make test  (can suspend the model)", lines[0])
        self.assertIn("answered 00000000000000A1: approved by terminal", lines[1])

    def test_the_terminal_view_lists_and_answers(self):
        from dashboard import registry
        server_url = self.server.url
        with mock.patch.object(api, "gateways", return_value=[{"url": server_url, "target": server_url}]):
            state = tui.State(self.root)
            state.scan = api.snapshot(self.root, with_processes=False)
            state.selected = 0
            tui._read_approvals(state)
            screen = "\n".join(text for text, _ in tui.render(dict_view(state), 100, 30))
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


def dict_view(state):
    state.view = "approvals"
    return state
