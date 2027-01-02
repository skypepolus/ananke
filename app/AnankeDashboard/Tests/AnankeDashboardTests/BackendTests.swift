import XCTest
@testable import AnankeDashboard

final class BackendTests: XCTestCase {
    private final class ResultBox: @unchecked Sendable {
        let lock = NSLock()
        var state: InstallState?
        var status: Int32 = -1
    }

    func testNativeInstallUsesAdminForSupportedModels() async throws {
        let directory = URL(fileURLWithPath: NSTemporaryDirectory()).appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let admin = directory.appendingPathComponent("admin")
        try """
        #!/bin/sh
        printf '%s\\n' '{"phase":"finish","phase_name":"finishing","step":1,"steps":1,"message":"","label":"","current":0,"total":0,"fraction":0,"overall":1,"seconds":0,"elapsed":0,"error":"","finished":true,"cancelled":false}'
        """.write(to: admin, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: admin.path)
        let backend = Backend(python: "/bin/false", script: "/bin/false", admin: admin.path)
        let expectation = XCTestExpectation(description: "install finished")
        let result = ResultBox()
        let process = try backend.install(["default", "qwen3.8-27b", "--accept-license", "apache-2.0"],
                                          onState: { value in result.lock.withLock { result.state = value } },
                                          finish: { code, _ in
                                              result.lock.withLock { result.status = code }
                                              expectation.fulfill()
                                          })
        await fulfillment(of: [expectation], timeout: 5)
        XCTAssertEqual(result.lock.withLock { result.status }, 0)
        XCTAssertEqual(result.lock.withLock { result.state?.finished }, true)
        XCTAssertEqual(process.executableURL?.path, admin.path)

        let graniteExpectation = XCTestExpectation(description: "Granite install finished")
        let graniteProcess = try backend.install(
            ["default", "granite-4.2-30b-512k-q4_k_m",
             "--accept-license", "apache-2.0"],
            onState: { _ in },
            finish: { code, _ in
                XCTAssertEqual(code, 0)
                graniteExpectation.fulfill()
            })
        await fulfillment(of: [graniteExpectation], timeout: 5)
        XCTAssertEqual(graniteProcess.executableURL?.path, admin.path)

        let graniteKiviExpectation = XCTestExpectation(description: "Granite KIVI install finished")
        let graniteKiviProcess = try backend.install(
            ["default", "granite-4.2-30b-512k-kivi8-g128-q4_k_m",
             "--accept-license", "apache-2.0"],
            onState: { _ in },
            finish: { code, _ in
                XCTAssertEqual(code, 0)
                graniteKiviExpectation.fulfill()
            })
        await fulfillment(of: [graniteKiviExpectation], timeout: 5)
        XCTAssertEqual(graniteKiviProcess.executableURL?.path, admin.path)

        for model in ["qwen3.8-27b-512k-q4_k_m", "qwen3.8-27b-512k-kivi8-g128-q4_k_m"] {
            let qwen512Expectation = XCTestExpectation(description: "\(model) install finished")
            let qwen512Process = try backend.install(
                ["default", model, "--accept-license", "apache-2.0", "--precision", "q4_k_m"],
                onState: { _ in },
                finish: { code, _ in
                    XCTAssertEqual(code, 0)
                    qwen512Expectation.fulfill()
                })
            await fulfillment(of: [qwen512Expectation], timeout: 5)
            XCTAssertEqual(qwen512Process.executableURL?.path, admin.path)
        }

        for model in ["muse-glimmer-1.5-30b", "muse-glimmer-1.5-30b-kivi8-g128-q4_k",
                      "muse-glimmer-1.5-30b-w4a8-q4_k"] {
            let museExpectation = XCTestExpectation(description: "\(model) install finished")
            let museProcess = try backend.install(
                ["default", model, "--accept-license", "apache-2.0", "--precision", "q4_k"],
                onState: { _ in },
                finish: { code, _ in
                    XCTAssertEqual(code, 0)
                    museExpectation.fulfill()
                })
            await fulfillment(of: [museExpectation], timeout: 5)
            XCTAssertEqual(museProcess.executableURL?.path, admin.path)
        }
    }

    func testUnsupportedInstallExplainsMissingPythonFallback() throws {
        let backend = Backend(python: nil, script: nil, admin: "/tmp/admin")
        XCTAssertThrowsError(try backend.install(
            ["default", "qwen3.5-27b", "--accept-license", "apache-2.0"],
            onState: { _ in },
            finish: { _, _ in })) { error in
                XCTAssertEqual(
                    error.localizedDescription,
                    "Python dashboard support is required to install qwen3.5-27b")
            }
    }

    func testNativeCatalogRoutingUsesAdmin() async throws {
        let directory = URL(fileURLWithPath: NSTemporaryDirectory()).appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let admin = directory.appendingPathComponent("admin")
        try """
        #!/bin/sh
        printf '%s\n' '[{"name":"granite-4.2-30b-512k-kivi8-g128-q4_k_m","kind":"sharded","repo_id":"ibm-granite/granite-4.2-30b","revision":"rev","license":"apache-2.0","license_url":"license","repo_url":"repo","installed":["q4_k_m"],"precisions":["q4_k_m"],"sizes":{"fp16":1,"q4_k_m":2,"download":3},"quantizer":true,"runtime_available":false}]'
        """.write(to: admin, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: admin.path)
        let backend = Backend(python: "/bin/false", script: "/bin/false", admin: admin.path)
        let result = try await backend.models("sandbox")
        XCTAssertEqual(result.map(\.name), ["granite-4.2-30b-512k-kivi8-g128-q4_k_m"])
        XCTAssertEqual(result.first?.installed, ["q4_k_m"])
        XCTAssertEqual(result.first?.runtimeAvailable, false)
    }

    func testFullPythonCatalogIsPreferredWhenAvailable() async throws {
        let directory = URL(fileURLWithPath: NSTemporaryDirectory()).appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let admin = directory.appendingPathComponent("admin")
        try "#!/bin/sh\nprintf '[]\\n'\n".write(to: admin, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: admin.path)
        let python = directory.appendingPathComponent("python")
        try """
        #!/bin/sh
        printf '%s\\n' '[{"name":"muse-glimmer-1.5-30b","kind":"gguf","repo_id":"meta/model","revision":"rev","license":"apache-2.0","license_url":"","repo_url":"https://example.invalid","installed":[],"precisions":["q4_k"],"sizes":{"q4_k":1,"download":2},"text_assets_only":false}]'
        """.write(to: python, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: python.path)
        let backend = Backend(python: python.path, script: "/tmp/dashboard", admin: admin.path)
        let result = try await backend.models("sandbox")
        XCTAssertEqual(result.first?.name, "muse-glimmer-1.5-30b")
        XCTAssertEqual(result.first?.textAssetsOnly, false)
    }

    func testBackendCanLocateWithoutPythonScript() {
        let backend = Backend(python: nil, script: nil, admin: "/tmp/admin")
        XCTAssertTrue(backend.usesAdmin(["status", "--json"]))
        XCTAssertTrue(backend.usesAdmin(["allocator", "default", "proteus"]))
        XCTAssertNil(backend.python)
        XCTAssertNil(backend.script)
    }

    func testLiveReasoningEventCanBeDisplayed() throws {
        let data = Data("""
        {"type":"reasoning","sequence":7,"time":"2026-12-05T22:50:00-06:00",
         "conversation":"ABCDEF0123456789","model":"qwen3.8-27b-q4_k_m","text":"Plan carefully."}
        """.utf8)
        let event = try JSONDecoder().decode(ToolEvent.self, from: data)
        XCTAssertTrue(event.isReasoning)
        XCTAssertFalse(event.failed)
        XCTAssertTrue(event.line.contains("reasoning [6789]"))
        XCTAssertTrue(event.line.contains("Plan carefully."))
    }

    func testReasoningChunksAreJoinedIntoOneDisplayLine() throws {
        var first = try JSONDecoder().decode(ToolEvent.self, from: Data("""
        {"type":"reasoning","sequence":7,"time":"2026-12-05T22:50:00-06:00",
         "conversation":"","model":"qwen","text":"Plan "}
        """.utf8))
        let second = try JSONDecoder().decode(ToolEvent.self, from: Data("""
        {"type":"reasoning","sequence":8,"time":"2026-12-05T22:50:01-06:00",
         "conversation":"","model":"qwen","text":"carefully."}
        """.utf8))
        XCTAssertTrue(first.append(second))
        XCTAssertEqual(first.sequence, 8)
        XCTAssertEqual(first.text, "Plan carefully.")
        XCTAssertTrue(first.line.contains("22:50:00  reasoning\nPlan carefully."))
        XCTAssertFalse(first.line.contains("reasoning []"))
    }

    func testCompactionReasoningIsLabeledAndKeptSeparateFromTurnReasoning() throws {
        var compacting = try JSONDecoder().decode(ToolEvent.self, from: Data("""
        {"type":"reasoning","purpose":"compaction","sequence":7,"time":"2026-12-05T22:50:00-06:00",
         "conversation":"ABCDEF0123456789","model":"qwen","text":"Check the facts."}
        """.utf8))
        let turn = try JSONDecoder().decode(ToolEvent.self, from: Data("""
        {"type":"reasoning","sequence":8,"time":"2026-12-05T22:50:01-06:00",
         "conversation":"ABCDEF0123456789","model":"qwen","text":"Answer the user."}
        """.utf8))
        XCTAssertFalse(compacting.append(turn))
        XCTAssertTrue(compacting.line.contains("compaction reasoning [6789]"))
        XCTAssertTrue(compacting.line.contains("Check the facts."))
    }

    func testClientOwnedToolEventIsLabeled() throws {
        let data = Data("""
        {"type":"tool_call","sequence":8,"time":"2026-12-05T22:50:01-06:00","call":4,
         "conversation":"ABCDEF0123456789","model":"qwen","owner":"client","tool":"Read",
         "arguments":"{}","truncated":false}
        """.utf8)
        let event = try JSONDecoder().decode(ToolEvent.self, from: data)
        XCTAssertEqual(event.owner, "client")
        XCTAssertTrue(event.line.contains("> client #4 Read"))
    }

    func testCompactionProgressWithoutAModelCanBeDisplayed() throws {
        let data = Data("""
        {"type":"compaction_progress","sequence":9,"time":"2026-12-05T22:50:02-06:00",
         "conversation":"ABCDEF0123456789","phase":"summarizing","mode":"session",
         "part":1,"parts":1,"tokens":23,"seconds":4.2}
        """.utf8)
        let event = try JSONDecoder().decode(ToolEvent.self, from: data)
        XCTAssertTrue(event.isCompaction)
        XCTAssertFalse(event.failed)
        XCTAssertNil(event.model)
        XCTAssertTrue(event.line.contains("compaction [6789]"))
        XCTAssertTrue(event.line.contains("23 pieces written"))
        XCTAssertTrue(event.line.contains("4.2s"))
    }

    func testCompactionProgressUpdatesOneRow() throws {
        var first = try JSONDecoder().decode(ToolEvent.self, from: Data("""
        {"type":"compaction_progress","sequence":10,"time":"2026-12-05T22:50:02-06:00",
         "conversation":"ABCDEF0123456789","phase":"summarizing","mode":"runs",
         "part":1,"parts":3,"tokens":0,"seconds":0.0}
        """.utf8))
        let update = try JSONDecoder().decode(ToolEvent.self, from: Data("""
        {"type":"compaction_progress","sequence":11,"time":"2026-12-05T22:50:03-06:00",
         "conversation":"ABCDEF0123456789","phase":"summarizing","mode":"runs",
         "part":1,"parts":3,"tokens":42,"seconds":1.1}
        """.utf8))
        XCTAssertTrue(first.append(update))
        XCTAssertEqual(first.sequence, 11)
        XCTAssertEqual(first.tokens, 42)
        XCTAssertTrue(first.line.contains("part 1 of 3"))
        XCTAssertTrue(first.line.contains("42 pieces written"))
    }

    func testFailedCompactionIsMarkedAsFailed() throws {
        let event = try JSONDecoder().decode(ToolEvent.self, from: Data("""
        {"type":"compaction_progress","sequence":12,"time":"2026-12-05T22:50:04-06:00",
         "conversation":"ABCDEF0123456789","phase":"failed","mode":"session",
         "part":1,"parts":1,"seconds":8.0}
        """.utf8))
        XCTAssertTrue(event.failed)
        XCTAssertTrue(event.line.contains("failed"))
    }

    func testContextUsageCarriesTheRealEnginePercentage() throws {
        let usage = try JSONDecoder().decode(ContextUsage.self, from: Data("""
        {"type":"context_usage","sequence":13,"time":"2026-12-05T22:50:05-06:00",
         "conversation":"ABCDEF0123456789","model":"qwen3.8-27b-q4_k_m",
         "used_tokens":131072,"context_tokens":262144,"percent":50.0}
        """.utf8))
        XCTAssertEqual(usage.percent, 50)
        XCTAssertEqual(usage.usedTokens, 131072)
        XCTAssertEqual(usage.contextTokens, 262144)
        XCTAssertEqual(usage.conversationLabel, "conversation [6789]")
    }

    func testProcessNodeCarriesTheRunningGatewayModel() throws {
        let node = try JSONDecoder().decode(ProcessNode.self, from: Data("""
        {"pid":42,"name":"moirai","kind":"gateway","rss":1,"footprint":1,"graphics":0,
         "elapsed":"00:01","command":"/Users/young/.moirai/bin/moirai",
         "model":null,"precision":null,"default_model":"granite-4.2-30b-512k-q4_k_m",
         "children":[{"pid":43,"name":"qwen3_5_backend","kind":"engine","rss":1,
         "footprint":1,"graphics":0,"elapsed":"00:01","command":"qwen3_5_backend --session-id ABC",
         "model":"qwen3.8-27b","precision":"q4_k_m","default_model":null,"children":[]}]}
        """.utf8))
        XCTAssertEqual(node.defaultModel, "granite-4.2-30b-512k-q4_k_m")
        XCTAssertEqual(node.children[0].model, "qwen3.8-27b")
        XCTAssertEqual(node.children[0].precision, "q4_k_m")
        XCTAssertEqual(
            RunningGateway(pid: node.pid, socket: "/tmp/moirai.sock",
                           model: node.children[0].model, precision: node.children[0].precision,
                           defaultModel: node.defaultModel).model,
            "qwen3.8-27b")
    }

    func testNativeRoutingPreservesSandboxAndCompleteStatus() {
        let backend = Backend(python: "/usr/bin/python3", script: "/tmp/dashboard", admin: "/tmp/admin")
        XCTAssertTrue(backend.usesAdmin(["status", "--json"]))
        XCTAssertTrue(backend.usesAdmin(["processes", "--json"]))
        for command in ["prompt", "gateways", "proxies", "gateway-models", "start", "stop", "log", "settings"] {
            XCTAssertTrue(backend.usesAdmin([command, "default"]))
            XCTAssertTrue(backend.usesAdmin([command, "sandbox"]))
            XCTAssertFalse(backend.usesAdmin([command]))
        }
        for command in ["sessions", "session-prompt", "detach", "forget", "mcp", "display", "idle-suspend",
                        "stop-on-tool-call", "stop-on-every-turn", "proxy"] {
            XCTAssertTrue(backend.usesAdmin([command, "sandbox"]))
        }
        XCTAssertTrue(backend.usesAdmin(["disk", "sandbox", "--quota", "2"]))
        XCTAssertTrue(backend.usesAdmin(["disk", "sandbox", "--collect"]))
        XCTAssertTrue(backend.usesAdmin(["disk", "sandbox", "--json"]))
        XCTAssertTrue(backend.usesAdmin(["attach", "/tmp/sandbox"]))
        for command in ["clone", "export", "inspect", "import"] {
            XCTAssertTrue(backend.usesAdmin([command]))
        }
        XCTAssertFalse(backend.usesAdmin(["install", "default"]))
    }

    func testRunsStatusAndSandboxCommandsThroughLegacyBackend() async throws {
        let backend = Backend(python: "/bin/echo", script: "PYTHON_SCRIPT", admin: "/bin/echo")
        let status = try await backend.run(["status", "--json"])
        XCTAssertEqual(String(decoding: status, as: UTF8.self), "status --json\n")
        let models = try await backend.run(["models", "sandbox", "--json"])
        XCTAssertEqual(String(decoding: models, as: UTF8.self), "models sandbox --json\n")
        let output = try await backend.run(["settings", "sandbox", "--json"])
        XCTAssertEqual(String(decoding: output, as: UTF8.self), "settings sandbox --json\n")
    }
}
