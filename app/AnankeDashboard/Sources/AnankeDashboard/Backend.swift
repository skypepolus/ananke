import Foundation

// Serving-time management goes through the native `ananke-admin` binary. Python remains for installer, converter,
// archive and legacy edit flows.

struct CommandError: LocalizedError {
    var message: String
    var errorDescription: String? { message }
}

/// What a command wrote; each field is set by one thread and read after all of them are done.
private final class Collected: @unchecked Sendable {
    var output = Data()
    var errors = Data()
}

struct Backend {
    var python: String?
    var script: String?
    var admin: String?

    /// The Python script is found beside the sources for installer/legacy operations. ANANKE_ADMIN, MOIRAI_PATH or
    /// MYTH_OF_ER_HOME selects the native serving backend; the interpreter is ANANKE_PYTHON or the system's.
    static func locate() -> Backend? {
        let environment = ProcessInfo.processInfo.environment
        let python = environment["ANANKE_PYTHON"] ?? "/usr/bin/python3"
        var explicitAdmin = environment["ANANKE_ADMIN"]
        if explicitAdmin == nil {
            let base = environment["MOIRAI_PATH"] ??
                environment["MYTH_OF_ER_HOME"].map { $0 + "/.moirai" }
            if let base, FileManager.default.isExecutableFile(atPath: base + "/bin/ananke-admin") {
                explicitAdmin = base + "/bin/ananke-admin"
            }
        }
        if let script = environment["ANANKE_DASH_SCRIPT"] {
            return Backend(python: explicitAdmin == nil ? python : nil,
                           script: explicitAdmin == nil ? script : nil, admin: explicitAdmin)
        }
        var starts = [URL(fileURLWithPath: FileManager.default.currentDirectoryPath)]
        if let executable = Bundle.main.executableURL { starts.append(executable.resolvingSymlinksInPath()) }
        for start in starts {
            var directory = start
            for _ in 0..<12 {
                for relative in ["tools/ananke_dash.py", "ananke/tools/ananke_dash.py"] {
                    let candidate = directory.appendingPathComponent(relative)
                    if FileManager.default.fileExists(atPath: candidate.path) {
                        var admin = explicitAdmin
                        if admin == nil {
                            let installed = directory.appendingPathComponent("bin/ananke-admin")
                            let checkout = directory.appendingPathComponent("build/ananke-admin")
                            if FileManager.default.isExecutableFile(atPath: installed.path) { admin = installed.path }
                            else if FileManager.default.isExecutableFile(atPath: checkout.path) { admin = checkout.path }
                        }
                        return Backend(python: admin == nil ? python : nil,
                                       script: admin == nil ? candidate.path : nil, admin: admin)
                    }
                }
                if explicitAdmin == nil {
                    let installed = directory.appendingPathComponent("bin/ananke-admin")
                    let checkout = directory.appendingPathComponent("build/ananke-admin")
                    if FileManager.default.isExecutableFile(atPath: installed.path) {
                        explicitAdmin = installed.path
                    } else if FileManager.default.isExecutableFile(atPath: checkout.path) {
                        explicitAdmin = checkout.path
                    }
                }
                if let explicitAdmin {
                    let script = directory.appendingPathComponent("tools/ananke_dash.py")
                    return Backend(python: FileManager.default.isExecutableFile(atPath: python) ? python : nil,
                                   script: FileManager.default.fileExists(atPath: script.path) ? script.path : nil,
                                   admin: explicitAdmin)
                }
                directory = directory.deletingLastPathComponent()
            }
        }
        return explicitAdmin.map { Backend(python: nil, script: nil, admin: $0) }
    }

    /// Runs one subcommand off the main thread and returns its standard output.
    ///
    /// The end of the child is taken from its termination handler: `Process.waitUntilExit` can miss the termination
    /// when several children end together (this window starts one every refresh) and then waits for ever, which froze
    /// the window's refreshing.
    func run(_ arguments: [String]) async throws -> Data {
        if usesAdmin(arguments), let admin {
            return try await runProcess(executable: admin, arguments: arguments)
        }
        guard let python, let script else {
            throw CommandError(message: "native admin is not available for \(arguments.first ?? "this operation")")
        }
        return try await runProcess(executable: python, arguments: [script] + arguments)
    }

    func usesAdmin(_ arguments: [String]) -> Bool {
        guard let command = arguments.first else { return false }
        if command == "attach" {
            return true
        }
        if ["clone", "export", "inspect", "import"].contains(command) {
            return true
        }
        if ["status", "processes", "models"].contains(command) {
            return true
        }
        if command == "disk" {
            return arguments.contains("--quota") || arguments.contains("--collect") ||
                   arguments.contains("--json") || arguments.contains("--restore") ||
                   arguments.contains("--archives")
        }
        return arguments.count > 1 &&
            ["prompt", "gateways", "proxies", "gateway-models", "start", "stop",
             "log", "settings", "sessions", "session-prompt", "detach", "forget", "mcp", "display",
             "idle-suspend", "stop-on-tool-call", "stop-on-every-turn", "proxy", "allocator"].contains(command)
    }

    private func runProcess(executable: String, arguments: [String]) async throws -> Data {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: executable)
        process.arguments = arguments
        let out = Pipe(), err = Pipe()
        process.standardOutput = out
        process.standardError = err
        return try await withCheckedThrowingContinuation { continuation in
            let finished = DispatchGroup()
            let collected = Collected()
            finished.enter()
            process.terminationHandler = { _ in finished.leave() }
            do {
                try process.run()
            } catch {
                continuation.resume(throwing: error)
                return
            }
            // Read both pipes to the end, so a full pipe cannot stall the child.
            finished.enter()
            DispatchQueue.global(qos: .userInitiated).async {
                collected.output = out.fileHandleForReading.readDataToEndOfFile()
                finished.leave()
            }
            finished.enter()
            DispatchQueue.global(qos: .userInitiated).async {
                collected.errors = err.fileHandleForReading.readDataToEndOfFile()
                finished.leave()
            }
            finished.notify(queue: .global(qos: .userInitiated)) {
                if process.terminationStatus != 0 {
                    let text = String(decoding: collected.errors, as: UTF8.self)
                        .trimmingCharacters(in: .whitespacesAndNewlines)
                    continuation.resume(throwing: CommandError(
                        message: text.isEmpty ? "exit status \(process.terminationStatus)" : text))
                } else {
                    continuation.resume(returning: collected.output)
                }
            }
        }
    }

    func snapshot(processes: Bool) async throws -> Snapshot {
        var arguments = ["status", "--json"]
        if !processes { arguments.append("--no-processes") }
        return try JSONDecoder().decode(Snapshot.self, from: try await run(arguments))
    }

    func preflight(_ installation: String, model: String, precisions: [String]) async throws -> Preflight {
        var arguments = ["preflight", installation, model, "--json"]
        for precision in precisions { arguments += ["--precision", precision] }
        if let admin,
           let data = try? await runProcess(executable: admin, arguments: arguments) {
            if let result = try? JSONDecoder().decode(Preflight.self, from: data) {
                return result
            }
        }
        return try JSONDecoder().decode(Preflight.self, from: try await run(arguments))
    }

    func inspectExport(_ source: String) async throws -> ExportInfo {
        try JSONDecoder().decode(ExportInfo.self, from: try await run(["inspect", source, "--json"]))
    }

    func settings(_ name: String) async throws -> InstallationSettings {
        try JSONDecoder().decode(InstallationSettings.self, from: try await run(["settings", name, "--json"]))
    }

    func conversations(_ name: String) async throws -> [Conversation] {
        try JSONDecoder().decode([Conversation].self,
                                 from: try await run(["sessions", name, "--json", "--limit", "200"]))
    }

    func conversationPrompt(_ name: String, id: String) async throws -> String {
        String(decoding: try await run(["session-prompt", name, id, "get"]), as: UTF8.self)
    }

    func gateways(_ name: String) async throws -> [GatewayInfo] {
        try JSONDecoder().decode([GatewayInfo].self, from: try await run(["gateways", name, "--json"]))
    }

    func approvals(_ name: String) async throws -> [Approval] {
        let running = try await gateways(name)
        guard let socket = running.first?.socket else { return [] }
        struct Reply: Codable { var approvals: [Approval] }
        let data: Data
        if let admin {
            data = try await runProcess(executable: admin, arguments: ["approvals", "--socket", socket, "--json"])
        } else {
            data = try NativeSocket.call(path: socket, ["op": "approval.list"])
        }
        return try JSONDecoder().decode(Reply.self, from: data).approvals
    }

    func answerApproval(_ name: String, id: String, decision: String) async throws -> Approval {
        let running = try await gateways(name)
        guard let socket = running.first?.socket else { throw CommandError(message: "no gateway is running") }
        struct Reply: Codable { var approval: Approval }
        let data: Data
        if let admin {
            data = try await runProcess(executable: admin, arguments: [
                "approvals", "--socket", socket, "--\(decision)", id, "--json"
            ])
        } else {
            data = try NativeSocket.call(
                path: socket, ["op": "approval.decide", "id": id, "decision": decision, "by": "dashboard"]
            )
        }
        return try JSONDecoder().decode(Reply.self, from: data).approval
    }

    func models(_ name: String) async throws -> [ModelEntry] {
        var nativeModels: [ModelEntry]?
        if let admin {
            if let data = try? await runProcess(executable: admin,
                                                arguments: ["models", name, "--json"]) {
                if let models = try? JSONDecoder().decode([ModelEntry].self, from: data) {
                    nativeModels = models
                }
            }
        }
        if let python, let script {
            if let data = try? await runProcess(
                executable: python, arguments: [script, "models", name, "--json"]),
               let models = try? JSONDecoder().decode([ModelEntry].self, from: data) {
                return models
            }
        }
        if let nativeModels { return nativeModels }
        throw CommandError(message: "could not list models")
    }

    /// Starts `install ... --json`, through the native admin for supported native models and Python otherwise.
    /// Interrupting the process cancels the installer and lets it remove partial files.
    func install(_ arguments: [String], onState: @escaping @Sendable (InstallState) -> Void,
                 finish: @escaping @Sendable (Int32, String) -> Void) throws -> Process {
        let process = Process()
        let nativeModel = arguments.count > 1 &&
            (arguments[1] == "qwen3.8-27b" ||
             arguments[1] == "qwen3.8-27b-512k-q4_k_m" ||
             arguments[1] == "qwen3.8-27b-512k-kivi8-g128-q4_k_m" ||
             arguments[1] == "granite-4.2-30b-512k-q4_k_m" ||
             arguments[1] == "granite-4.2-30b-512k-kivi8-g128-q4_k_m" ||
             arguments[1] == "muse-glimmer-1.5-30b" ||
             arguments[1] == "muse-glimmer-1.5-30b-kivi8-g128-q4_k" ||
             arguments[1] == "muse-glimmer-1.5-30b-w4a8-q4_k" ||
             arguments[1] == "all-MiniLM-L6-v2")
        if nativeModel {
            guard let admin else {
                throw CommandError(message: "native admin is required to install \(arguments[1])")
            }
            process.executableURL = URL(fileURLWithPath: admin)
            process.arguments = ["install"] + arguments + ["--json"]
        } else {
            guard let python, let script else {
                let model = arguments.count > 1 ? arguments[1] : "this model"
                throw CommandError(message: "Python dashboard support is required to install \(model)")
            }
            process.executableURL = URL(fileURLWithPath: python)
            process.arguments = [script] + ["install"] + arguments + ["--json"]
        }
        let out = Pipe(), err = Pipe()
        process.standardOutput = out
        process.standardError = err
        let buffer = LineBuffer()
        out.fileHandleForReading.readabilityHandler = { handle in
            for line in buffer.append(handle.availableData) {
                if let state = try? JSONDecoder().decode(InstallState.self, from: Data(line.utf8)) { onState(state) }
            }
        }
        let errors = LineBuffer()
        err.fileHandleForReading.readabilityHandler = { handle in _ = errors.append(handle.availableData) }
        process.terminationHandler = { finished in
            out.fileHandleForReading.readabilityHandler = nil
            err.fileHandleForReading.readabilityHandler = nil
            let rest = out.fileHandleForReading.readDataToEndOfFile()
            for line in buffer.append(rest) {
                if let state = try? JSONDecoder().decode(InstallState.self, from: Data(line.utf8)) { onState(state) }
            }
            _ = errors.append(err.fileHandleForReading.readDataToEndOfFile())
            finish(finished.terminationStatus, errors.text.trimmingCharacters(in: .whitespacesAndNewlines))
        }
        try process.run()
        return process
    }
}

/// Collects bytes and hands back the complete lines (and keeps everything it was given as text).
final class LineBuffer: @unchecked Sendable {
    private let lock = NSLock()
    private var pending = Data()
    private var all = Data()

    func append(_ data: Data) -> [String] {
        lock.lock()
        defer { lock.unlock() }
        pending.append(data)
        all.append(data)
        var lines: [String] = []
        while let newline = pending.firstIndex(of: 0x0A) {
            lines.append(String(decoding: pending[pending.startIndex..<newline], as: UTF8.self))
            pending.removeSubrange(pending.startIndex...newline)
        }
        return lines
    }

    var text: String {
        lock.lock()
        defer { lock.unlock() }
        return String(decoding: all, as: UTF8.self)
    }
}
