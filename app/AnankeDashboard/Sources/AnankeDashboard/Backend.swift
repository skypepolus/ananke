import Foundation

// Everything the dashboard does goes through the Python command line, so the terminal and this window agree.

struct CommandError: LocalizedError {
    var message: String
    var errorDescription: String? { message }
}

struct Backend {
    var python: String
    var script: String

    /// The script is found beside the sources (ananke/tools/ananke_dash.py) by walking up from the executable, or
    /// named by ANANKE_DASH_SCRIPT; the interpreter is ANANKE_PYTHON or the system's (the tool needs only its library).
    static func locate() -> Backend? {
        let environment = ProcessInfo.processInfo.environment
        let python = environment["ANANKE_PYTHON"] ?? "/usr/bin/python3"
        if let script = environment["ANANKE_DASH_SCRIPT"] {
            return Backend(python: python, script: script)
        }
        var starts = [URL(fileURLWithPath: FileManager.default.currentDirectoryPath)]
        if let executable = Bundle.main.executableURL { starts.append(executable.resolvingSymlinksInPath()) }
        for start in starts {
            var directory = start
            for _ in 0..<12 {
                for relative in ["tools/ananke_dash.py", "ananke/tools/ananke_dash.py"] {
                    let candidate = directory.appendingPathComponent(relative)
                    if FileManager.default.fileExists(atPath: candidate.path) {
                        return Backend(python: python, script: candidate.path)
                    }
                }
                directory = directory.deletingLastPathComponent()
            }
        }
        return nil
    }

    /// Runs one subcommand off the main thread and returns its standard output.
    func run(_ arguments: [String]) async throws -> Data {
        let python = self.python, script = self.script
        return try await Task.detached(priority: .userInitiated) {
            let process = Process()
            process.executableURL = URL(fileURLWithPath: python)
            process.arguments = [script] + arguments
            let out = Pipe(), err = Pipe()
            process.standardOutput = out
            process.standardError = err
            try process.run()
            // Read both pipes to the end before waiting, so a full pipe cannot stall the child.
            let errors = Task.detached { err.fileHandleForReading.readDataToEndOfFile() }
            let data = out.fileHandleForReading.readDataToEndOfFile()
            let errorData = await errors.value
            process.waitUntilExit()
            if process.terminationStatus != 0 {
                let text = String(decoding: errorData, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
                throw CommandError(message: text.isEmpty ? "exit status \(process.terminationStatus)" : text)
            }
            return data
        }.value
    }

    func snapshot(processes: Bool) async throws -> Snapshot {
        var arguments = ["status", "--json"]
        if !processes { arguments.append("--no-processes") }
        return try JSONDecoder().decode(Snapshot.self, from: try await run(arguments))
    }

    func settings(_ name: String) async throws -> InstallationSettings {
        try JSONDecoder().decode(InstallationSettings.self, from: try await run(["settings", name, "--json"]))
    }

    func conversations(_ name: String) async throws -> [Conversation] {
        try JSONDecoder().decode([Conversation].self, from: try await run(["sessions", name, "--json", "--limit", "200"]))
    }

    func conversationPrompt(_ name: String, id: String) async throws -> String {
        String(decoding: try await run(["session-prompt", name, id, "get"]), as: UTF8.self)
    }
}
