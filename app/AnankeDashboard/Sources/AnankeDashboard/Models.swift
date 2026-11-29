import Foundation

// The shapes `ananke_dash.py status --json` prints (tools/dashboard/api.py).

struct ModelInfo: Codable, Identifiable, Hashable {
    var name: String
    var precisions: [String]
    var programs: Int
    var aot: Int
    var aotBytes: Int64
    var linked: Int
    var broken: Int
    var id: String { name }

    enum CodingKeys: String, CodingKey {
        case name, precisions, programs, aot, linked, broken
        case aotBytes = "aot_bytes"
    }
}

struct MoiraeInfo: Codable, Hashable {
    var path: String
    var exists: Bool
    var models: [ModelInfo]
    var sessions: Int
    var broken: Int
}

struct MoiraiInfo: Codable, Hashable {
    var path: String
    var exists: Bool
    var conversations: Int
}

struct Installation: Codable, Identifiable, Hashable {
    var name: String
    var state: String          // default, attached, detached or missing
    var path: String
    var clonedFrom: String
    var moirae: MoiraeInfo?
    var moirai: MoiraiInfo?
    var id: String { name }

    enum CodingKeys: String, CodingKey {
        case name, state, path, moirae, moirai
        case clonedFrom = "cloned_from"
    }

    var isDefault: Bool { name == "default" }
    var isLive: Bool { state == "default" || state == "attached" }
}

struct ProcessNode: Codable, Identifiable, Hashable {
    var pid: Int
    var name: String
    var kind: String
    var rss: Int64
    var footprint: Int64
    var graphics: Int64
    var elapsed: String
    var children: [ProcessNode]
    var id: Int { pid }
    // OutlineGroup wants nil for a leaf.
    var outline: [ProcessNode]? { children.isEmpty ? nil : children }
}

struct ProcessGroup: Codable, Hashable {
    var roots: [ProcessNode]
    var footprint: Int64
    var rss: Int64
    var count: Int
}

struct Snapshot: Codable {
    var installations: [Installation]
    var processes: [String: ProcessGroup]?
}

func formatBytes(_ bytes: Int64) -> String {
    ByteCountFormatter.string(fromByteCount: bytes, countStyle: .binary)
}

// `ananke_dash.py settings NAME --json`

struct McpState: Codable, Hashable {
    var on: Bool
    var installed: Bool
}

struct InstallationSettings: Codable, Hashable {
    var name: String
    var prompt: String
    var promptFile: String
    var maxPromptBytes: Int
    var managed: Bool
    var builtinMcp: [String: McpState]
    var environment: [String: String]

    enum CodingKeys: String, CodingKey {
        case name, prompt, managed, environment
        case promptFile = "prompt_file"
        case maxPromptBytes = "max_prompt_bytes"
        case builtinMcp = "builtin_mcp"
    }

    static let servers = ["clock", "timers", "reflection"]

    /// The lines that point a gateway at this installation, ready to paste into a shell.
    var exports: String {
        environment.keys.sorted().map { key in
            "export \(key)=\(shellQuote(environment[key] ?? ""))"
        }.joined(separator: "\n")
    }
}

func shellQuote(_ text: String) -> String {
    "'" + text.replacingOccurrences(of: "'", with: "'\\''") + "'"
}

// `ananke_dash.py sessions NAME --json`

struct Conversation: Codable, Identifiable, Hashable {
    var id: String
    var title: String
    var modified: Double
    var model: String
    var messages: Int
    var active: Bool
    var system: String
    var editable: Bool
    var reason: String

    var stateLabel: String { active ? "open" : (editable ? "editable" : "fixed") }
}
