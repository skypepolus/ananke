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
    var command: String?
    var model: String?
    var precision: String?
    var defaultModel: String?
    var children: [ProcessNode]
    var id: Int { pid }
    enum CodingKeys: String, CodingKey {
        case pid, name, kind, rss, footprint, graphics, elapsed, command
        case model, precision, children
        case defaultModel = "default_model"
    }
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

/// A size in binary units written as such (1 KiB = 1,024 bytes): "20.1 GiB". The terminal and the command line
/// use the same units.
func formatBytes(_ bytes: Int64) -> String {
    let units = ["B", "KiB", "MiB", "GiB", "TiB"]
    var value = Double(bytes), unit = 0
    while abs(value) >= 1024 && unit < units.count - 1 {
        value /= 1024
        unit += 1
    }
    return unit == 0 ? "\(bytes) B" : String(format: "%.1f %@", value, units[unit])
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
    var toolCalls: Bool
    var idleSuspendSeconds: Int?
    var stopOnToolCall: Bool?
    var stopOnEveryTurn: Bool?
    var diskQuotaGib: Double?
    var proxyPort: Int?    // the OpenAI proxy started beside a gateway; 0 or nil: none
    var allocator: String?
    var proteusAvailable: Bool?
    var proteusLibrary: String?

    enum CodingKeys: String, CodingKey {
        case name, prompt, managed, environment
        case idleSuspendSeconds = "idle_suspend_seconds"
        case stopOnToolCall = "stop_on_tool_call"
        case stopOnEveryTurn = "stop_on_every_turn"
        case diskQuotaGib = "disk_quota_gib"
        case proxyPort = "proxy_port"
        case allocator
        case proteusAvailable = "proteus_available"
        case proteusLibrary = "proteus_library"
        case promptFile = "prompt_file"
        case maxPromptBytes = "max_prompt_bytes"
        case builtinMcp = "builtin_mcp"
        case toolCalls = "tool_calls"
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

/// A gateway the dashboard sees running against an installation; `url` is nil when its command line does not say
/// where it listens (a configuration file does).
struct RunningGateway: Hashable {
    var pid: Int
    var socket: String?    // the native socket it serves; a gateway has no HTTP address
    var model: String?     // the engine session currently loaded
    var precision: String?
    var defaultModel: String? // selected when a client omits a model
}

/// An OpenAI proxy the dashboard sees running against an installation.
struct RunningProxy: Hashable {
    var pid: Int
    var url: String?
}

/// `ananke_dash.py gateway-models NAME --json`: what a gateway on the installation could serve.
struct GatewayModels: Codable, Hashable {
    var `default`: String
    var models: [String]
}

/// `ananke_dash.py disk NAME --json`: what the installation keeps on disk against its quota.
struct DiskUsage: Codable, Hashable {
    var quotaBytes: Int
    var total: Int
    var caches: Int
    var archives: Int
    var conversations: Int
    var archived: Int
    var over: Int

    enum CodingKeys: String, CodingKey {
        case total, caches, archives, conversations, archived, over
        case quotaBytes = "quota_bytes"
    }
}

// `ananke_dash.py gateways NAME --json`

struct GatewayInfo: Codable, Hashable {
    var pid: Int
    var socket: String?    // the native socket the gateway serves
    var target: String?    // what to follow it through: `unix:SOCKET`
    var model: String?
    var precision: String?
    var defaultModel: String?

    enum CodingKeys: String, CodingKey {
        case pid, socket, target, model, precision
        case defaultModel = "default_model"
    }
}

/// The active engine session's real history-token usage, reported by the gateway after a turn.
struct ContextUsage: Codable, Identifiable, Hashable {
    var type: String
    var sequence: Int
    var time: String
    var conversation: String
    var model: String?
    var usedTokens: Int
    var contextTokens: Int
    var percent: Double
    var id: Int { sequence }

    enum CodingKeys: String, CodingKey {
        case type, sequence, time, conversation, model, percent
        case usedTokens = "used_tokens"
        case contextTokens = "context_tokens"
    }

    var conversationLabel: String {
        let suffix = conversation.count >= 4 ? String(conversation.suffix(4)) : conversation
        return suffix.isEmpty ? "current session" : "conversation [\(suffix)]"
    }
}

/// A live reasoning, tool or compaction event of a gateway (its native `events.subscribe`).
struct ToolEvent: Codable, Identifiable, Hashable {
    var type: String
    var sequence: Int
    var time: String
    var call: Int?
    var conversation: String
    var model: String?
    var owner: String?
    var tool: String?
    var text: String?
    var arguments: String?
    var ok: Bool?
    var seconds: Double?
    var result: String?
    var phase: String?
    var mode: String?
    var purpose: String?
    var part: Int?
    var parts: Int?
    var tokens: Int?
    var id: Int { sequence }

    /// The line the terminal shows: the clock time, the call's number, the tool and what it was given or answered.
    var line: String {
        let clock = time.count >= 19 ? String(time.dropFirst(11).prefix(8)) : time
        let suffix = conversation.count >= 4 ? String(conversation.suffix(4)) : conversation
        if isCompaction {
            let label = suffix.isEmpty ? "compaction" : "compaction [\(suffix)]"
            var detail: String
            switch phase {
            case "summarizing":
                if mode == "runs", let part, let parts, parts > 1 {
                    detail = "summarizing older messages · part \(part) of \(parts)"
                } else {
                    detail = "the model is summarizing the conversation"
                }
                if let tokens, tokens > 0 {
                    detail += " · \(tokens) pieces written"
                }
            case "starting":
                detail = "starting a fresh engine session"
            case "reading":
                detail = "reading the summary and recent messages"
            case "done":
                detail = "done"
            case "failed":
                detail = "failed"
            default:
                detail = phase ?? "in progress"
            }
            if let seconds {
                detail += String(format: " · %.1fs", seconds)
            }
            return "\(clock)  \(label)\n\(detail)"
        }
        if type == "reasoning" {
            let kind = purpose == "compaction" ? "compaction reasoning" : "reasoning"
            let label = suffix.isEmpty ? kind : "\(kind) [\(suffix)]"
            return "\(clock)  \(label)\n\(text ?? "")"
        }
        let number = call ?? 0
        let name = tool ?? ""
        if type == "tool_call" {
            let source = owner == "client" ? "client " : ""
            return "\(clock) > \(source)#\(number) \(name) \(arguments ?? "")"
        }
        return String(format: "%@ %@ #%d %@ %.2fs %@", clock, (ok ?? false) ? "ok  " : "FAIL", number, name,
                      seconds ?? 0, result ?? "")
    }

    var failed: Bool {
        (type == "tool_result" && !(ok ?? false)) || (isCompaction && phase == "failed")
    }
    var isReasoning: Bool { type == "reasoning" }
    var isCompaction: Bool { type == "compaction_progress" }

    mutating func append(_ event: ToolEvent) -> Bool {
        if isReasoning, event.isReasoning, conversation == event.conversation,
           model == event.model, purpose == event.purpose {
            text = (text ?? "") + (event.text ?? "")
            sequence = event.sequence
            return true
        }
        if isCompaction, event.isCompaction, conversation == event.conversation,
           phase == event.phase, mode == event.mode, part == event.part {
            sequence = event.sequence
            parts = event.parts
            tokens = event.tokens
            seconds = event.seconds
            return true
        }
        return false
    }
}

/// A question a client asked the gateway: may this tool call run? (`ananke_dash.py approvals NAME --json`)
struct Approval: Codable, Identifiable, Hashable {
    var id: String
    var conversation: String
    var tool: String
    var summary: String
    var detail: String
    var canSuspend: Bool

    enum CodingKeys: String, CodingKey {
        case id, conversation, tool, summary, detail
        case canSuspend = "can_suspend"
    }
}

/// The two approval events of the gateway's stream: a question, and what became of it.
struct ApprovalEvent: Codable {
    var type: String
    var approval: String?
    var conversation: String?
    var tool: String?
    var summary: String?
    var detail: String?
    var canSuspend: Bool?
    var state: String?
    var by: String?

    enum CodingKeys: String, CodingKey {
        case type, approval, conversation, tool, summary, detail, state, by
        case canSuspend = "can_suspend"
    }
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

// `ananke_dash.py models NAME --json`

struct ModelEntry: Codable, Identifiable, Hashable {
    var name: String
    var kind: String            // qwen35, gguf, sharded or small
    var repoId: String
    var revision: String
    var license: String
    var licenseUrl: String
    var repoUrl: String
    var installed: [String]
    var precisions: [String]
    var sizes: [String: Int64]
    var quantizer: Bool?
    var runtimeAvailable: Bool?
    var textAssetsOnly: Bool?
    var companions: [Companion]?    // models that work with this one and are not installed yet
    var id: String { name }

    struct Companion: Codable, Hashable {
        var name: String
        var why: String
    }

    enum CodingKeys: String, CodingKey {
        case name, kind, revision, license, installed, precisions, sizes, quantizer, companions
        case runtimeAvailable = "runtime_available"
        case repoId = "repo_id"
        case licenseUrl = "license_url"
        case repoUrl = "repo_url"
        case textAssetsOnly = "text_assets_only"
    }

    var downloadBytes: Int64 { sizes["download"] ?? 0 }
}

// One line of `ananke_dash.py install NAME MODEL --json`

struct InstallState: Codable, Hashable {
    var phase: String
    var phaseName: String
    var step: Int
    var steps: Int
    var label: String
    var current: Int
    var total: Int
    var fraction: Double
    var overall: Double
    var seconds: Double
    var error: String
    var finished: Bool
    var cancelled: Bool

    enum CodingKeys: String, CodingKey {
        case phase, step, steps, label, current, total, fraction, overall, seconds, error, finished, cancelled
        case phaseName = "phase_name"
    }

    var line: String {
        if !error.isEmpty { return "failed: \(error)" }
        if cancelled { return "cancelled" }
        if finished { return "done" }
        var text = phaseName.isEmpty ? "starting" : phaseName
        if steps > 0 { text += " (\(step)/\(steps))" }
        if total > 0 {
            text += ": \(Int((fraction * 100).rounded()))%"
            if !label.isEmpty { text += " \(label)" }
        } else if phase == "quantize" && seconds > 0 {
            text += ": \(Int(seconds)) s"
        }
        return text
    }
}

/// `ananke_dash.py preflight NAME MODEL --json`: whether the disk and memory can take an install.
struct Preflight: Codable, Hashable {
    struct Disk: Codable, Hashable {
        var free: Int64
        var needed: Int64?     // nil: the model is sized when its download starts
        var ok: Bool
        var path: String
    }
    struct Run: Codable, Hashable {
        var needed: Int64
        var ok: Bool
    }
    struct Memory: Codable, Hashable {
        var physical: Int64
        var runs: [String: Run]
    }
    var disk: Disk
    var memory: Memory
    var problems: [String]     // stop the install
    var warnings: [String]     // do not
}

/// `ananke_dash.py inspect SOURCE --json`: what an export holds and which of its models this Mac lacks.
struct ExportInfo: Codable, Hashable {
    struct Item: Codable, Hashable, Identifiable {
        var id: String
        var title: String
        var model: String
        var messages: Int
    }
    struct Skipped: Codable, Hashable, Identifiable {
        var id: String
        var reason: String
    }
    struct Missing: Codable, Hashable, Identifiable {
        var name: String
        var precisions: [String]
        var id: String { name }
    }
    struct Settings: Codable, Hashable {
        var toml: Bool?
        var prompt: Bool?
    }
    var source: String
    var created: String
    var archive: Bool
    var conversations: [Item]
    var skipped: [Skipped]
    var settings: Settings
    var missingModels: [Missing]

    enum CodingKeys: String, CodingKey {
        case source, created, archive, conversations, skipped, settings
        case missingModels = "missing_models"
    }

    var hasSettings: Bool { settings.toml == true || settings.prompt == true }
}
