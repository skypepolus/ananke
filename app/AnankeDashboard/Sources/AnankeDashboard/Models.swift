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
