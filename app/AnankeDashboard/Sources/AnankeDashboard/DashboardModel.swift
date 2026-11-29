import Foundation
import SwiftUI

@MainActor
final class DashboardModel: ObservableObject {
    @Published var installations: [Installation] = []
    @Published var processes: [String: ProcessGroup] = [:]
    @Published var selection: String? = "default" { didSet { if selection != oldValue { loadDetail() } } }
    @Published var settings: InstallationSettings?
    @Published var conversations: [Conversation] = []
    @Published var conversationsError = ""
    @Published var autoRefresh = true { didSet { schedule() } }
    @Published var interval = 2.0 { didSet { schedule() } }
    @Published var message = ""
    @Published var isError = false
    @Published var busy = false
    @Published var updated: Date?

    private let backend = Backend.locate()
    private var timer: Timer?
    private var scanning = false
    private var lastScan = Date.distantPast

    var selected: Installation? { installations.first { $0.name == selection } }

    init() {
        if backend == nil {
            fail("tools/ananke_dash.py was not found; set ANANKE_DASH_SCRIPT")
        }
        refresh(full: true)
        loadDetail()
        schedule()
    }

    private func schedule() {
        timer?.invalidate()
        timer = nil
        guard autoRefresh else { return }
        timer = Timer.scheduledTimer(withTimeInterval: interval, repeats: true) { [weak self] _ in
            Task { @MainActor in self?.refresh(full: false) }
        }
    }

    private func fail(_ text: String) {
        message = text
        isError = true
    }

    private func succeed(_ text: String) {
        message = text
        isError = false
    }

    /// A full reading also reads the model trees (slow with many models); a light one only the processes' memory.
    func refresh(full: Bool) {
        guard let backend, !scanning else { return }
        let wantFull = full || installations.isEmpty || Date().timeIntervalSince(lastScan) > 20
        scanning = true
        Task {
            defer { scanning = false }
            do {
                if wantFull {
                    let snapshot = try await backend.snapshot(processes: true)
                    installations = snapshot.installations
                    processes = snapshot.processes ?? [:]
                    lastScan = Date()
                    if !installations.contains(where: { $0.name == selection }) { selection = "default" }
                } else {
                    let data = try await backend.run(["processes", "--json"])
                    processes = try JSONDecoder().decode([String: ProcessGroup].self, from: data)
                }
                updated = Date()
            } catch {
                fail(error.localizedDescription)
            }
        }
    }

    private func perform(_ arguments: [String], done: String) {
        guard let backend else { return }
        busy = true
        Task {
            defer { busy = false }
            do {
                _ = try await backend.run(arguments)
                succeed(done)
            } catch {
                fail(error.localizedDescription)
            }
            refresh(full: true)
        }
    }

    func clone(name: String, path: String) {
        perform(["clone", name, path], done: "cloned the default installation into \(name)")
    }

    func attach(path: String, name: String?) {
        var arguments = ["attach", path]
        if let name, !name.isEmpty { arguments += ["--name", name] }
        perform(arguments, done: "attached \(path)")
    }

    func detach(_ name: String, force: Bool) {
        perform(["detach", name] + (force ? ["--force"] : []), done: "detached \(name) (its files stay)")
    }

    func forget(_ name: String) {
        perform(["forget", name], done: "forgot \(name) (its files stay)")
    }

    // ---- settings and conversations ----

    /// Reads the selected installation's settings and conversations.
    func loadDetail() {
        guard let backend, let name = selection else { return }
        settings = nil
        conversations = []
        conversationsError = ""
        let live = installations.first { $0.name == name }?.isLive ?? (name == "default")
        Task {
            do {
                let loaded = try await backend.settings(name)
                if selection == name { settings = loaded }
            } catch {
                fail(error.localizedDescription)
            }
            guard live else { return }
            do {
                let found = try await backend.conversations(name)
                if selection == name { conversations = found }
            } catch {
                if selection == name { conversationsError = error.localizedDescription }
            }
        }
    }

    func reloadConversations() {
        guard let backend, let name = selection else { return }
        Task {
            do {
                let found = try await backend.conversations(name)
                if selection == name { conversations = found; conversationsError = "" }
            } catch {
                conversationsError = error.localizedDescription
            }
        }
    }

    /// Runs one command that changes a setting, then re-reads what it changed.
    private func change(_ arguments: [String], done: String, reload: @escaping () -> Void) {
        guard let backend else { return }
        Task {
            do {
                _ = try await backend.run(arguments)
                succeed(done)
            } catch {
                fail(error.localizedDescription)
            }
            reload()
        }
    }

    func savePrompt(_ text: String) {
        guard let name = selection else { return }
        let command = text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            ? ["prompt", name, "clear"] : ["prompt", name, "set", "--text", text]
        change(command, done: "default system prompt of \(name) saved; new conversations get it") { [weak self] in
            self?.loadDetail()
            self?.refresh(full: true)
        }
    }

    func setMcp(_ server: String, on: Bool) {
        guard let name = selection else { return }
        change(["mcp", name, on ? "on" : "off", server],
               done: "\(server) is \(on ? "on" : "off") for \(name); a gateway reads this when it starts") { [weak self] in
            self?.loadDetail()
            self?.refresh(full: true)
        }
    }

    func saveConversationPrompt(id: String, text: String) {
        guard let name = selection else { return }
        let command = text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            ? ["session-prompt", name, id, "clear"] : ["session-prompt", name, id, "set", "--text", text]
        change(command, done: "system prompt of \(id) changed; its next turn replays the conversation") { [weak self] in
            self?.reloadConversations()
        }
    }

    func conversationPrompt(id: String) async -> String? {
        guard let backend, let name = selection else { return nil }
        do {
            return try await backend.conversationPrompt(name, id: id)
        } catch {
            fail(error.localizedDescription)
            return nil
        }
    }
}
