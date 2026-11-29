import Foundation
import SwiftUI

@MainActor
final class DashboardModel: ObservableObject {
    @Published var installations: [Installation] = []
    @Published var processes: [String: ProcessGroup] = [:]
    @Published var selection: String? = "default"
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
}
