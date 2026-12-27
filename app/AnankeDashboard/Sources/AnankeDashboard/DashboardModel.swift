import AppKit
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
    @Published var toolEvents: [ToolEvent] = []
    @Published var contextUsage: ContextUsage?
    @Published var approvals: [Approval] = []    // the questions a client has asked the gateway and nobody has answered
    @Published var toolStatus = "off"
    @Published var gatewayModels: GatewayModels?
    @Published var gatewayNote = ""
    @Published var gatewayLog = ""
    @Published var diskUsage: DiskUsage?
    private var feedTask: Task<Void, Never>?
    private var feedKey = ""
    @Published var autoRefresh = true { didSet { schedule() } }
    @Published var interval = 2.0 { didSet { schedule() } }
    @Published var message = ""
    @Published var isError = false
    @Published var busy = false
    @Published var updated: Date?

    private let backend = Backend.locate()
    private var timer: Timer?
    private var activity: NSObjectProtocol?   // keeps macOS from napping the app while it refreshes
    private var scanning = false
    private var lastScan = Date.distantPast

    var selected: Installation? { installations.first { $0.name == selection } }

    init() {
        if backend == nil {
            fail("ananke-admin was not found; set ANANKE_ADMIN")
        }
        refresh(full: true)
        loadDetail()
        schedule()
        NotificationCenter.default.addObserver(forName: NSApplication.willTerminateNotification, object: nil,
                                               queue: .main) { [weak self] _ in
            // An install left running would go on writing gigabytes with nobody to see it.
            MainActor.assumeIsolated { self?.installProcess?.interrupt() }
        }
    }

    private func schedule() {
        timer?.invalidate()
        timer = nil
        // A window that is not in front is "napped": its timers are throttled to a crawl, which would freeze a live
        // monitor beside another application. Reading memory while it is on is what the user asked for.
        if let activity { ProcessInfo.processInfo.endActivity(activity) }
        activity = nil
        guard autoRefresh else { return }
        activity = ProcessInfo.processInfo.beginActivity(options: .userInitiatedAllowingIdleSystemSleep,
                                                         reason: "Refreshing the dashboard")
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
                    if let name = selection { loadGatewayModels(name) }
                } else {
                    let data = try await backend.run(["processes", "--json"])
                    processes = try JSONDecoder().decode([String: ProcessGroup].self, from: data)
                }
                updated = Date()
                syncFeed()    // a gateway may have started or stopped
            } catch {
                fail(error.localizedDescription)
            }
        }
    }

    private func perform(_ arguments: [String], done: String, then: (() -> Void)? = nil) {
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
            then?()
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

    func exportInstallation(_ name: String, to path: String, archive: Bool, conversations: Bool, settings: Bool) {
        var arguments = ["export", name, path]
        if archive { arguments.append("--archive") }
        if !conversations { arguments.append("--no-conversations") }
        if !settings { arguments.append("--no-settings") }
        perform(arguments, done: "exported \(name) to \(path)")
    }

    func importExport(source: String, name: String, path: String) {
        perform(["import", source, name, path], done: "imported \(source) into \(name)")
    }

    /// What the export at `source` holds; nil (with the reason in `message`) when it is not a usable export.
    func inspectExport(_ source: String) async -> ExportInfo? {
        guard let backend else { return nil }
        do { return try await backend.inspectExport(source) } catch {
            fail(error.localizedDescription)
            return nil
        }
    }

    // ---- the gateway ----

    /// The gateway running against `name`, read from the process list of the last refresh.
    func runningGateway(_ name: String) -> RunningGateway? {
        var stack = processes[name]?.roots ?? []
        var gateway: ProcessNode?
        while let node = stack.popLast() {
            if node.kind == "gateway" { gateway = node }
            stack += node.children
        }
        guard let gateway else { return nil }
        stack = gateway.children
        var engines: [ProcessNode] = []
        while let node = stack.popLast() {
            if node.kind == "engine" && node.model != nil { engines.append(node) }
            stack += node.children
        }
        let words = (gateway.command ?? "").split(separator: " ").map(String.init)
        func option(_ flag: String) -> String? {
            guard let index = words.firstIndex(of: flag), index + 1 < words.count else { return nil }
            return words[index + 1]
        }
        let engine = engines.first
        return RunningGateway(
            pid: gateway.pid, socket: option("--socket"),
            model: engine?.model, precision: engine?.precision,
            defaultModel: gateway.defaultModel)
    }

    /// The OpenAI proxy running against `name`, read from the process list of the last refresh.
    func runningProxy(_ name: String) -> RunningProxy? {
        var stack = processes[name]?.roots ?? []
        while let node = stack.popLast() {
            if node.kind == "proxy" {
                let words = (node.command ?? "").split(separator: " ").map(String.init)
                func option(_ flag: String) -> String? {
                    guard let index = words.firstIndex(of: flag), index + 1 < words.count else { return nil }
                    return words[index + 1]
                }
                let url = option("--port").map { "http://\(option("--host") ?? "127.0.0.1"):\($0)" }
                return RunningProxy(pid: node.pid, url: url)
            }
            stack += node.children
        }
        return nil
    }

    func startGateway(_ name: String, model: String) {
        var arguments = ["start", name]
        if !model.isEmpty { arguments += ["--model", model] }
        perform(arguments, done: "gateway started") { [weak self] in self?.loadGatewayLog(name) }
    }

    func stopGateway(_ name: String) {
        perform(["stop", name, "--force"], done: "gateway stopped") { [weak self] in self?.loadGatewayLog(name) }
    }

    /// What the installation could serve (nil with `gatewayNote` saying why not: no gateway program, no model).
    func loadGatewayModels(_ name: String) {
        guard let backend else { return }
        Task {
            do {
                let found = try JSONDecoder().decode(GatewayModels.self,
                                                     from: try await backend.run(["gateway-models", name, "--json"]))
                if selection == name { gatewayModels = found; gatewayNote = "" }
            } catch {
                if selection == name { gatewayModels = nil; gatewayNote = error.localizedDescription }
            }
        }
    }

    func loadDiskUsage(_ name: String) {
        guard let backend else { return }
        Task {
            let found = try? JSONDecoder().decode(DiskUsage.self, from: try await backend.run(["disk", name, "--json"]))
            if selection == name { diskUsage = found }
        }
    }

    func loadGatewayLog(_ name: String) {
        guard let backend else { return }
        Task {
            let data = try? await backend.run(["log", name, "--lines", "80"])
            if selection == name { gatewayLog = data.map { String(decoding: $0, as: UTF8.self) } ?? "" }
        }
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
        loadModels()
        if !feedKey.hasPrefix(name + "|") {    // another installation: its calls are not these
            stopFeed()
            toolEvents = []
        }
        if settings?.name != name { settings = nil }
        gatewayModels = nil
        gatewayNote = ""
        gatewayLog = ""
        diskUsage = nil
        let ready = installations.first { $0.name == name }?.isLive ?? (name == "default")
        if ready { loadGatewayModels(name); loadGatewayLog(name); loadDiskUsage(name) }
        conversations = []
        conversationsError = ""
        let live = installations.first { $0.name == name }?.isLive ?? (name == "default")
        Task {
            do {
                let loaded = try await backend.settings(name)
                if selection == name {
                    settings = loaded
                    syncFeed()
                }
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

    /// Whether the selected installation's disk and this Mac's memory can take `entry`, nil when it cannot be told.
    func preflight(_ entry: ModelEntry, precisions: [String]) async -> Preflight? {
        guard let backend, let name = selection else { return nil }
        return try? await backend.preflight(name, model: entry.name, precisions: precisions)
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

    // ---- installing model weights ----

    @Published var modelEntries: [ModelEntry] = []
    @Published var modelsError = ""
    @Published var installState: InstallState?
    @Published var installLabel = ""
    private var followingInstalls: [String] = []
    private var installProcess: Process?

    var installing: Bool { installProcess != nil }

    func loadModels() {
        guard let backend, let name = selection else { return }
        Task {
            do {
                let found = try await backend.models(name)
                if selection == name { modelEntries = found; modelsError = "" }
            } catch {
                modelsError = error.localizedDescription
            }
        }
    }

    /// Starts streaming `entry`'s weights into the selected installation; the caller has shown the license and has the
    /// user's acceptance of it.
    /// Installs `entry`; each of `then` (models that go with it, by name) follows when it has been installed.
    func startInstall(_ entry: ModelEntry, precisions: [String], then: [String] = []) {
        guard let backend, let name = selection, installProcess == nil else { return }
        followingInstalls = then
        var arguments = [name, entry.name]
        for precision in precisions { arguments += ["--precision", precision] }
        arguments += ["--accept-license", entry.license]
        installState = nil
        installLabel = "\(entry.name) into \(name)"
        do {
            installProcess = try backend.install(arguments, onState: { [weak self] state in
                Task { @MainActor in self?.installState = state }
            }, finish: { [weak self] status, errors in
                Task { @MainActor in self?.installFinished(status: status, errors: errors, name: entry.name) }
            })
            succeed("installing \(installLabel)")
        } catch {
            fail(error.localizedDescription)
        }
    }

    /// Interrupts the install; the installer removes what it had half written, then exits.
    func cancelInstall() {
        installProcess?.interrupt()
        message = "cancelling \(installLabel); its partial files are removed"
    }

    private func installFinished(status: Int32, errors: String, name: String) {
        installProcess = nil
        if status == 0 {
            succeed("installed \(name)")
            if !followingInstalls.isEmpty {
                let next = followingInstalls.removeFirst()
                loadModels()
                Task {
                    // The list has to be read again before the next model can be found in it.
                    try? await Task.sleep(nanoseconds: 700_000_000)
                    if let entry = modelEntries.first(where: { $0.name == next }) {
                        startInstall(entry, precisions: [], then: followingInstalls)
                    }
                }
                refresh(full: true)
                return
            }
        } else if installState?.cancelled == true || status == 130 {
            followingInstalls = []
            succeed("install of \(name) cancelled")
        } else {
            followingInstalls = []
            let detail = installState?.error.isEmpty == false ? installState!.error : errors
            fail("install of \(name) failed: \(detail.isEmpty ? "exit status \(status)" : detail)")
        }
        loadModels()
        if let name = selection { loadGatewayModels(name) }
        refresh(full: true)
    }

    // ---- the OpenAI proxy beside the gateway ----

    func setGatewayAllocator(_ allocator: String) {
        guard let name = selection else { return }
        change(["allocator", name, allocator],
               done: "gateway allocator \(allocator) for \(name); the next start applies it") { [weak self] in
            self?.loadDetail()
            self?.refresh(full: true)
        }
    }

    /// The port of the proxy that the next gateway started from here gets beside it (0: none).
    func setProxyPort(_ port: Int) {
        guard let name = selection else { return }
        change(["proxy", name, port == 0 ? "off" : String(port)],
               done: port == 0 ? "no proxy beside the next gateway of \(name)" :
                   "a proxy on port \(port) beside the next gateway of \(name)") { [weak self] in
            self?.loadDetail()
        }
    }

    // ---- stopping an idle model under memory pressure ----

    func setIdleSuspend(_ seconds: Int) {
        guard let name = selection else { return }
        let text = seconds == 0 ? "off" : "after \(seconds) s"
        change(["idle-suspend", name, seconds == 0 ? "off" : String(seconds)],
               done: "idle suspend \(text) for \(name); the next gateway started here applies it") { [weak self] in
            self?.loadDetail()
            self?.refresh(full: true)
        }
    }

    func setStopOnToolCall(_ enabled: Bool) {
        guard let name = selection else { return }
        change(["stop-on-tool-call", name, enabled ? "on" : "off"],
               done: "stop on every tool call \(enabled ? "on" : "off") for \(name); the next gateway started here applies it") { [weak self] in
            self?.loadDetail()
            self?.refresh(full: true)
        }
    }

    func setStopOnEveryTurn(_ enabled: Bool) {
        guard let name = selection else { return }
        change(["stop-on-every-turn", name, enabled ? "on" : "off"],
               done: "stop on every turn \(enabled ? "on" : "off") for \(name); the next gateway started here applies it") { [weak self] in
            self?.loadDetail()
            self?.refresh(full: true)
        }
    }

    // ---- the disk quota ----

    func setDiskQuota(_ gib: Int) {
        guard let name = selection else { return }
        change(["disk", name, "--quota", gib == 0 ? "off" : String(gib)],
               done: "disk quota \(gib == 0 ? "off" : "\(gib) GiB") for \(name); a gateway started here applies it") { [weak self] in
            self?.loadDetail()
            self?.refresh(full: true)
        }
    }

    /// Remove the least recently used KV caches, then archive the least recently used conversations, until under the quota.
    func collectDisk() {
        guard let name = selection else { return }
        change(["disk", name, "--collect"], done: "brought \(name) under its disk quota where it could") { [weak self] in
            self?.loadDiskUsage(name)
        }
    }

    // ---- realtime model activity ----

    func setToolDisplay(_ on: Bool) {
        guard let name = selection else { return }
        change(["display", name, on ? "on" : "off"], done: "live model activity \(on ? "on" : "off") for \(name)") { [weak self] in
            self?.loadDetail()
            self?.refresh(full: true)
        }
    }

    func stopFeed(status: String = "off") {
        feedTask?.cancel()
        feedTask = nil
        feedKey = ""
        toolStatus = status
        approvals = []
        contextUsage = nil
    }

    /// Answers a client's question: "approve", "deny" or "suspend" (approve, and stop the model while the command runs).
    func answerApproval(_ approval: Approval, _ decision: String) {
        guard let backend, let name = selection else { return }
        Task {
            do {
                _ = try await backend.answerApproval(name, id: approval.id, decision: decision)
                succeed("\(decision): \(approval.summary)")
                approvals.removeAll { $0.id == approval.id }
            } catch {
                fail(error.localizedDescription)
            }
        }
    }

    /// The questions that were asked before the feed connected.
    private func loadApprovals(_ name: String) async {
        guard let backend, let found = try? await backend.approvals(name) else { return }
        for approval in found where !approvals.contains(where: { $0.id == approval.id }) { approvals.append(approval) }
    }

    private func take(_ event: ApprovalEvent) {
        guard let id = event.approval else { return }
        if event.type == "approval_decided" {
            approvals.removeAll { $0.id == id }
        } else if event.type == "approval_request", !approvals.contains(where: { $0.id == id }) {
            approvals.append(Approval(id: id, conversation: event.conversation ?? "", tool: event.tool ?? "",
                                      summary: event.summary ?? "", detail: event.detail ?? "",
                                      canSuspend: event.canSuspend ?? false))
        }
    }

    /// Keeps one connection to the selected installation's gateway while the display is switched on, and none otherwise.
    func syncFeed() {
        guard let backend, let name = selection else { return }
        let live = installations.first { $0.name == name }?.isLive ?? (name == "default")
        guard live, settings?.toolCalls == true else {
            if feedTask != nil || toolStatus != "off" { stopFeed(); toolEvents = [] }
            return
        }
        Task {
            let running = (try? await backend.gateways(name)) ?? []
            guard selection == name, settings?.toolCalls == true else { return }
            guard let url = running.first.flatMap({ $0.target }) else {
                stopFeed(status: "no gateway is running against \(name)")
                return
            }
            let key = name + "|" + url
            if key == feedKey, feedTask != nil { return }
            stopFeed()
            toolEvents = []
            feedKey = key
            feedTask = Task { await follow(url, name) }
        }
    }

    /// One event of a gateway, as JSON: an approval is kept apart, model activity is shown.
    private func handle(_ payload: Data) {
        if let usage = try? JSONDecoder().decode(ContextUsage.self, from: payload),
           usage.type == "context_usage" {
            contextUsage = usage
            return
        }
        if let asked = try? JSONDecoder().decode(ApprovalEvent.self, from: payload),
           asked.type == "approval_request" || asked.type == "approval_decided" {
            take(asked)
            return
        }
        guard let event = try? JSONDecoder().decode(ToolEvent.self, from: payload),
              event.type == "reasoning" || event.type == "tool_call" ||
              event.type == "tool_result" || event.isCompaction else { return }
        if (event.isReasoning || event.isCompaction), !toolEvents.isEmpty {
            let index = toolEvents.index(before: toolEvents.endIndex)
            var previous = toolEvents[index]
            if previous.append(event) {
                toolEvents[index] = previous
                return
            }
        }
        toolEvents.append(event)
        if toolEvents.count > 300 { toolEvents.removeFirst(toolEvents.count - 300) }
    }

    /// The events through the gateway's native socket (`unix:PATH`), where there is one.
    private func followSocket(_ path: String, _ name: String) async {
        while !Task.isCancelled {
            do {
                toolStatus = "connecting"
                for try await item in NativeSocket.events(path: path) {
                    switch item {
                    case .subscribed:
                        toolStatus = "connected"
                        await loadApprovals(name)
                    case .event(let payload):
                        handle(payload)
                    }
                }
                toolStatus = "disconnected"
            } catch is CancellationError {
                return
            } catch {
                if Task.isCancelled { return }
                toolStatus = "not connected: \(error.localizedDescription)"
            }
            try? await Task.sleep(nanoseconds: 2_000_000_000)
        }
    }

    private func follow(_ base: String, _ name: String) async {
        guard base.hasPrefix("unix:") else { return }
        await followSocket(String(base.dropFirst(5)), name)
    }
}
