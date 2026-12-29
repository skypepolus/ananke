import AppKit
import SwiftUI

/// Start and stop the gateway (moirai) of an installation, and the OpenAI proxy beside it, with the settings chosen in this window.
struct GatewaySection: View {
    @EnvironmentObject var model: DashboardModel
    var installation: Installation
    @State private var chosen = ""
    @State private var showLog = false
    @State private var proxyPort = "8888"

    private var running: RunningGateway? { model.runningGateway(installation.name) }
    private var proxyNumber: Int? { Int(proxyPort).flatMap { (1...65535).contains($0) ? $0 : nil } }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Gateway").font(.title3.bold())
            Text("The gateway serves a local socket for moirai-chat and this window; Chatbox and Continue talk to the " +
                 "OpenAI proxy below. It starts detached with this installation's settings and keeps running when this " +
                 "window closes.")
                .font(.callout).foregroundStyle(.secondary)
            if !installation.isLive {
                Text("Attach this sandbox to run a gateway.").foregroundStyle(.secondary)
            } else if let running {
                runningRow(running)
            } else {
                startRow
            }
            if installation.isLive { allocatorRow; proxyRow; idleSuspendRow; stopOnToolCallRow; stopOnEveryTurnRow; diskQuotaRow }
            DisclosureGroup("Log", isExpanded: $showLog) {
                VStack(alignment: .leading, spacing: 4) {
                    ScrollView {
                        Text(model.gatewayLog.isEmpty ? "Nothing has been logged yet." : model.gatewayLog)
                            .font(.caption.monospaced()).textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .frame(height: 140)
                    .padding(6).background(.quaternary.opacity(0.5), in: RoundedRectangle(cornerRadius: 6))
                    Button("Reload") { model.loadGatewayLog(installation.name) }
                }
            }
            .onChange(of: showLog) { open in if open { model.loadGatewayLog(installation.name) } }
        }
    }

    /// Replace the system allocator only in the gateway and the engines it starts.
    private var allocatorRow: some View {
        let selected = model.settings?.allocator ?? "system"
        let available = model.settings?.proteusAvailable ?? false
        return VStack(alignment: .leading, spacing: 2) {
            Toggle("Use Proteus for the gateway process tree", isOn: Binding(
                get: { selected == "proteus" },
                set: { model.setGatewayAllocator($0 ? "proteus" : "system") }))
                .disabled(model.busy || (!available && selected != "proteus"))
            if available {
                Text("Applies to the next gateway started from here; Moirai and the engine workers inherit the "
                     + "Proteus preload, while the OpenAI proxy remains on system malloc.")
                    .font(.caption).foregroundStyle(.secondary)
            } else {
                let path = model.settings?.proteusLibrary ?? "MOIRAI_PATH/lib/libproteus-cr3.dylib"
                Text("Proteus is not installed at \(path). "
                     + "Run make install from the Myth of Er checkout, then reload Settings.")
                    .font(.caption).foregroundStyle(.orange)
            }
        }
    }

    /// An OpenAI proxy (moirai-proxy) in front of the gateway's native socket, started and stopped with it.
    private var proxyRow: some View {
        let saved = model.settings?.proxyPort ?? 8888
        return VStack(alignment: .leading, spacing: 2) {
            HStack {
                Toggle("Start the OpenAI proxy beside the gateway", isOn: Binding(
                    get: { saved > 0 },
                    set: { model.setProxyPort($0 ? (proxyNumber ?? 8888) : 0) }))
                    .disabled(model.busy)
                TextField("Port", text: $proxyPort).frame(width: 70).accessibilityLabel("Proxy port")
                Button("Save port") { if let number = proxyNumber { model.setProxyPort(number) } }
                    .disabled(model.busy || proxyNumber == nil || proxyNumber == saved || saved == 0)
            }
            Text("Point Chatbox at the proxy (port 8888 unless you change it): it is the only network listener, and it keeps " +
                 "each chat in a conversation of the gateway, so a long chat is compacted and not refused and going back to a " +
                 "chat is quick. It applies the next time a gateway is started from here, and Stop stops both.")
                .font(.caption).foregroundStyle(.secondary)
        }
        .onAppear { if let port = model.settings?.proxyPort, port > 0 { proxyPort = String(port) } }
        .onChange(of: model.settings?.proxyPort) { port in if let port, port > 0 { proxyPort = String(port) } }
    }

    private static let idleChoices: [(label: String, seconds: Int)] = [
        ("Off", 0), ("1 minute", 60), ("2 minutes", 120), ("5 minutes", 300), ("10 minutes", 600)]

    /// Stop a Qwen model that has waited this long for its client's tool results, when memory is short.
    private var idleSuspendRow: some View {
        let current = model.settings?.idleSuspendSeconds ?? 0
        return VStack(alignment: .leading, spacing: 2) {
            Picker("Stop an idle model under memory pressure", selection: Binding(
                get: { Self.idleChoices.contains { $0.seconds == current } ? current : 0 },
                set: { model.setIdleSuspend($0) })) {
                ForEach(Self.idleChoices, id: \.seconds) { Text($0.label).tag($0.seconds) }
            }
            .frame(maxWidth: 460)
            .disabled(model.busy)
            Text("When a coding client has not sent the results of its tool calls for this long and the Mac is short of " +
                 "memory, the model is stopped; the client's next message starts it again. It applies the next time a " +
                 "gateway is started from here.")
                .font(.caption).foregroundStyle(.secondary)
        }
    }

    private var stopOnToolCallRow: some View {
        Toggle("Stop a model upon every tool call", isOn: Binding(
            get: { model.settings?.stopOnToolCall ?? false },
            set: { model.setStopOnToolCall($0) }))
            .disabled(model.busy)
            .help("Stop the active Qwen engine after each client tool-call reply and resume it from the saved checkpoint when the tool results arrive. This applies to the next gateway started here.")
    }

    private var stopOnEveryTurnRow: some View {
        Toggle("Stop a model upon every turn", isOn: Binding(
            get: { model.settings?.stopOnEveryTurn ?? false },
            set: { model.setStopOnEveryTurn($0) }))
            .disabled(model.busy)
            .help("Stop the active Qwen engine after every completed turn, whether or not it called a tool, and resume it from the saved checkpoint on the next message. This applies to the next gateway started here.")
    }

    private static let quotaChoices = [0, 50, 100, 250, 500, 1000, 2000]

    /// One limit for everything the installation keeps on disk; nothing is deleted when it is passed.
    private var diskQuotaRow: some View {
        let current = Int(model.settings?.diskQuotaGib ?? 0)
        let usage = model.diskUsage
        return VStack(alignment: .leading, spacing: 2) {
            HStack {
                Picker("Disk quota", selection: Binding(
                    get: { Self.quotaChoices.contains(current) ? current : 0 },
                    set: { model.setDiskQuota($0) })) {
                    ForEach(Self.quotaChoices, id: \.self) { Text($0 == 0 ? "None" : "\($0) GiB").tag($0) }
                }
                .frame(maxWidth: 260)
                .disabled(model.busy)
                Button("Collect now") { model.collectDisk() }
                    .disabled(model.busy || current == 0)
            }
            if let usage {
                Text("Keeps \(ByteCountFormatter.string(fromByteCount: Int64(usage.total), countStyle: .binary)) " +
                     "(KV caches \(ByteCountFormatter.string(fromByteCount: Int64(usage.caches), countStyle: .binary)), " +
                     "\(usage.conversations) conversations, \(usage.archived) archived)" +
                     (usage.over > 0 ? "; \(ByteCountFormatter.string(fromByteCount: Int64(usage.over), countStyle: .binary)) over the quota" : ""))
                    .font(.caption).foregroundStyle(usage.over > 0 ? .orange : .secondary)
            }
            Text("Over the quota, the least recently used KV caches go first, then whole conversations are archived to one " +
                 "compressed file each (ananke_dash.py disk --restore brings one back). Nothing is deleted. It runs when a " +
                 "gateway is started from here, and the gateway keeps its KV caches to what is left.")
                .font(.caption).foregroundStyle(.secondary)
        }
    }

    @ViewBuilder private func runningRow(_ running: RunningGateway) -> some View {
        HStack(alignment: .firstTextBaseline) {
            Circle().fill(.green).frame(width: 9, height: 9)
            VStack(alignment: .leading, spacing: 2) {
                Text("Running").fontWeight(.semibold)
                if let model = running.model {
                    Text("Loaded model: \(model)" +
                         (running.precision.map { " (\($0))" } ?? ""))
                        .font(.body.monospacedDigit()).textSelection(.enabled)
                } else {
                    Text("No model loaded")
                        .font(.body.monospacedDigit()).foregroundStyle(.secondary)
                }
                if let defaultModel = running.defaultModel {
                    Text("Gateway default: \(defaultModel)")
                        .font(.caption).foregroundStyle(.secondary).textSelection(.enabled)
                }
                Text((running.socket.map { "Socket \($0)" } ?? "Socket unavailable") + " (pid \(running.pid))")
                    .font(.caption).foregroundStyle(.secondary).textSelection(.enabled)
            }
            Spacer()
            Button("Stop") { model.stopGateway(installation.name) }
                .disabled(model.busy)
                .help("Stop the gateway and with it its engine, and its proxy; a conversation in progress is interrupted")
        }
        if let proxy = model.runningProxy(installation.name) {
            HStack {
                Circle().fill(.green).frame(width: 9, height: 9)
                Text("OpenAI proxy" + (proxy.url.map { " at \($0)/v1" } ?? "") + " (pid \(proxy.pid))")
                    .textSelection(.enabled)
                Spacer()
                if let url = proxy.url {
                    Button("Copy URL") {
                        NSPasteboard.general.clearContents()
                        NSPasteboard.general.setString(url + "/v1", forType: .string)
                    }
                }
            }
        }
    }

    private func adopt(_ list: GatewayModels) {
        if chosen.isEmpty || !list.models.contains(chosen) { chosen = list.default }
    }

    @ViewBuilder private var startRow: some View {
        if let list = model.gatewayModels {
            VStack(alignment: .leading, spacing: 4) {
                HStack {
                    Picker("Default model", selection: $chosen) {
                        ForEach(list.models, id: \.self) { Text($0).tag($0) }
                    }
                    .frame(maxWidth: 420)
                    Button("Start") { model.startGateway(installation.name, model: chosen) }
                        .disabled(model.busy || chosen.isEmpty)
                        .help("Start a gateway for this installation")
                    if model.busy { ProgressView().controlSize(.small) }
                }
                let unavailable = model.modelEntries.filter {
                !$0.installed.isEmpty && $0.runtimeAvailable == false
                }
                if !unavailable.isEmpty {
                Label("Weights installed but runtime unavailable for \(unavailable.map(\.name).joined(separator: ", ")). "
                      + "Run `make upgrade` for the suite, then reload.",
                      systemImage: "exclamationmark.triangle")
                    .font(.caption).foregroundStyle(.orange)
                }
            }
            .onAppear { adopt(list) }
            .onChange(of: list) { new in adopt(new) }
        } else if model.gatewayNote.isEmpty {
            ProgressView().controlSize(.small)
        } else {
            Label(model.gatewayNote, systemImage: "exclamationmark.triangle").foregroundStyle(.orange)
        }
    }
}
