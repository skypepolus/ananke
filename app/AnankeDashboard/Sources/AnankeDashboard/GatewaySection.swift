import AppKit
import SwiftUI

/// Start and stop the OpenAI-compatible gateway (moirai) of an installation, with the settings chosen in this window.
struct GatewaySection: View {
    @EnvironmentObject var model: DashboardModel
    var installation: Installation
    @State private var port = "8080"
    @State private var chosen = ""
    @State private var showLog = false
    @State private var suggested = ""    // the port last proposed; a port the user typed instead is left alone
    @State private var proxyPort = "8081"

    private var running: RunningGateway? { model.runningGateway(installation.name) }
    private var portNumber: Int? { Int(port).flatMap { (1...65535).contains($0) ? $0 : nil } }
    private var proxyNumber: Int? { Int(proxyPort).flatMap { (1...65535).contains($0) ? $0 : nil } }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Gateway").font(.title3.bold())
            Text("The OpenAI-compatible server that Chatbox and Continue talk to. It starts detached with this " +
                 "installation's settings below and keeps running when this window closes.")
                .font(.callout).foregroundStyle(.secondary)
            if !installation.isLive {
                Text("Attach this sandbox to run a gateway.").foregroundStyle(.secondary)
            } else if let running {
                runningRow(running)
            } else {
                startRow
            }
            if installation.isLive { proxyRow; idleSuspendRow; diskQuotaRow }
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

    /// An OpenAI proxy (moirai-proxy) in front of the gateway's native socket, started and stopped with it.
    private var proxyRow: some View {
        let saved = model.settings?.proxyPort ?? 0
        return VStack(alignment: .leading, spacing: 2) {
            HStack {
                Toggle("Start an OpenAI proxy beside the gateway", isOn: Binding(
                    get: { saved > 0 },
                    set: { model.setProxyPort($0 ? (proxyNumber ?? 8081) : 0) }))
                    .disabled(model.busy)
                TextField("Port", text: $proxyPort).frame(width: 70).accessibilityLabel("Proxy port")
                Button("Save port") { if let number = proxyNumber { model.setProxyPort(number) } }
                    .disabled(model.busy || proxyNumber == nil || proxyNumber == saved || saved == 0)
            }
            Text("Point Chatbox at the proxy instead of the gateway: it keeps each chat in a conversation of the gateway, so " +
                 "a long chat is compacted and not refused and going back to a chat is quick. It needs the gateway's " +
                 "native socket, which gateways started from here have. It applies the next time a gateway is started from " +
                 "here, and Stop stops both.")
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
        HStack {
            Circle().fill(.green).frame(width: 9, height: 9)
            Text("Running" + (running.url.map { " at \($0)/v1" } ?? "") + " (pid \(running.pid))")
                .textSelection(.enabled)
            Spacer()
            if let url = running.url {
                Button("Copy URL") {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(url + "/v1", forType: .string)
                }
            }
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
        if let free = list.port, port == suggested || port == "8080" {
            port = String(free)
            suggested = port
        }
    }

    @ViewBuilder private var startRow: some View {
        if let list = model.gatewayModels {
            HStack {
                Picker("Default model", selection: $chosen) {
                    ForEach(list.models, id: \.self) { Text($0).tag($0) }
                }
                .frame(maxWidth: 420)
                TextField("Port", text: $port).frame(width: 70).accessibilityLabel("Gateway port")
                Button("Start") {
                    if let number = portNumber { model.startGateway(installation.name, model: chosen, port: number) }
                }
                .disabled(model.busy || portNumber == nil || chosen.isEmpty)
                .help("Start a gateway for this installation")
                if model.busy { ProgressView().controlSize(.small) }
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
