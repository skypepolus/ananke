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

    private var running: RunningGateway? { model.runningGateway(installation.name) }
    private var portNumber: Int? { Int(port).flatMap { (1...65535).contains($0) ? $0 : nil } }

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

    private func runningRow(_ running: RunningGateway) -> some View {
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
                .help("Stop the gateway and with it its engine; a conversation in progress is interrupted")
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
