import AppKit
import SwiftUI

/// The default system prompt, the built-in MCP servers and how to run a gateway with them.
struct SettingsTab: View {
    @EnvironmentObject var model: DashboardModel
    var installation: Installation
    @State private var draft = ""
    @State private var saved = ""

    private var bytes: Int { draft.utf8.count }

    var body: some View {
        VStack(alignment: .leading, spacing: 18) {
            if let settings = model.settings {
                GatewaySection(installation: installation)
                prompt(settings)
                mcp(settings)
                launch(settings)
            } else {
                ProgressView().controlSize(.small)
            }
        }
        .onChange(of: model.settings) { settings in
            if let settings, settings.prompt != saved {
                saved = settings.prompt
                draft = settings.prompt
            }
        }
        .onAppear {
            if let settings = model.settings { saved = settings.prompt; draft = settings.prompt }
        }
    }

    func prompt(_ settings: InstallationSettings) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Default system prompt").font(.title3.bold())
            Text("Opens every new managed conversation that has no system message of its own, replacing the template's " +
                 "default. It is copied into the conversation, so a later edit leaves existing conversations alone. " +
                 "A running gateway picks it up for its next new conversation.")
                .font(.callout).foregroundStyle(.secondary)
            TextEditor(text: $draft)
                .font(.body.monospaced())
                .frame(minHeight: 120, maxHeight: 220)
                .overlay(RoundedRectangle(cornerRadius: 6).stroke(.quaternary))
            HStack {
                Text("\(bytes) of \(settings.maxPromptBytes) bytes")
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(bytes > settings.maxPromptBytes ? Color.red : Color.secondary)
                Spacer()
                Button("Revert") { draft = saved }.disabled(draft == saved)
                Button("Save") {
                    model.savePrompt(draft)
                    saved = draft
                }
                .keyboardShortcut("s", modifiers: .command)
                .disabled(draft == saved || bytes > settings.maxPromptBytes)
            }
        }
    }

    func mcp(_ settings: InstallationSettings) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Built-in MCP servers").font(.title3.bold())
            Text(settings.managed
                 ? "Exactly the servers switched on are offered to models that can call tools."
                 : "Not chosen yet: the gateway's configuration file decides. Switching one on or off takes over.")
                .font(.callout).foregroundStyle(.secondary)
            ForEach(InstallationSettings.servers, id: \.self) { server in
                let state = settings.builtinMcp[server] ?? McpState(on: false, installed: false)
                Toggle(isOn: Binding(get: { state.on }, set: { model.setMcp(server, on: $0) })) {
                    VStack(alignment: .leading) {
                        Text(server)
                        Text(note(server, installed: state.installed)).font(.caption).foregroundStyle(.secondary)
                    }
                }
                .disabled(!state.installed && !state.on)
            }
        }
    }

    func note(_ server: String, installed: Bool) -> String {
        if !installed { return "moirai-\(server) is not installed: make build/moirai-\(server), then make install" }
        switch server {
        case "clock": return "the date, the time and time-zone conversion"
        case "timers": return "timers and alarms that wake a conversation"
        default: return "a scratchpad for draft, compare and revise loops"
        }
    }

    func launch(_ settings: InstallationSettings) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Run a gateway with these settings").font(.title3.bold())
            Text(settings.exports)
                .font(.caption.monospaced()).textSelection(.enabled)
                .padding(8).frame(maxWidth: .infinity, alignment: .leading)
                .background(.quaternary.opacity(0.5), in: RoundedRectangle(cornerRadius: 6))
            HStack {
                Button("Copy exports") {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(settings.exports, forType: .string)
                }
                Text("or: ananke_dash.py run \(settings.name) -- moirai --config FILE")
                    .font(.caption.monospaced()).foregroundStyle(.secondary).textSelection(.enabled)
            }
        }
    }
}
