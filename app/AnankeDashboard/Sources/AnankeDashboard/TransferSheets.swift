import AppKit
import SwiftUI

struct ExportSheet: View {
    @EnvironmentObject var model: DashboardModel
    @Environment(\.dismiss) var dismiss
    @State private var path = ""
    @State private var archive = true
    @State private var conversations = true
    @State private var settings = true

    private var name: String { model.selection ?? "" }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Export \(name)").font(.title2.bold())
            Text("Writes the conversations and settings (default system prompt, built-in MCP choice, live-activity display) " +
                 "to a folder or one archive that Import can take up on this or another Mac. Weights, programs and " +
                 "engine sessions are not included. A conversation a gateway has open is skipped.")
                .font(.callout).foregroundStyle(.secondary)
            Picker("Format", selection: $archive) {
                Text("One archive (.tar.gz)").tag(true)
                Text("A folder").tag(false)
            }
            .pickerStyle(.segmented)
            Toggle("Conversations", isOn: $conversations)
            Toggle("Settings", isOn: $settings)
            HStack {
                TextField("Destination (absolute path)", text: $path).accessibilityLabel("Destination (absolute path)")
                Button("Choose…") { if let chosen = chooseExportDestination(archive: archive, name: name) { path = chosen } }
            }
            HStack {
                Spacer()
                Button("Cancel") { dismiss() }
                Button("Export") {
                    model.exportInstallation(name, to: path, archive: archive, conversations: conversations,
                                             settings: settings)
                    dismiss()
                }
                .keyboardShortcut(.defaultAction)
                .disabled(!(path.hasPrefix("/") || path.hasPrefix("~")) || !(conversations || settings))
            }
        }
        .padding().frame(width: 540)
    }
}

struct ImportSheet: View {
    @EnvironmentObject var model: DashboardModel
    @Environment(\.dismiss) var dismiss
    @State private var source = ""
    @State private var name = ""
    @State private var path = ""
    @State private var info: ExportInfo?

    private var ready: Bool {
        info != nil && !name.isEmpty && (path.hasPrefix("/") || path.hasPrefix("~"))
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Import an export").font(.title2.bold())
            Text("Makes a new sandbox like a clone (programs copied, weights linked to this Mac's) and puts the " +
                 "export's conversations and settings into it. An imported conversation is replayed into a new " +
                 "engine session on its next turn.")
                .font(.callout).foregroundStyle(.secondary)
            HStack {
                TextField("Export (folder or .tar.gz)", text: $source).accessibilityLabel("Export (folder or .tar.gz)")
                Button("Choose…") { if let chosen = chooseExport() { source = chosen } }
            }
            summary
            TextField("New sandbox name", text: $name).accessibilityLabel("New sandbox name")
            HStack {
                TextField("Folder to create (absolute path)", text: $path).accessibilityLabel("Folder to create (absolute path)")
                Button("Choose…") { if let chosen = chooseFolder(create: true) { path = chosen } }
            }
            HStack {
                Spacer()
                Button("Cancel") { dismiss() }
                Button("Import") {
                    model.importExport(source: source, name: name, path: path)
                    dismiss()
                }
                .keyboardShortcut(.defaultAction)
                .disabled(!ready)
            }
        }
        .padding().frame(width: 560)
        .task(id: source) {
            info = nil
            guard source.hasPrefix("/") || source.hasPrefix("~") else { return }
            try? await Task.sleep(nanoseconds: 300_000_000)    // let typing settle
            if Task.isCancelled { return }
            info = await model.inspectExport(source)
        }
    }

    @ViewBuilder private var summary: some View {
        GroupBox("In the export") {
            VStack(alignment: .leading, spacing: 4) {
                if let info {
                    Text("From \(info.source), made \(info.created)\(info.archive ? " (archive)" : "").")
                    Text("\(info.conversations.count) conversation(s); settings: \(info.hasSettings ? "yes" : "none").")
                    ForEach(info.conversations.prefix(5)) { item in
                        Text("• \(item.title.isEmpty ? item.id : item.title) — \(item.messages) messages, \(item.model)")
                            .lineLimit(1).foregroundStyle(.secondary)
                    }
                    if info.conversations.count > 5 {
                        Text("… and \(info.conversations.count - 5) more").foregroundStyle(.secondary)
                    }
                    if !info.skipped.isEmpty {
                        Text("\(info.skipped.count) conversation(s) were not exported when it was made.")
                            .foregroundStyle(.secondary)
                    }
                    ForEach(info.missingModels) { item in
                        Label("This Mac lacks \(item.name)\(item.precisions.isEmpty ? "" : " (\(item.precisions.joined(separator: ", ")))"); " +
                              "install it to continue those conversations.", systemImage: "exclamationmark.triangle")
                            .foregroundStyle(.orange)
                    }
                } else {
                    Text(source.isEmpty ? "Choose an export." : "Reading the export…").foregroundStyle(.secondary)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }
}

@MainActor
func chooseExportDestination(archive: Bool, name: String) -> String? {
    let panel = NSSavePanel()
    panel.canCreateDirectories = true
    panel.nameFieldStringValue = archive ? "\(name).tar.gz" : "\(name).ananke-export"
    panel.prompt = "Choose"
    guard panel.runModal() == .OK, let url = panel.url else { return nil }
    return url.path
}

@MainActor
func chooseExport() -> String? {
    let panel = NSOpenPanel()
    panel.canChooseFiles = true
    panel.canChooseDirectories = true
    panel.prompt = "Choose"
    guard panel.runModal() == .OK, let url = panel.url else { return nil }
    return url.path
}
