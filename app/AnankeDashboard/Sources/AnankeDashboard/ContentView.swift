import AppKit
import SwiftUI

struct ContentView: View {
    @EnvironmentObject var model: DashboardModel
    @State private var showClone = false
    @State private var showAttach = false
    @State private var showExport = false
    @State private var showImport = false
    @State private var confirmForget = false
    @State private var confirmForceDetach = false

    var body: some View {
        VStack(spacing: 0) {
            NavigationSplitView {
                List(model.installations, selection: $model.selection) { installation in
                    SidebarRow(installation: installation, group: model.processes[installation.name],
                               gateway: model.runningGateway(installation.name))
                        .tag(installation.name)
                }
                .navigationSplitViewColumnWidth(min: 240, ideal: 280)
            } detail: {
                if let installation = model.selected {
                    DetailView(installation: installation, group: model.processes[installation.name])
                } else {
                    Text("Select an installation").foregroundStyle(.secondary)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .toolbar {
                ToolbarItemGroup {
                    Toggle(isOn: $model.autoRefresh) {
                        Label("Auto-refresh", systemImage: "arrow.triangle.2.circlepath")
                    }
                    .toggleStyle(.button)
                    Picker("Every", selection: $model.interval) {
                        ForEach([1.0, 2.0, 5.0, 10.0], id: \.self) { Text("\(Int($0)) s").tag($0) }
                    }
                    .frame(width: 80)
                    .disabled(!model.autoRefresh)
                    Button { model.refresh(full: true) } label: { Label("Refresh", systemImage: "arrow.clockwise") }
                }
                ToolbarItemGroup {
                    Button { showClone = true } label: { Label("Clone default", systemImage: "square.on.square") }
                        .help("Clone the default installation into a sandbox (programs copied, AOT weights linked)")
                    Button { showAttach = true } label: { Label("Attach", systemImage: "externaldrive.badge.plus") }
                        .help("Attach a sandbox, perhaps on external storage")
                    Button { showExport = true } label: { Label("Export", systemImage: "square.and.arrow.up") }
                        .help("Write the selected installation's conversations and settings to a folder or archive")
                        .disabled(!(model.selected?.state == "attached" || model.selected?.isDefault == true))
                    Button { showImport = true } label: { Label("Import", systemImage: "square.and.arrow.down") }
                        .help("Import an export into a new sandbox")
                    Button {
                        if let name = model.selection { model.detach(name, force: false) }
                    } label: { Label("Detach", systemImage: "eject") }
                        .disabled(!(model.selected?.state == "attached"))
                    Button { confirmForget = true } label: { Label("Forget", systemImage: "trash") }
                        .disabled(model.selected == nil || model.selected?.isDefault == true)
                }
            }
            Divider()
            statusBar
        }
        .sheet(isPresented: $showClone) { CloneSheet().environmentObject(model) }
        .sheet(isPresented: $showAttach) { AttachSheet().environmentObject(model) }
        .sheet(isPresented: $showExport) { ExportSheet().environmentObject(model) }
        .sheet(isPresented: $showImport) { ImportSheet().environmentObject(model) }
        .confirmationDialog("Forget \(model.selection ?? "")?", isPresented: $confirmForget) {
            Button("Forget (its files stay)", role: .destructive) {
                if let name = model.selection { model.forget(name) }
            }
        }
        .confirmationDialog("Detach with its processes running?", isPresented: $confirmForceDetach) {
            Button("Detach anyway", role: .destructive) {
                if let name = model.selection { model.detach(name, force: true) }
            }
        }
    }

    private var statusBar: some View {
        HStack {
            if model.busy { ProgressView().controlSize(.small) }
            Text(model.message).foregroundStyle(model.isError ? Color.red : Color.secondary).lineLimit(2)
            Spacer()
            if model.isError, model.message.contains("running"), let name = model.selection {
                Button("Detach anyway") { confirmForceDetach = true }
                    .help("Detach \(name) with its processes running")
            }
            if let updated = model.updated {
                Text("updated \(updated.formatted(date: .omitted, time: .standard))").foregroundStyle(.secondary)
            }
        }
        .padding(8)
        .frame(maxWidth: .infinity)
        .background(.bar)
        .fixedSize(horizontal: false, vertical: true)
    }
}

struct SidebarRow: View {
    var installation: Installation
    var group: ProcessGroup?
    var gateway: RunningGateway?

    var color: Color {
        switch installation.state {
        case "missing": return .orange
        case "detached": return .gray
        default: return .green
        }
    }

    var body: some View {
        HStack {
            Circle().fill(color).frame(width: 9, height: 9)
            VStack(alignment: .leading, spacing: 2) {
                Text(installation.name).font(.headline)
                Text(installation.state == "default" ? installation.path : "\(installation.state) · \(installation.path)")
                    .font(.caption).foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle)
            }
            Spacer()
            if let gateway {
                Text(gateway.model.map { "loaded \($0)" } ?? "gateway idle")
                    .font(.caption.monospacedDigit()).foregroundStyle(.green)
                    .lineLimit(1).truncationMode(.middle)
                    .help("Loaded model \(gateway.model ?? "none")" +
                          (gateway.defaultModel.map { "; gateway default \($0)" } ?? "") +
                          (gateway.socket.map { "; socket \($0)" } ?? ""))
            }
            if let group, group.count > 0 {
                Text(formatBytes(group.footprint)).font(.caption.monospacedDigit())
                    .padding(.horizontal, 6).padding(.vertical, 2).background(.quaternary, in: Capsule())
            }
        }
    }
}

struct DetailView: View {
    var installation: Installation
    var group: ProcessGroup?
    @State private var tab = "overview"

    var body: some View {
        Group {
            if tab == "tools" {
                detail
                    .frame(maxHeight: .infinity, alignment: .topLeading)
            } else {
                ScrollView {
                    detail
                }
            }
        }
    }

    private var detail: some View {
        VStack(alignment: .leading, spacing: 16) {
            header
            Picker("", selection: $tab) {
                Text("Overview").tag("overview")
                Text("Settings").tag("settings")
                Text("Conversations").tag("conversations")
                Text("Activity").tag("tools")
                Text("Models").tag("models")
            }
            .pickerStyle(.segmented).labelsHidden().frame(maxWidth: 620)
            switch tab {
            case "models":
                ModelsTab(installation: installation)
            case "settings":
                SettingsTab(installation: installation)
            case "conversations":
                ConversationsTab(installation: installation)
            case "tools":
                ToolsTab(installation: installation)
            default:
                if installation.state == "missing" {
                    Label("The directory is not reachable. Is its volume mounted?",
                          systemImage: "externaldrive.trianglebadge.exclamationmark")
                        .foregroundStyle(.orange)
                } else if installation.state == "detached" {
                    Label("Detached: attach it again to use it, or forget it.", systemImage: "eject")
                        .foregroundStyle(.secondary)
                }
                if let moirae = installation.moirae { modelTable(moirae) }
                processes
            }
        }
        .padding()
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    var header: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(installation.name).font(.largeTitle.bold())
            Text(installation.path).font(.callout.monospaced()).foregroundStyle(.secondary).textSelection(.enabled)
            if !installation.clonedFrom.isEmpty {
                Text("cloned from \(installation.clonedFrom)").font(.caption).foregroundStyle(.secondary)
            }
            if let moirae = installation.moirae, let moirai = installation.moirai {
                Text("\(moirae.sessions) engine session(s) · \(moirai.conversations) conversation(s)")
                    .font(.caption).foregroundStyle(.secondary)
            }
        }
    }

    func modelTable(_ moirae: MoiraeInfo) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Models").font(.title3.bold())
            if moirae.broken > 0 {
                Label("\(moirae.broken) broken link(s): the files they point to are gone", systemImage: "exclamationmark.triangle")
                    .foregroundStyle(.orange)
            }
            Grid(alignment: .leading, horizontalSpacing: 18, verticalSpacing: 4) {
                GridRow {
                    Text("Model").bold(); Text("Precisions").bold(); Text("Weights").bold(); Text("Linked").bold()
                }
                Divider()
                ForEach(moirae.models) { model in
                    GridRow {
                        Text(model.name)
                        Text(model.precisions.isEmpty ? "–" : model.precisions.joined(separator: ", "))
                        Text(formatBytes(model.aotBytes)).monospacedDigit()
                        Text(model.broken > 0 ? "broken" : (model.linked > 0 ? "\(model.linked)" : "–"))
                            .foregroundStyle(model.broken > 0 ? Color.orange : Color.secondary)
                    }
                }
            }
        }
    }

    var processes: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Processes").font(.title3.bold())
            if let group, group.count > 0 {
                Text("\(group.count) process(es) · footprint \(formatBytes(group.footprint)) · RSS \(formatBytes(group.rss))")
                    .foregroundStyle(.secondary)
                OutlineGroup(group.roots, children: \.outline) { node in
                    HStack {
                        Text(node.kind).font(.caption).padding(.horizontal, 6).background(.quaternary, in: Capsule())
                        Text(node.name)
                        Text("pid \(node.pid)").foregroundStyle(.secondary)
                        Spacer()
                        Text(formatBytes(node.footprint)).monospacedDigit()
                        Text("rss \(formatBytes(node.rss))").foregroundStyle(.secondary).monospacedDigit()
                    }
                }
            } else {
                Text("No process runs here.").foregroundStyle(.secondary)
            }
        }
    }
}

struct CloneSheet: View {
    @EnvironmentObject var model: DashboardModel
    @Environment(\.dismiss) var dismiss
    @State private var name = ""
    @State private var path = ""

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Clone the default installation").font(.title2.bold())
            Text("Programs are copied; AOT weights are symbolic links to the default's, so nothing large is duplicated. " +
                 "A clone on external storage still reads its weights from the default's volume.")
                .font(.callout).foregroundStyle(.secondary)
            TextField("Sandbox name", text: $name).accessibilityLabel("Sandbox name")
            HStack {
                TextField("Folder to create (absolute path)", text: $path).accessibilityLabel("Folder to create (absolute path)")
                Button("Choose…") { if let chosen = chooseFolder(create: true) { path = chosen } }
            }
            HStack {
                Spacer()
                Button("Cancel") { dismiss() }
                Button("Clone") {
                    model.clone(name: name, path: path)
                    dismiss()
                }
                .keyboardShortcut(.defaultAction)
                .disabled(name.isEmpty || !path.hasPrefix("/") && !path.hasPrefix("~"))
            }
        }
        .padding().frame(width: 520)
    }
}

struct AttachSheet: View {
    @EnvironmentObject var model: DashboardModel
    @Environment(\.dismiss) var dismiss
    @State private var path = ""
    @State private var name = ""

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Attach a sandbox").font(.title2.bold())
            Text("Choose a folder holding moirae/ and moirai/. A sandbox on an external drive is registered under " +
                 "~/.ananke and shows as missing while the drive is away.")
                .font(.callout).foregroundStyle(.secondary)
            HStack {
                TextField("Sandbox folder", text: $path).accessibilityLabel("Sandbox folder")
                Button("Choose…") { if let chosen = chooseFolder(create: false) { path = chosen } }
            }
            TextField("Name (optional)", text: $name).accessibilityLabel("Name (optional)")
            HStack {
                Spacer()
                Button("Cancel") { dismiss() }
                Button("Attach") {
                    model.attach(path: path, name: name)
                    dismiss()
                }
                .keyboardShortcut(.defaultAction)
                .disabled(path.isEmpty)
            }
        }
        .padding().frame(width: 520)
    }
}

@MainActor
func chooseFolder(create: Bool) -> String? {
    let panel = NSOpenPanel()
    panel.canChooseFiles = false
    panel.canChooseDirectories = true
    panel.canCreateDirectories = true
    panel.prompt = create ? "Choose parent" : "Choose"
    guard panel.runModal() == .OK, let url = panel.url else { return nil }
    // A clone needs a folder that does not exist yet; propose one inside the chosen parent.
    return create ? url.appendingPathComponent("moirae-sandbox").path : url.path
}
