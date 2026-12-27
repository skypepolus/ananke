import SwiftUI

/// The models that can be installed, with what each installation already holds, and the install itself: the license is
/// shown first and nothing starts until the user has accepted it.
struct ModelsTab: View {
    @EnvironmentObject var model: DashboardModel
    var installation: Installation
    @State private var choosing: ModelEntry?

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("Models").font(.title3.bold())
                Spacer()
                Button { model.loadModels() } label: { Label("Reload", systemImage: "arrow.clockwise") }
            }
            Text("Models are installed from Hugging Face into \(installation.path). Large sharded checkpoints are " +
                 "converted from range reads without keeping a full local source copy; each row shows that model's " +
                 "download size.")
                .font(.callout).foregroundStyle(.secondary)
            if model.installing || model.installState != nil { progress }
            if !model.modelsError.isEmpty {
                Label(model.modelsError, systemImage: "exclamationmark.triangle").foregroundStyle(.orange)
            }
            if !installation.isLive {
                Label("Attach the sandbox to install models into it.", systemImage: "externaldrive.badge.plus")
                    .foregroundStyle(.secondary)
            }
            ForEach(model.modelEntries) { entry in
                row(entry)
                Divider()
            }
        }
        .onAppear { model.loadModels() }
        .sheet(item: $choosing) { entry in InstallSheet(entry: entry).environmentObject(model) }
    }

    var progress: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text("Installing \(model.installLabel)").font(.headline)
                Spacer()
                if model.installing { Button("Cancel") { model.cancelInstall() } }
                else { Button("Dismiss") { model.installState = nil } }
            }
            ProgressView(value: model.installState?.overall ?? 0)
            Text(model.installState?.line ?? "starting").font(.caption.monospaced()).foregroundStyle(.secondary)
        }
        .padding(10)
        .background(.quaternary.opacity(0.5), in: RoundedRectangle(cornerRadius: 8))
    }

    func row(_ entry: ModelEntry) -> some View {
        HStack(alignment: .top) {
            VStack(alignment: .leading, spacing: 2) {
                HStack {
                    Text(entry.name).font(.headline)
                    ForEach(entry.installed, id: \.self) { precision in
                        Text(precision).font(.caption).padding(.horizontal, 6)
                            .background(Color.green.opacity(0.25), in: Capsule())
                    }
                }
                Text("\(entry.repoId) · \(entry.license)" +
                     (entry.downloadBytes > 0 ? " · \(formatBytes(entry.downloadBytes)) to stream" : ""))
                    .font(.caption).foregroundStyle(.secondary)
                if !entry.installed.isEmpty && entry.runtimeAvailable == false {
                    Label("Weights are installed, but this engine runtime is missing. Run `make upgrade` or " +
                          "reinstall the suite, then reload the dashboard.",
                          systemImage: "exclamationmark.triangle")
                        .font(.caption).foregroundStyle(.orange)
                } else if entry.runtimeAvailable == true {
                    Label("Gateway runtime installed", systemImage: "checkmark.circle")
                        .font(.caption).foregroundStyle(.green)
                }
            }
            Spacer()
            Button(entry.installed.isEmpty ? "Install…" : "Add or rebuild…") { choosing = entry }
                .disabled(model.installing || !installation.isLive)
        }
    }
}

struct InstallSheet: View {
    @EnvironmentObject var model: DashboardModel
    @Environment(\.dismiss) var dismiss
    var entry: ModelEntry
    @State private var accepted = false
    @State private var fp16 = false
    @State private var q4 = true
    @State private var check: Preflight?
    @State private var companions: Set<String> = []

    private var choosesPrecision: Bool { entry.kind == "qwen35" }
    private var isGraniteExtended: Bool {
        entry.name == "granite-4.2-30b-512k-q4_k_m" ||
        entry.name == "granite-4.2-30b-512k-kivi8-g128-q4_k_m"
    }
    private var missingGraniteQuantizer: Bool {
        isGraniteExtended && entry.quantizer == false
    }

    private var precisions: [String] {
        guard choosesPrecision else { return [] }
        return [
            fp16 && entry.precisions.contains("fp16") ? "fp16" : nil,
            q4 && entry.precisions.contains("q4_k_m") ? "q4_k_m" : nil
        ].compactMap { $0 }
    }

    private var diskBytes: Int64 {
        if entry.kind == "gguf" {
            return (entry.sizes["q4_k"] ?? 0) + (entry.sizes["vocabulary"] ?? 0) +
                (entry.sizes["controls"] ?? 0) + (entry.sizes["vision"] ?? 0)
        }
        if isGraniteExtended {
            return (entry.sizes["fp16"] ?? 0) + (entry.sizes["q4_k_m"] ?? 0)
        }
        guard choosesPrecision else { return entry.downloadBytes }
        var total = entry.sizes["vision"] ?? 0
        if fp16 || q4 { total += (entry.sizes["fp16"] ?? 0) }          // Q4_K_M is made from the FP16 file
        if q4 { total += (entry.sizes["q4_k_m"] ?? 0) }
        return total
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Install \(entry.name)").font(.title2.bold())
            Text("\(entry.repoId) at revision \(entry.revision.prefix(10))").font(.callout.monospaced())
                .foregroundStyle(.secondary)
            if entry.textAssetsOnly == true {
                Label("This stage installs only the text assets; the execution engine is not included yet.",
                      systemImage: "exclamationmark.triangle")
                    .font(.callout).foregroundStyle(.orange)
            }
            if !entry.installed.isEmpty && entry.runtimeAvailable == false {
                Label("The AOT installer writes shared weights only. Installing these weights does not add the "
                      + "Granite engine programs; Settings can offer this model after `make upgrade` or a suite reinstall.",
                      systemImage: "exclamationmark.triangle")
                    .font(.callout).foregroundStyle(.orange)
            }
            if choosesPrecision {
                GroupBox("What to keep") {
                    VStack(alignment: .leading, spacing: 6) {
                        if entry.precisions.contains("fp16") {
                            Toggle("FP16 (\(formatBytes(entry.sizes["fp16"] ?? 0)))", isOn: $fp16)
                        }
                        Toggle("Q4_K_M (\(formatBytes(entry.sizes["q4_k_m"] ?? 0)), made from the FP16 file, which is removed " +
                               "afterwards unless FP16 is kept)", isOn: $q4)
                            .disabled(entry.quantizer == false)
                        if entry.quantizer == false {
                            Label("Q4_K_M needs moirae_quantize: run `make moirae_quantize` in moirae.",
                                  systemImage: "exclamationmark.triangle").font(.caption).foregroundStyle(.orange)
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
            if missingGraniteQuantizer {
                Label("Granite 4.2 30B Extended needs moirae_quantize: run "
                      + "`make moirae_quantize` in moirae.",
                      systemImage: "exclamationmark.triangle")
                    .font(.caption).foregroundStyle(.orange)
            }
            if entry.downloadBytes > 0 {
                Text("The download is about \(formatBytes(entry.downloadBytes)) and takes as long as the connection needs; " +
                     "it needs roughly \(formatBytes(diskBytes)) of free disk space while it runs. You can cancel it: the " +
                     "partly written files are removed.").font(.callout)
            } else {
                Text("The size is not known in advance; the download takes as long as the connection needs. You can " +
                     "cancel it: the partly written files are removed.").font(.callout)
            }
            thisMac
            GroupBox("License") {
                VStack(alignment: .leading, spacing: 8) {
                    Text("\(entry.repoId) is distributed under the \(entry.license) license.")
                    HStack {
                        if let url = URL(string: entry.licenseUrl.isEmpty ? entry.repoUrl : entry.licenseUrl) {
                            Link("Read the license", destination: url)
                        }
                        if let url = URL(string: entry.repoUrl) { Link("Model page", destination: url) }
                    }
                    Toggle("I have read the \(entry.license) license and accept it for downloading, converting and using " +
                           "these weights.", isOn: $accepted)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            if let offered = entry.companions, !offered.isEmpty {
                GroupBox("Also install") {
                    VStack(alignment: .leading, spacing: 6) {
                        ForEach(offered, id: \.name) { companion in
                            Toggle("\(companion.name): \(companion.why) (installed after \(entry.name); its own license applies)",
                                   isOn: Binding(get: { companions.contains(companion.name) },
                                                 set: { on in
                                                     if on { companions.insert(companion.name) } else { companions.remove(companion.name) }
                                                 }))
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
            HStack {
                Spacer()
                Button("Cancel") { dismiss() }
                Button("Install") {
                    model.startInstall(entry, precisions: precisions, then: (entry.companions ?? []).map { $0.name }
                        .filter { companions.contains($0) })
                    dismiss()
                }
                .keyboardShortcut(.defaultAction)
                .disabled(!accepted || missingGraniteQuantizer ||
                          (choosesPrecision && precisions.isEmpty) ||
                          !(check?.problems.isEmpty ?? true))
            }
        }
        .padding().frame(width: 600)
        .onAppear { q4 = entry.quantizer != false; fp16 = !q4 }
        .task(id: precisions) {
            check = nil
            check = await model.preflight(entry, precisions: precisions)
        }
    }

    /// Whether this installation's disk and this Mac's memory can take the install, from `preflight`.
    @ViewBuilder private var thisMac: some View {
        GroupBox("This Mac") {
            VStack(alignment: .leading, spacing: 4) {
                if let check {
                    if let needed = check.disk.needed {
                        mark(check.disk.ok, needed == 0
                             ? "Nothing to write (already installed); \(formatBytes(check.disk.free)) free."
                             : "Disk: \(formatBytes(needed)) needed, \(formatBytes(check.disk.free)) free under " +
                               "\(check.disk.path).", failure: .red)
                    } else {
                        mark(true, "Disk: \(formatBytes(check.disk.free)) free under \(check.disk.path); the size is " +
                                   "known when the download starts, and the install stops if it does not fit.")
                    }
                    ForEach(check.memory.runs.keys.sorted(), id: \.self) { precision in
                        if let run = check.memory.runs[precision] {
                            mark(run.ok, "Memory: \(precision) needs about \(formatBytes(run.needed)) to run; this Mac " +
                                         "has \(formatBytes(check.memory.physical)).\(run.ok ? "" : " It can be installed, not run here.")",
                                 failure: .orange)
                        }
                    }
                    if check.memory.runs.isEmpty {
                        mark(true, "Memory: this Mac has \(formatBytes(check.memory.physical)); what the model needs to " +
                                   "run is not estimated.")
                    }
                } else {
                    Text("Checking…").foregroundStyle(.secondary)
                }
            }
            .font(.callout)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private func mark(_ ok: Bool, _ text: String, failure: Color = .red) -> some View {
        Label(text, systemImage: ok ? "checkmark.circle" : (failure == .red ? "xmark.octagon" : "exclamationmark.triangle"))
            .foregroundStyle(ok ? Color.primary : failure)
    }
}
