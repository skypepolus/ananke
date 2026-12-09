import SwiftUI

/// The model reasoning, tool calls and context compaction of the running gateway as they happen.
struct ToolsTab: View {
    @EnvironmentObject var model: DashboardModel
    var installation: Installation

    /// The questions clients ask whether a command or an edit may run on their machine (moirai-chat --approvals).
    private var approvalsBox: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Waiting for your answer").font(.title3.bold())
            Text("A client that runs the model's tools asked whether these may run on its machine. The first answer wins.")
                .font(.caption).foregroundStyle(.secondary)
            ForEach(model.approvals) { approval in
                VStack(alignment: .leading, spacing: 4) {
                    Text(approval.summary).font(.body.monospaced()).textSelection(.enabled)
                    if !approval.detail.isEmpty {
                        Text(approval.detail).font(.caption.monospaced()).lineLimit(12).textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding(6).background(.quaternary.opacity(0.5), in: RoundedRectangle(cornerRadius: 6))
                    }
                    HStack {
                        Button("Approve") { model.answerApproval(approval, "approve") }
                        if approval.canSuspend {
                            Button("Approve and stop the model meanwhile") { model.answerApproval(approval, "suspend") }
                                .help("The gateway stops the model while the command runs and starts it again afterwards")
                        }
                        Button("Deny", role: .destructive) { model.answerApproval(approval, "deny") }
                        Spacer()
                        Text("conversation \(approval.conversation)").font(.caption).foregroundStyle(.secondary)
                    }
                    .disabled(model.busy)
                }
                .padding(8)
                .background(.orange.opacity(0.12), in: RoundedRectangle(cornerRadius: 8))
            }
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Toggle(isOn: Binding(get: { model.settings?.toolCalls ?? false }, set: { model.setToolDisplay($0) })) {
                    Text("Show live model activity").font(.title3.bold())
                }
                .disabled(model.settings == nil || !installation.isLive)
                Spacer()
                Text(model.toolStatus).font(.caption).foregroundStyle(.secondary)
                Button("Clear") {
                    model.toolEvents = []
                    model.contextUsage = nil
                }
                .disabled(model.toolEvents.isEmpty && model.contextUsage == nil)
            }
            Text("Connects to the gateway and streams bounded reasoning chunks, context compaction progress, plus MCP, " +
                 "history and client-owned tool requests as they happen. Only activity received while this is open is " +
                 "shown. Reasoning may be sensitive or speculative; do not treat it as the final answer.")
                .font(.callout).foregroundStyle(.secondary)
            if let usage = model.contextUsage {
                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text("Context · \(usage.conversationLabel)")
                        Spacer()
                        Text(String(format: "%.1f%%", usage.percent)).monospacedDigit()
                    }
                    .font(.caption.bold())
                    ProgressView(value: min(max(usage.percent, 0), 100), total: 100)
                        .tint(usage.percent >= 95 ? .red : usage.percent >= 80 ? .orange : .accentColor)
                    Text("\(usage.usedTokens.formatted()) / \(usage.contextTokens.formatted()) tokens" +
                         (usage.model.map { " · \($0)" } ?? ""))
                        .font(.caption2.monospacedDigit()).foregroundStyle(.secondary)
                }
                .padding(8)
                .background(.quaternary.opacity(0.4), in: RoundedRectangle(cornerRadius: 6))
            }
            if !model.approvals.isEmpty { approvalsBox }
            if !installation.isLive {
                Label("Attach the sandbox to follow its gateway.", systemImage: "externaldrive.badge.plus")
                    .foregroundStyle(.secondary)
            } else if model.settings?.toolCalls == true &&
                        model.toolEvents.isEmpty && model.contextUsage == nil {
                Text("Nothing yet.").foregroundStyle(.secondary)
            }
            // An empty scroll view reports a NaN scroll bar position to the accessibility API, so it is only there
            // when there is something in it.
            if !model.toolEvents.isEmpty {
                ScrollViewReader { proxy in
                    ScrollView {
                        LazyVStack(alignment: .leading, spacing: 2) {
                            ForEach(model.toolEvents) { event in
                                Text(event.line)
                                    .font(.caption.monospaced())
                                    .foregroundStyle(event.failed ? Color.red :
                                                        event.isCompaction ? Color.orange :
                                                        event.isReasoning ? Color.secondary : Color.primary)
                                    .lineLimit(event.isReasoning || event.isCompaction ? nil : 3)
                                    .textSelection(.enabled)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                                    .id(event.id)
                            }
                        }
                    }
                    .frame(minHeight: 160, maxHeight: .infinity)
                    .padding(6)
                    .background(.quaternary.opacity(0.4), in: RoundedRectangle(cornerRadius: 6))
                    .onChange(of: model.toolEvents.last?.id) { _ in
                        if let last = model.toolEvents.last { proxy.scrollTo(last.id, anchor: .bottom) }
                    }
                }
                .frame(maxHeight: .infinity, alignment: .topLeading)
            }
        }
    }
}
