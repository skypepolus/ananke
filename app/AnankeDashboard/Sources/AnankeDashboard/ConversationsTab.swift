import SwiftUI

/// The conversations of an installation, and editing the system prompt of one that no gateway has open.
struct ConversationsTab: View {
    @EnvironmentObject var model: DashboardModel
    var installation: Installation
    @State private var editing: Conversation?

    var body: some View {
        LazyVStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("Conversations").font(.title3.bold())
                Spacer()
                Button { model.reloadConversations() } label: { Label("Reload", systemImage: "arrow.clockwise") }
            }
            Text("A conversation can be edited while no gateway has it open and when it can be replayed (no tool calls " +
                 "or model-specific control tokens). The next turn then replays it into a new engine session.")
                .font(.callout).foregroundStyle(.secondary)
            if !model.conversationsError.isEmpty {
                Label(model.conversationsError, systemImage: "exclamationmark.triangle").foregroundStyle(.orange)
            } else if model.conversations.isEmpty {
                Text(installation.isLive ? "No conversations." : "Attach the sandbox to see its conversations.")
                    .foregroundStyle(.secondary)
            }
            if let total = installation.moirai?.conversations, total > model.conversations.count,
               !model.conversations.isEmpty {
                Text("Showing the newest \(model.conversations.count) of \(total) (\"ananke_dash.py sessions NAME --limit 0\" lists all).")
                    .font(.caption).foregroundStyle(.secondary)
            }
            ForEach(model.conversations) { item in
                row(item)
                Divider()
            }
        }
        .sheet(item: $editing) { item in
            ConversationEditor(conversation: item).environmentObject(model)
        }
    }

    func row(_ item: Conversation) -> some View {
        HStack(alignment: .top) {
            VStack(alignment: .leading, spacing: 2) {
                HStack {
                    Text(item.title.isEmpty ? item.id : item.title).lineLimit(1)
                    Text(item.stateLabel).font(.caption)
                        .padding(.horizontal, 6).background(.quaternary, in: Capsule())
                }
                Text("\(item.id) · \(item.model) · \(item.messages) messages · " +
                     Date(timeIntervalSince1970: item.modified).formatted(date: .abbreviated, time: .shortened))
                    .font(.caption).foregroundStyle(.secondary)
                Text(item.system.isEmpty ? "no system prompt" : item.system)
                    .font(.caption.monospaced()).foregroundStyle(.secondary).lineLimit(2)
                if !item.editable {
                    Text(item.reason).font(.caption).foregroundStyle(.orange)
                }
            }
            Spacer()
            Button("Edit prompt…") { editing = item }.disabled(!item.editable)
        }
    }
}

struct ConversationEditor: View {
    @EnvironmentObject var model: DashboardModel
    @Environment(\.dismiss) var dismiss
    var conversation: Conversation
    @State private var text = ""
    @State private var original = ""
    @State private var loaded = false

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("System prompt of \(conversation.id)").font(.title2.bold())
            Text("Blank removes the system message. The conversation is replayed into a new engine session on its next turn, " +
                 "which takes as long as reading the whole conversation again.")
                .font(.callout).foregroundStyle(.secondary)
            TextEditor(text: $text)
                .font(.body.monospaced())
                .frame(minHeight: 200)
                .overlay(RoundedRectangle(cornerRadius: 6).stroke(.quaternary))
                .disabled(!loaded)
            HStack {
                Spacer()
                Button("Cancel") { dismiss() }
                Button("Save") {
                    model.saveConversationPrompt(id: conversation.id, text: text)
                    dismiss()
                }
                .keyboardShortcut(.defaultAction)
                .disabled(!loaded || text == original)
            }
        }
        .padding().frame(width: 560)
        .task {
            if let current = await model.conversationPrompt(id: conversation.id) {
                text = current
                original = current
                loaded = true
            } else {
                dismiss()
            }
        }
    }
}
