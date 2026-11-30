import SwiftUI

/// The tool calls of the installation's running gateway as they happen; nothing is connected until the option is on.
struct ToolsTab: View {
    @EnvironmentObject var model: DashboardModel
    var installation: Installation

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Toggle(isOn: Binding(get: { model.settings?.toolCalls ?? false }, set: { model.setToolDisplay($0) })) {
                    Text("Show tool calls in real time").font(.title3.bold())
                }
                .disabled(model.settings == nil || !installation.isLive)
                Spacer()
                Text(model.toolStatus).font(.caption).foregroundStyle(.secondary)
                Button("Clear") { model.toolEvents = [] }.disabled(model.toolEvents.isEmpty)
            }
            Text("Connects to the gateway running against this installation and lists each MCP tool call and history " +
                 "search as it starts and ends. Only calls made while this is open are shown; the full record is in the " +
                 "conversation. A gateway that needs a bearer token is read from ANANKE_GATEWAY_TOKEN.")
                .font(.callout).foregroundStyle(.secondary)
            if !installation.isLive {
                Label("Attach the sandbox to follow its gateway.", systemImage: "externaldrive.badge.plus")
                    .foregroundStyle(.secondary)
            } else if model.settings?.toolCalls == true && model.toolEvents.isEmpty {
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
                                    .foregroundStyle(event.failed ? Color.red : Color.primary)
                                    .lineLimit(3)
                                    .textSelection(.enabled)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                                    .id(event.id)
                            }
                        }
                    }
                    .frame(minHeight: 160, maxHeight: 360)
                    .padding(6)
                    .background(.quaternary.opacity(0.4), in: RoundedRectangle(cornerRadius: 6))
                    .onChange(of: model.toolEvents.count) { _ in
                        if let last = model.toolEvents.last { proxy.scrollTo(last.id, anchor: .bottom) }
                    }
                }
            }
        }
    }
}
