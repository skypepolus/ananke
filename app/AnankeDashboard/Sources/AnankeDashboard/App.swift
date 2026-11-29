import AppKit
import SwiftUI

@main
struct AnankeDashboardApp: App {
    @StateObject private var model = DashboardModel()

    init() {
        // Started from a terminal with `swift run`, the process is not an application yet.
        NSApplication.shared.setActivationPolicy(.regular)
        NSApplication.shared.activate(ignoringOtherApps: true)
    }

    var body: some Scene {
        WindowGroup("Ananke dashboard") {
            ContentView()
                .environmentObject(model)
                .frame(minWidth: 860, minHeight: 520)
        }
    }
}
