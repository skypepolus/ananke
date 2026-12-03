import XCTest
@testable import AnankeDashboard

final class BackendTests: XCTestCase {
    func testNativeRoutingPreservesSandboxAndCompleteStatus() {
        let backend = Backend(python: "/usr/bin/python3", script: "/tmp/dashboard", admin: "/tmp/admin")
        XCTAssertFalse(backend.usesAdmin(["status", "--json"]))
        XCTAssertFalse(backend.usesAdmin(["processes", "--json"]))
        for command in ["prompt", "gateways", "proxies", "gateway-models", "start", "stop", "log", "settings"] {
            XCTAssertTrue(backend.usesAdmin([command, "default"]))
            XCTAssertFalse(backend.usesAdmin([command, "sandbox"]))
            XCTAssertFalse(backend.usesAdmin([command]))
        }
        XCTAssertFalse(backend.usesAdmin(["install", "default"]))
    }

    func testRunsStatusAndSandboxCommandsThroughLegacyBackend() async throws {
        let backend = Backend(python: "/bin/echo", script: "PYTHON_SCRIPT", admin: "/bin/echo")
        for arguments in [["status", "--json"], ["settings", "sandbox", "--json"]] {
            let output = try await backend.run(arguments)
            XCTAssertTrue(String(decoding: output, as: UTF8.self).hasPrefix("PYTHON_SCRIPT "))
        }
        let output = try await backend.run(["settings", "default", "--json"])
        XCTAssertEqual(String(decoding: output, as: UTF8.self), "settings default --json\n")
    }
}
