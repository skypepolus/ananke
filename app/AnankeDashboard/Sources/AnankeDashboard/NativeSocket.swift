import Darwin
import Foundation

/// A gateway's native socket (moirai/NATIVE_PROTOCOL.md): frames of a 4-byte big-endian length and a JSON object, one
/// exchange per connection. The dashboard uses it for the gateway's events.
enum NativeSocket {
    struct Failure: Error, LocalizedError {
        var message: String
        var errorDescription: String? { message }
    }

    enum Item {
        case subscribed
        case event(Data)    // a gateway event as JSON: its fields are the ones the HTTP stream has
    }

    private static let maxFrame = 32 * 1024 * 1024

    private static func failure(_ what: String) -> Failure {
        Failure(message: "\(what): \(String(cString: strerror(errno)))")
    }

    static func connect(_ path: String) throws -> Int32 {
        let descriptor = socket(AF_UNIX, SOCK_STREAM, 0)
        guard descriptor >= 0 else { throw failure("socket") }
        var address = sockaddr_un()
        address.sun_family = sa_family_t(AF_UNIX)
        let bytes = Array(path.utf8CString)
        guard bytes.count <= MemoryLayout.size(ofValue: address.sun_path) else {
            close(descriptor)
            throw Failure(message: "the socket path is longer than a Unix socket takes")
        }
        withUnsafeMutableBytes(of: &address.sun_path) { buffer in
            for (index, byte) in bytes.enumerated() { buffer[index] = UInt8(bitPattern: byte) }
        }
        let result = withUnsafePointer(to: &address) { pointer in
            pointer.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.connect(descriptor, $0, socklen_t(MemoryLayout<sockaddr_un>.size))
            }
        }
        guard result == 0 else {
            let error = failure("cannot connect to \(path)")
            close(descriptor)
            throw error
        }
        return descriptor
    }

    private static func writeAll(_ descriptor: Int32, _ data: Data) throws {
        var offset = 0
        try data.withUnsafeBytes { buffer in
            while offset < data.count {
                let written = write(descriptor, buffer.baseAddress! + offset, data.count - offset)
                if written < 0 { if errno == EINTR { continue }; throw failure("write") }
                offset += written
            }
        }
    }

    private static func readExactly(_ descriptor: Int32, _ count: Int) throws -> Data? {
        var data = Data(count: count)
        var offset = 0
        try data.withUnsafeMutableBytes { buffer in
            while offset < count {
                let got = read(descriptor, buffer.baseAddress! + offset, count - offset)
                if got < 0 { if errno == EINTR { continue }; throw failure("read") }
                if got == 0 { return }
                offset += got
            }
        }
        return offset == count ? data : nil
    }

    /// The next frame, or nil when the gateway has closed the connection.
    static func readFrame(_ descriptor: Int32) throws -> Data? {
        guard let header = try readExactly(descriptor, 4) else { return nil }
        let length = header.reduce(0) { $0 << 8 | Int($1) }
        guard length > 0, length <= maxFrame else { throw Failure(message: "the gateway sent a bad frame") }
        return try readExactly(descriptor, length)
    }

    static func send(_ descriptor: Int32, _ request: [String: Any]) throws {
        let body = try JSONSerialization.data(withJSONObject: dict(["v": 1], merging: request))
        var frame = Data([UInt8(body.count >> 24 & 255), UInt8(body.count >> 16 & 255),
                          UInt8(body.count >> 8 & 255), UInt8(body.count & 255)])
        frame.append(body)
        try writeAll(descriptor, frame)
    }

    /// One request/one reply operation on the gateway's native protocol.
    static func call(path: String, _ request: [String: Any]) throws -> Data {
        let descriptor = try connect(path)
        defer { close(descriptor) }
        try send(descriptor, request)
        guard let frame = try readFrame(descriptor) else {
            throw Failure(message: "the gateway closed the connection")
        }
        guard let object = try? JSONSerialization.jsonObject(with: frame) as? [String: Any] else {
            throw Failure(message: "the gateway sent an invalid frame")
        }
        if object["ok"] as? Bool == false || object["event"] as? String == "error" {
            let message = (object["error"] as? [String: Any])?["message"] as? String
            throw Failure(message: message ?? "the gateway refused the request")
        }
        return frame
    }

    private static func dict(_ base: [String: Any], merging more: [String: Any]) -> [String: Any] {
        base.merging(more) { _, new in new }
    }

    /// The events of the gateway at `path` (`events.subscribe`), until it closes the connection or the stream is
    /// cancelled, which shuts the socket down and so ends the read.
    static func events(path: String) -> AsyncThrowingStream<Item, Error> {
        AsyncThrowingStream { continuation in
            let descriptor: Int32
            do { descriptor = try connect(path) } catch {
                continuation.finish(throwing: error)
                return
            }
            continuation.onTermination = { _ in shutdown(descriptor, SHUT_RDWR) }
            let reader = Thread {
                defer { close(descriptor) }
                do {
                    try send(descriptor, ["op": "events.subscribe"])
                    while let frame = try readFrame(descriptor) {
                        guard let object = try? JSONSerialization.jsonObject(with: frame) as? [String: Any] else { continue }
                        switch object["event"] as? String {
                        case "subscribed": continuation.yield(.subscribed)
                        case "gateway": continuation.yield(.event(frame))
                        case "error":
                            let message = (object["error"] as? [String: Any])?["message"] as? String
                            throw Failure(message: message ?? "the gateway refused the subscription")
                        default: break
                        }
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            reader.start()
        }
    }
}
