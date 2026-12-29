// swift scripts/asterslice_desktop/appkit.swift PREFIX/bin/asterslice COMPARISON
// COMPARISON is the generated six-series synthetic study. Send keys to
// each owned PID only. Never request permissions or capture a whole display.
import AppKit
import ApplicationServices
import ScreenCaptureKit

struct Failure: Error, CustomStringConvertible {
    let description: String
    init(_ message: String) { description = message }
}

func wait<T>(_ label: String, _ read: () throws -> T?) throws -> T {
    let deadline = ProcessInfo.processInfo.systemUptime + 15
    repeat {
        if let result = try read() { return result }
        RunLoop.current.run(until: Date().addingTimeInterval(0.1))
    } while ProcessInfo.processInfo.systemUptime < deadline
    throw Failure("Timed out checking " + label)
}

func attribute(_ node: AXUIElement, _ name: String) -> CFTypeRef? {
    var value: CFTypeRef?
    let status = AXUIElementCopyAttributeValue(node, name as CFString, &value)
    return status == .success ? value : nil
}

func capture<T>(_ request: (@escaping (T?, Error?) -> Void) -> Void) throws -> T {
    let ready = DispatchSemaphore(value: 0)
    var result: Result<T, Error>?
    request { value, error in
        if let value { result = .success(value) }
        else { result = .failure(error ?? Failure("Missing ScreenCaptureKit result")) }
        ready.signal()
    }
    guard ready.wait(timeout: .now() + 5) == .success, let result else {
        throw Failure("ScreenCaptureKit did not respond")
    }
    return try result.get()
}

@available(macOS 14.0, *)
func visible(_ pid: pid_t) throws -> SCWindow? {
    let content: SCShareableContent = try capture {
        SCShareableContent.getExcludingDesktopWindows(true, onScreenWindowsOnly: true, completionHandler: $0)
    }
    let windows = content.windows.filter {
        $0.owningApplication?.processID == pid && $0.title == "AsterSlice" && $0.isOnScreen
    }
    guard windows.count <= 1 else { throw Failure("Ambiguous AsterSlice window") }
    return windows.first
}

struct RGB: Equatable, CustomStringConvertible {
    let r, g, b: UInt8
    init(_ r: UInt8, _ g: UInt8, _ b: UInt8) { self.r = r; self.g = g; self.b = b }
    var description: String { "(\(r),\(g),\(b))" }
}

struct Frame {
    let bitmap: CGContext
    let width, height: Int

    @available(macOS 14.0, *)
    init(_ window: SCWindow, _ scale: Int, _ extent: CGSize) throws {
        let filter = SCContentFilter(desktopIndependentWindow: window)
        guard filter.pointPixelScale == Float(scale), window.frame.width == extent.width,
              window.frame.height >= extent.height else { throw Failure("AppKit geometry changed") }
        width = Int(extent.width) * scale
        height = Int(extent.height) * scale
        let config = SCStreamConfiguration()
        config.width = width
        config.height = Int(window.frame.height) * scale
        config.showsCursor = false
        config.ignoreShadowsSingleWindow = true
        config.colorSpaceName = CGColorSpace.sRGB
        let image: CGImage = try capture {
            SCScreenshotManager.captureImage(contentFilter: filter, configuration: config, completionHandler: $0)
        }
        guard image.width == width, image.height == config.height,
              let color = CGColorSpace(name: CGColorSpace.sRGB),
              let context = CGContext(data: nil, width: image.width, height: image.height,
                  bitsPerComponent: 8, bytesPerRow: image.width * 4, space: color,
                  bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue),
              context.data != nil else { throw Failure("Cannot inspect AsterSlice output") }
        context.draw(image, in: CGRect(x: 0, y: 0, width: image.width, height: image.height))
        bitmap = context
    }

    // All application geometry is in physical client pixels below the title.
    func pixel(_ x: Int, _ y: Int) -> RGB {
        let offset = ((bitmap.height - height + y) * width + x) * 4
        let bytes = bitmap.data!.assumingMemoryBound(to: UInt8.self)
        return RGB(bytes[offset], bytes[offset + 1], bytes[offset + 2])
    }

    func toolbar(pan: Bool) -> String? {
        // The no-study toolbar starts at x=12, with Open 114, series 180,
        // then W/L and Pan 58 each separated by six-pixel gaps. Read above
        // the icons and text, including the right edge of the resized bar.
        // ScreenCaptureKit color-manages the blue highlight. Its red
        // channel is below the toolbar background and both others exceed
        // it. The inactive control must match the background exactly.
        // At 960px the highlighted Series control reaches the right edge.
        // Read the clear toolbar strip above the buttons at y=30...35.
        let idle = pixel(width - 6, 32)
        let active = pixel(pan ? 402 : 338, 40)
        let inactive = pixel(pan ? 338 : 402, 40)
        guard inactive == idle, active.r < idle.r, active.g > idle.g, active.b > idle.b
        else { return "tool pixels active \(active), inactive \(inactive), background \(idle)" }
        return nil
    }

    private var panelWidths: [Int] {
        let available = width - 276 - 2 * 4
        return (0..<3).map { available / 3 + ($0 < available % 3 ? 1 : 0) }
    }

    func activePane() -> Int? {
        // The pointer can enter a pane during a resize. Identify actual
        // selection from the highlighted top border, independently of keys.
        var x = 276
        let borders = panelWidths.map { width in
            defer { x += width + 4 }
            return pixel(x + width / 2, 78)
        }
        return borders.indices.first { index in
            let active = borders[index], idle = borders[(index + 1) % 3]
            return idle == borders[(index + 2) % 3] &&
                active.r < idle.r && active.g > idle.g && active.b > idle.b
        }
    }

    func comparison(inverted: Bool, quarters: Int) -> String? {
        // The synthetic fixture has 0.5 mm columns and 1.5 mm rows. The
        // viewport excludes the 276 px sidebar, 78 px menus/toolbars, 26 px
        // status and 28 px pane headers. Distribute spare columns from left.
        let content = height - 78 - 26 - 28
        var origin = 276
        for (pane, cell) in panelWidths.enumerated() {
            let w = min(Double(cell), Double(content) * 2 / 3)
            let h = w * 3 / 2
            let left = Double(origin) + (Double(cell) - w) / 2
            let top = 78 + 28 + (Double(content) - h) / 2
            for row in 0..<2 {
                for column in 0..<4 {
                    // Stored index 8 starts the mid-slice, with rows reversed
                    // for display. LINEAR VOI after 2*x-20 gives 2*x+108-C.
                    // The fused image intersects P2's first plane (C=107)
                    // two columns over. Only the left half overlaps.
                    // Keep P1 elsewhere, even at full secondary weight.
                    let i = 8 + (1 - row) * 4 + column
                    let first = 2 * (5 + 3 * i)
                    func second(_ index: Int) -> Int { 2 * ((53 + 17 * index) % 113 + 2) }
                    let value: Int
                    switch pane {
                    case 0: value = inverted ? 255 - first : first
                    case 1: value = second(i) + 2
                    case 2 where column < 2:
                        let aligned = second(i - 8 + 2) + 1
                        // Adding half the denominator rounds nonnegative ties up.
                        value = ((4 - quarters) * first + quarters * aligned + 2) / 4
                    default: value = first
                    }
                    let gray = UInt8(value)
                    // Reserve the 2x rail (30), ramp (14) and outline (1).
                    // A 205px pane leaves 205/4 - 45 > 6px in column four.
                    let railStart = origin + cell - (30 + 14 + 1)
                    let x = min(Int(left + (Double(column) + 0.5) * w / 4), railStart - 3)
                    let y = Int(top + (Double(row) + 0.5) * h / 2)
                    for yy in (y - 2)...(y + 2) {
                        for xx in (x - 2)...(x + 2) {
                            let observed = pixel(xx, yy)
                            if observed != RGB(gray, gray, gray) {
                                return "P\(pane+1) cell \(row),\(column) at \(xx),\(yy) expected \(gray), observed \(observed)"
                            }
                        }
                    }
                }
            }
            origin += cell + 4
        }
        return nil
    }
}

@available(macOS 14.0, *)
func qualify(_ executable: URL, _ comparison: URL?) throws {
    let work = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: work, withIntermediateDirectories: false,
                                            attributes: [.posixPermissions: 0o700])
    defer { try? FileManager.default.removeItem(at: work) }
    let app = Process()
    app.currentDirectoryURL = work
    app.executableURL = executable
    app.standardInput = FileHandle.nullDevice
    app.arguments = comparison.map {
        [$0.path, "--series-instance-uid", "2.25.181501",
         "--compare-series-instance-uid", "2.25.181502", "--fusion"]
    } ?? []
    try app.run()
    defer {
        if app.isRunning {
            app.terminate()
            let end = ProcessInfo.processInfo.systemUptime + 2
            while app.isRunning && ProcessInfo.processInfo.systemUptime < end {
                RunLoop.current.run(until: Date().addingTimeInterval(0.05))
            }
            if app.isRunning { kill(app.processIdentifier, SIGKILL) }
        }
    }
    let pid = app.processIdentifier
    func requireOwner() throws {
        var path = [CChar](repeating: 0, count: Int(MAXPATHLEN))
        guard app.isRunning, pid > 0, proc_pidpath(pid, &path, UInt32(path.count)) > 0,
              URL(fileURLWithPath: String(cString: path)).resolvingSymlinksInPath() == executable
        else { throw Failure("Installed AsterSlice process exited or changed") }
    }
    let ax = AXUIElementCreateApplication(pid)
    AXUIElementSetMessagingTimeout(ax, 1)
    let window: AXUIElement = try wait("AsterSlice AX window") {
        try requireOwner()
        return (attribute(ax, "AXWindows") as? [AXUIElement])?.first {
            attribute($0, "AXTitle") as? String == "AsterSlice"
        }
    }
    let original = CGSize(width: 1280, height: 800)
    let requested = CGSize(width: 1120, height: 700)
    func focused() -> Bool {
        NSWorkspace.shared.frontmostApplication?.processIdentifier == pid
            && attribute(window, "AXFocused") as? Bool == true
    }
    let initial: SCWindow = try wait("focused ordinary window") {
        try requireOwner()
        guard focused(), let current = try visible(pid), current.frame.width == original.width,
              current.frame.height >= original.height else { return nil }
        return current
    }
    let scale = Int(SCContentFilter(desktopIndependentWindow: initial).pointPixelScale)
    guard (1...2).contains(scale) else { throw Failure("Unsupported backing scale") }
    let header = initial.frame.height - original.height
    func current(_ extent: CGSize) throws -> SCWindow? {
        try requireOwner()
        guard focused(), let current = try visible(pid), current.windowID == initial.windowID,
              current.frame.size == CGSize(width: extent.width, height: extent.height + header)
        else { return nil }
        return current
    }
    @discardableResult
    func verify(_ label: String, _ extent: CGSize, changed: Bool = false,
                active: Int? = nil, quarters: Int = 2) throws -> Int? {
        var mismatch = "unfocused, absent or incorrectly sized window"
        var matches = 0
        var selection: Int?
        do {
            try wait(label) {
                guard let current = try current(extent) else { matches = 0; return nil as Void? }
                let frame = try Frame(current, scale, extent)
                if comparison != nil {
                    guard let pane = frame.activePane(), active == nil || active == pane else {
                        mismatch = "unexpected selected pane \(String(describing: frame.activePane()))"
                        matches = 0
                        return nil
                    }
                    if selection != pane { matches = 0 }
                    selection = pane
                }
                if let reason = comparison == nil
                    ? frame.toolbar(pan: changed) : frame.comparison(inverted: changed, quarters: quarters) {
                    mismatch = reason
                    matches = 0
                    return nil
                }
                matches += 1
                return matches == 2 ? () : nil
            }
            return selection
        } catch {
            throw Failure("\(label), \(error), last observation \(mismatch)")
        }
    }
    try verify("initial presentation", original)
    func resize(_ extent: CGSize) throws -> Int? {
        try requireOwner()
        var size = CGSize(width: extent.width, height: extent.height + header)
        guard let value = AXValueCreate(.cgSize, &size),
              AXUIElementSetAttributeValue(window, "AXSize" as CFString, value) == .success
        else { throw Failure("Cannot resize owned window") }
        return try verify("resized presentation \(extent)", extent)
    }
    // Exercise the same physical clients as X11, Wayland and Win32.
    _ = try resize(CGSize(width: 960 / scale, height: 680 / scale))
    _ = try resize(CGSize(width: 900 / scale, height: 640 / scale))
    let selection = try resize(requested)
    let source = CGEventSource(stateID: .combinedSessionState)
    func press(_ key: CGKeyCode) throws {
        guard try current(requested) != nil else { throw Failure("Input target lost focus") }
        for down in [true, false] {
            try requireOwner()
            guard let event = CGEvent(keyboardEventSource: source, virtualKey: key, keyDown: down)
            else { throw Failure("Cannot construct key event") }
            event.flags = []
            event.postToPid(pid)
            RunLoop.current.run(until: Date().addingTimeInterval(0.05))
        }
    }
    if comparison == nil {
        try press(46) // M selects Pan.
        try verify("Pan selection", requested, changed: true)
    } else {
        guard var pane = selection else { throw Failure("Missing active pane") }
        print("Pane active after resize", pane + 1)
        for _ in 0..<((3 - pane) % 3) {
            try press(48) // Tab advances the active pane cyclically.
            pane = (pane + 1) % 3
            try verify("next comparison pane", requested, active: pane)
        }
        try press(34) // I inverts the active source only.
        try verify("inverted primary and unchanged secondary and fusion", requested, changed: true, active: 0)
        try press(34)
        try verify("restored comparison", requested, active: 0)
        for panel in [1, 2] {
            try press(48)
            try verify("next comparison pane", requested, active: panel)
        }
        for quarters in [3, 4, 0, 1, 2] {
            try press(3) // F changes the secondary weight on P3.
            let label = "P3 secondary \(25 * quarters)% and both sources"
            try verify(label, requested, active: 2, quarters: quarters)
            print("Verified", label)
        }
        try press(48)
        try verify("returned to primary", requested, active: 0)
    }
    guard try current(requested) != nil, let button = attribute(window, "AXCloseButton"),
          CFGetTypeID(button) == AXUIElementGetTypeID(),
          AXUIElementPerformAction(button as! AXUIElement, kAXPressAction as CFString) == .success
    else { throw Failure("Cannot request native window close") }
    try wait("normal application exit") { app.isRunning ? nil : () }
    guard app.terminationReason == .exit, app.terminationStatus == 0
    else { throw Failure("Unexpected AsterSlice termination \(app.terminationStatus)") }
    let journey = comparison == nil ? "ordinary launch and Pan" : "24 comparison cells, reversible inversion and fusion cycle"
    print("Verified \(journey), pid \(pid), \(scale)x, 1280x800 to 1120x700 via 960x680 and 900x640 physical pixels, AX close and clean exit")
}

do {
    guard #available(macOS 14.0, *) else { throw Failure("Requires macOS 14 or newer") }
    _ = NSApplication.shared
    guard CommandLine.arguments.count == 3, AXIsProcessTrusted(),
          CGPreflightPostEventAccess(), CGPreflightScreenCaptureAccess()
    else { throw Failure("Requires an executable, comparison folder and existing AX, event and capture access") }
    let executable = URL(fileURLWithPath: CommandLine.arguments[1]).resolvingSymlinksInPath()
    let comparison = URL(fileURLWithPath: CommandLine.arguments[2]).resolvingSymlinksInPath()
    try qualify(executable, nil)
    try qualify(executable, comparison)
} catch {
    FileHandle.standardError.write(Data("\(error)\n".utf8))
    exit(1)
}
