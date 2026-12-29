// Operate only the Cancel control of our test’s osascript dialog.
// This process never requests Accessibility permission or posts key events.
import ApplicationServices
import Darwin
import Foundation

func fail(_ reason: String) -> Never {
    FileHandle.standardError.write(Data((reason + "\n").utf8))
    exit(1)
}

func childProcesses(_ parent: pid_t) -> [pid_t] {
    var pids = [pid_t](repeating: 0, count: 8)
    let result = pids.withUnsafeMutableBytes {
        proc_listchildpids(parent, $0.baseAddress, Int32($0.count))
    }
    return result > 0 ? pids.filter { $0 > 0 } : []
}

func executable(_ pid: pid_t) -> String? {
    var bytes = [UInt8](repeating: 0, count: 4 * Int(MAXPATHLEN))
    let count = bytes.withUnsafeMutableBytes {
        proc_pidpath(pid, $0.baseAddress, UInt32($0.count))
    }
    guard count > 0 else { return nil }
    return String(bytes: bytes.prefix(Int(count)), encoding: .utf8)
}

func attribute(_ element: AXUIElement, _ name: String) -> CFTypeRef? {
    var value: CFTypeRef?
    guard AXUIElementCopyAttributeValue(element, name as CFString, &value) == .success else {
        return nil
    }
    return value
}

func owned(_ element: AXUIElement, by pid: pid_t) -> Bool {
    var owner: pid_t = 0
    return AXUIElementGetPid(element, &owner) == .success && owner == pid
}

func cancelButton(_ pid: pid_t) -> AXUIElement? {
    let app = AXUIElementCreateApplication(pid)
    AXUIElementSetMessagingTimeout(app, 1)
    guard let windows = attribute(app, kAXWindowsAttribute) as? [AXUIElement] else {
        return nil
    }
    guard windows.count == 1, let dialog = windows.first, owned(dialog, by: pid),
          attribute(dialog, kAXSubroleAttribute) as? String == kAXDialogSubrole else { return nil }
    if let value = attribute(dialog, kAXCancelButtonAttribute),
       CFGetTypeID(value) == AXUIElementGetTypeID() {
        let button = value as! AXUIElement
        guard owned(button, by: pid),
              attribute(button, kAXRoleAttribute) as? String == kAXButtonRole,
              attribute(button, kAXEnabledAttribute) as? Bool == true else { return nil }
        return button
    }
    // Some Open panels omit AXCancelButton. Inspect only the dialog's own
    // groups, never its file list, search field or another process.
    var groups = [dialog]
    var buttons: [AXUIElement] = []
    for _ in 0..<4 {
        var next: [AXUIElement] = []
        for group in groups {
            guard let controls = attribute(group, kAXChildrenAttribute) as? [AXUIElement] else { continue }
            for control in controls where owned(control, by: pid) {
                let role = attribute(control, kAXRoleAttribute) as? String
                if role == kAXGroupRole || role == kAXSplitGroupRole {
                    next.append(control)
                } else if role == kAXButtonRole,
                          attribute(control, kAXTitleAttribute) as? String == "Cancel",
                          attribute(control, kAXEnabledAttribute) as? Bool == true {
                    buttons.append(control)
                }
            }
        }
        groups = next
    }
    return buttons.count == 1 ? buttons.first : nil
}

guard AXIsProcessTrusted() else { fail("macOS AX permission is unavailable. No prompt requested.") }
if CommandLine.arguments == [CommandLine.arguments[0], "--check"] { exit(0) }
guard CommandLine.arguments.count == 2, let test = pid_t(CommandLine.arguments[1]),
      test > 1, childProcesses(getppid()).contains(test),
      let binary = executable(test), URL(fileURLWithPath: binary).lastPathComponent.hasPrefix("ritk_snap-")
else { fail("expected the driver's live ritk_snap test process") }

let deadline = ProcessInfo.processInfo.systemUptime + 20
while ProcessInfo.processInfo.systemUptime < deadline {
    let children = childProcesses(test)
    if children.count == 1, let pid = children.first,
       executable(pid) == "/usr/bin/osascript", let button = cancelButton(pid),
       childProcesses(test) == [pid], executable(pid) == "/usr/bin/osascript",
       owned(button, by: pid) {
        let result = AXUIElementPerformAction(button, kAXPressAction as CFString)
        // A one-command osascript process can exit before AX receives a reply.
        // In that case require the child to have gone away. The driver also
        // requires the application to report and verify actual cancellation.
        if result == .cannotComplete {
            let limit = ProcessInfo.processInfo.systemUptime + 2
            while childProcesses(test).contains(pid) && ProcessInfo.processInfo.systemUptime < limit {
                Thread.sleep(forTimeInterval: 0.05)
            }
            guard !childProcesses(test).contains(pid) else { fail("AX Cancel did not close the picker") }
        } else if result != .success {
            fail("AX Cancel action failed (\(result.rawValue))")
        }
        print("AX Cancel child \(pid) of test \(test), AX result \(result.rawValue)")
        exit(0)
    }
    guard kill(test, 0) == 0 else { fail("Picker test exited before AX cancellation") }
    Thread.sleep(forTimeInterval: 0.08)
}
fail("Timed out waiting for one test-owned osascript Cancel button")
