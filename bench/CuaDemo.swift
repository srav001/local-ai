// A disposable, nonactivating AppKit target. The goal exists only in pixels.
import AppKit

let choices = ["Maple", "Cedar", "Orchid", "Birch", "Willow", "Poppy"].shuffled()
let goal = CommandLine.arguments.contains("--none") ? "Lemon" : choices.randomElement()!

final class TaskView: NSView {
    let result = NSTextField(labelWithString: "Waiting for one selection")
    override init(frame: NSRect) {
        super.init(frame: frame)
        for (index, title) in choices.enumerated() {
            let button = NSButton(title: title, target: self, action: #selector(choose(_:)))
            button.frame = NSRect(x: 12 + index * 76, y: 51, width: 76, height: 32)
            addSubview(button)
        }
        result.frame = NSRect(x: 12, y: 18, width: 456, height: 20)
        result.alignment = .center
        result.font = .systemFont(ofSize: 13, weight: .medium)
        result.textColor = .secondaryLabelColor
        addSubview(result)
    }
    required init?(coder: NSCoder) { fatalError() }
    override func draw(_ dirtyRect: NSRect) {
        let text = NSAttributedString(string: "Select " + goal, attributes: [
            .foregroundColor: NSColor.labelColor, .font: NSFont.systemFont(ofSize: 26, weight: .semibold)
        ])
        text.draw(at: NSPoint(x: (bounds.width - text.size().width) / 2, y: 107))
    }
    @objc func choose(_ button: NSButton) {
        let correct = button.title == goal
        result.stringValue = (correct ? "✓ Matched: " : "✗ Selected: ") + button.title
        result.textColor = correct ? .systemGreen : .systemRed
        subviews.compactMap { $0 as? NSButton }.forEach { $0.isEnabled = false }
        DispatchQueue.main.asyncAfter(deadline: .now() + 6) { NSApp.terminate(nil) }
    }
}
let app = NSApplication.shared
app.setActivationPolicy(.accessory)
let frame = NSRect(x: 0, y: 0, width: 480, height: 164)
let window = NSWindow(contentRect: frame, styleMask: [.titled, .closable], backing: .buffered, defer: false)
window.title = "Cua smoke test"
window.contentView = TaskView(frame: frame)
window.isReleasedWhenClosed = false
if let area = NSScreen.main?.visibleFrame {
    window.setFrameOrigin(NSPoint(x: area.maxX - frame.width - 28, y: area.minY + 28))
}
let close = NotificationCenter.default.addObserver(forName: NSWindow.willCloseNotification,
        object: window, queue: .main) { _ in NSApp.terminate(nil) }
window.orderBack(nil)
// The test harness owns the temporary app bundle, never any other process.
Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { _ in
    if !FileManager.default.fileExists(atPath: Bundle.main.bundlePath) { NSApp.terminate(nil) }
}
DispatchQueue.main.asyncAfter(deadline: .now() + 300) { NSApp.terminate(nil) }
app.run()
