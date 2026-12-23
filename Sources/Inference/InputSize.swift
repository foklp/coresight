import Foundation

/// 模型输入边长：192 / 256 / 320 / 416 / 640。
///
/// 换边长等于换模型输入，必须重建推理引擎；所以界面上改动会触发一次「停监听 → 重载模型」。
/// 默认 320，要跟 iPhone 上导入的 ONNX 模型输入边长对上。
final class InputSizeStore {
    static let shared = InputSizeStore()

    static let options = [192, 256, 320, 416, 640]
    static let defaultSize = 320

    private let lock = NSLock()
    private let defaults: UserDefaults
    private let key = "yolotouch.input_size"
    private var stored: Int

    init(defaults: UserDefaults = .standard) {
        self.defaults = defaults
        let saved = defaults.integer(forKey: key)
        self.stored = Self.options.contains(saved) ? saved : Self.defaultSize
    }

    var value: Int {
        lock.lock()
        defer { lock.unlock() }
        return stored
    }

    /// 返回是否真的发生了变化。
    @discardableResult
    func set(_ size: Int) -> Bool {
        guard Self.options.contains(size) else { return false }
        lock.lock()
        let changed = stored != size
        stored = size
        lock.unlock()
        if changed {
            defaults.set(size, forKey: key)
        }
        return changed
    }
}
