import Combine
import Foundation
import UIKit

/// iPhone 端「双机·脑端」：收主机发来的 ROI 的 JPEG → YOLO 推理 → 回检测框。
/// 自瞄/注入全部留在安卓主机上，这里只负责看。
final class BrainViewModel: ObservableObject {
    @Published private(set) var isListening = false
    @Published private(set) var statusText = "未监听"
    @Published private(set) var clientText = "未连接"
    @Published private(set) var frames = 0
    @Published private(set) var fps: Double = 0
    @Published private(set) var inferMs: UInt32 = 0
    @Published private(set) var detCount = 0
    @Published private(set) var latestFrame: UIImage?
    @Published private(set) var latestDetections: [Detection] = []
    @Published private(set) var previewInputSize = InputSizeStore.shared.value
    @Published private(set) var engineSummary = "未加载模型"
    @Published private(set) var engineDetail = ""
    @Published private(set) var modelName = "未导入模型"
    @Published private(set) var inputSize: Int = InputSizeStore.shared.value
    @Published var lastError: String?

    /// 端口固定 7900，和安卓主机设置里的默认端口一致
    let port: UInt16 = 7900

    private let server = TCPServer()
    private let coreLock = NSLock()
    private var inferCore = InferCore(engine: nil)
    private var fpsWindowStart = Date()
    private var framesInWindow = 0
    private var lastPreviewAt = Date.distantPast

    init() {
        ModelStore.shared.ensureDirectory()

        server.onStateChange = { [weak self] state in
            DispatchQueue.main.async { self?.apply(state) }
        }
        // 推理必须在本帧回包前完成，所以直接跑在 TCPServer 的接收队列上。
        server.process = { [weak self] body in
            self?.process(body) ?? Data()
        }

        installEngine()
    }

    deinit {
        server.stop()
    }

    // MARK: - 监听

    func toggleListening() {
        if isListening {
            server.stop()
        } else {
            startListening()
        }
    }

    func startListening() {
        frames = 0
        framesInWindow = 0
        fpsWindowStart = Date()
        do {
            try server.start(port: port)
            isListening = true
            statusText = "正在启动…"
        } catch {
            isListening = false
            statusText = "启动失败：\(error.localizedDescription)"
        }
    }

    func stopListening() {
        server.stop()
    }

    // MARK: - 模型与引擎

    func importModel(from url: URL) {
        do {
            _ = try ModelStore.shared.importModel(from: url)
            lastError = nil
            installEngine()
        } catch {
            lastError = "导入失败：\(error.localizedDescription)"
        }
    }

    func deleteModel() {
        do {
            try ModelStore.shared.deleteCurrent()
            lastError = nil
            installEngine()
        } catch {
            lastError = "删除失败：\(error.localizedDescription)"
        }
    }

    /// 清理临时文件和 Core ML 编译缓存，保留当前模型及设置。
    func cleanupTemporaryFiles() -> String {
        ModelStore.shared.cleanupTemporaryFiles().text
    }

    func setInputSize(_ size: Int) {
        if InputSizeStore.shared.set(size) {
            inputSize = size
            server.stop()
            installEngine()
        } else {
            inputSize = InputSizeStore.shared.value
        }
    }

    private func installEngine() {
        let result = InferenceSetup.make(inputSize: InputSizeStore.shared.value)
        let core = InferCore(engine: result.engine)

        core.onPreview = { [weak self] pixelBuffer, detections, size in
            guard let self else { return }
            let now = Date()
            // 预览限速：回显只是给人看，别拖慢回包
            if now.timeIntervalSince(self.lastPreviewAt) < 0.2 { return }
            self.lastPreviewAt = now
            let image = ImageDecoder.cgImage(from: pixelBuffer).map { UIImage(cgImage: $0) }
            DispatchQueue.main.async {
                self.latestFrame = image
                self.latestDetections = detections
                self.previewInputSize = size
            }
        }
        core.onInferError = { [weak self] message in
            DispatchQueue.main.async {
                self?.lastError = "推理错误：\(message)"
            }
        }

        coreLock.lock()
        inferCore = core
        coreLock.unlock()

        engineSummary = result.name
        engineDetail = result.detail
        if let info = ModelStore.shared.current() {
            modelName = info.fileName
        } else {
            modelName = "未导入模型"
        }
        if result.engine == nil {
            lastError = result.detail
        }
    }

    // MARK: - 每帧处理（在 TCPServer 接收队列上同步执行）

    private func process(_ body: Data) -> Data {
        let started = DispatchTime.now()
        guard let request = YTProtocol.decodeRequest(body) else {
            return YTProtocol.encodeResponse(seq: 0, inferMs: 0, totalMs: 0, boxes: [])
        }

        coreLock.lock()
        let core = inferCore
        coreLock.unlock()

        let output = core.run(jpeg: request.jpeg)
        let side = Float(max(output.inputSize, 1))
        let boxes: [YTBox] = output.detections.map { d in
            YTBox(
                classId: Float(d.classId),
                score: d.score,
                x1: d.x1 / side,
                y1: d.y1 / side,
                x2: d.x2 / side,
                y2: d.y2 / side
            )
        }
        let totalMs = UInt32((DispatchTime.now().uptimeNanoseconds &- started.uptimeNanoseconds) / 1_000_000)

        let count = boxes.count
        let inferMs = output.inferMs
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            self.frames += 1
            self.inferMs = inferMs
            self.detCount = count
            self.framesInWindow += 1
            let elapsed = Date().timeIntervalSince(self.fpsWindowStart)
            if elapsed >= 1.0 {
                self.fps = Double(self.framesInWindow) / elapsed
                self.framesInWindow = 0
                self.fpsWindowStart = Date()
            }
        }

        return YTProtocol.encodeResponse(
            seq: request.seq,
            inferMs: inferMs,
            totalMs: totalMs,
            boxes: boxes
        )
    }

    private func apply(_ state: TCPServerState) {
        switch state {
        case .stopped:
            isListening = false
            statusText = "未监听"
            clientText = "未连接"
        case .listening(let port):
            isListening = true
            statusText = "正在监听 :\(port)"
        case .clientConnected(let endpoint):
            clientText = "已连接 \(endpoint)"
        case .clientDisconnected:
            clientText = "未连接"
        case .error(let message):
            statusText = "错误：\(message)"
            lastError = message
        }
    }
}
