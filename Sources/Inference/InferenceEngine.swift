import CoreVideo
import Dispatch
import Foundation

/// 推理引擎抽象：输入 N×N BGRA pixelBuffer，输出同一 N×N 空间的检测框。
protocol InferenceEngine: AnyObject {
    var name: String { get }
    var inputSize: Int { get }
    func infer(pixelBuffer: CVPixelBuffer) throws -> [Detection]
}

enum InferenceError: LocalizedError {
    case unavailable(String)
    case failed(String)

    var errorDescription: String? {
        switch self {
        case .unavailable(let message): return message
        case .failed(let message): return message
        }
    }
}

/// 引擎工厂：优先 ONNX Runtime，其次 Core ML，最后空引擎（只有协议链路）。
///
/// 模型来源顺序：
/// 1. 用户从「导入模型」放进 `Documents/models/current.*` 的文件
/// 2. App Bundle 根目录 / Models 子目录
/// 3. `Documents/` 根目录
enum InferenceSetup {
    struct Result {
        let engine: InferenceEngine?
        let name: String
        let detail: String
    }

    static func make(inputSize: Int = InputSizeStore.shared.value) -> Result {
        var notes: [String] = []
        let imported = ModelStore.shared.current()?.url

        #if ORT_AVAILABLE
        if let url = onnxURL(preferred: imported) {
            do {
                let engine = try ORTEngine(modelURL: url, inputSize: inputSize)
                return Result(
                    engine: engine,
                    name: engine.name,
                    detail: "\(url.lastPathComponent) · \(ModelStore.sizeText(of: url)) · 输入 \(inputSize)×\(inputSize)"
                )
            } catch {
                notes.append("ORT 加载失败(\(url.lastPathComponent)): \(error.localizedDescription)")
            }
        } else {
            notes.append("未导入模型：请点「导入模型」选择 .onnx")
        }
        #endif

        if let url = coreMLURL(preferred: imported) {
            if let engine = CoreMLEngine(modelURL: url, inputSize: inputSize) {
                return Result(
                    engine: engine,
                    name: engine.name,
                    detail: "\(url.lastPathComponent) · \(ModelStore.sizeText(of: url)) · 输入 \(engine.inputSize)×\(engine.inputSize)"
                )
            }
            notes.append("Core ML 加载失败: \(url.lastPathComponent)")
        }

        notes.append("没有模型时只回空结果，协议链路仍可自测")
        return Result(
            engine: nil,
            name: "未加载模型",
            detail: notes.joined(separator: " · ")
        )
    }

    private static func onnxURL(preferred: URL?) -> URL? {
        if let preferred, preferred.pathExtension.lowercased() == "onnx" {
            return preferred
        }
        return bundledModel(extensions: ["onnx"])
    }

    private static func coreMLURL(preferred: URL?) -> URL? {
        if let preferred, ["mlmodelc", "mlpackage"].contains(preferred.pathExtension.lowercased()) {
            return preferred
        }
        return bundledModel(extensions: ["mlmodelc", "mlpackage"])
    }

    static func bundledModel(extensions: [String]) -> URL? {
        if let url = modelInBundle(extensions: extensions) {
            return url
        }
        return modelInDocuments(extensions: extensions)
    }

    private static func modelInBundle(extensions: [String]) -> URL? {
        for ext in extensions {
            if let urls = Bundle.main.urls(forResourcesWithExtension: ext, subdirectory: nil),
               let url = urls.first {
                return url
            }
            if let urls = Bundle.main.urls(forResourcesWithExtension: ext, subdirectory: "Models"),
               let url = urls.first {
                return url
            }
        }
        return nil
    }

    private static func modelInDocuments(extensions: [String]) -> URL? {
        guard let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else {
            return nil
        }
        guard let items = try? FileManager.default.contentsOfDirectory(
            at: docs,
            includingPropertiesForKeys: nil
        ) else {
            return nil
        }
        let sorted = items.sorted { $0.lastPathComponent < $1.lastPathComponent }
        for ext in extensions {
            if let match = sorted.first(where: { $0.pathExtension == ext }) {
                return match
            }
        }
        return nil
    }
}

/// 一帧 JPEG -> 解码 -> 推理 -> [Detection]，并给出本次推理耗时。
/// 运行在服务端的接收队列（非主线程），只做这一件事。
final class InferCore {
    struct Output {
        var detections: [Detection] = []
        var inferMs: UInt32 = 0
        /// 检测框所在坐标系边长（模型输入边长）
        var inputSize: Int = 320
    }

    private let engine: InferenceEngine?

    /// 每解码出一帧就回调（推理线程），给界面回显用。
    var onPreview: ((CVPixelBuffer, [Detection], Int) -> Void)?
    var onInferError: ((String) -> Void)?

    init(engine: InferenceEngine?) {
        self.engine = engine
    }

    var hasEngine: Bool { engine != nil }
    var engineName: String { engine?.name ?? "未加载模型" }

    func run(jpeg data: Data) -> Output {
        let size = engine?.inputSize ?? InputSizeStore.shared.value
        var output = Output(inputSize: size)

        guard let pixelBuffer = ImageDecoder.pixelBuffer(fromJPEG: data, size: size) else {
            onInferError?("JPEG 解码失败（\(data.count) 字节）")
            return output
        }

        guard let engine else {
            onPreview?(pixelBuffer, [], size)
            return output
        }

        let start = DispatchTime.now()
        var raw: [Detection] = []
        do {
            raw = try engine.infer(pixelBuffer: pixelBuffer)
        } catch {
            onInferError?(error.localizedDescription)
        }
        let elapsedMs = Double(DispatchTime.now().uptimeNanoseconds &- start.uptimeNanoseconds) / 1_000_000

        output.detections = raw
        output.inferMs = UInt32(max(0, elapsedMs.rounded()))
        onPreview?(pixelBuffer, raw, size)
        return output
    }
}
