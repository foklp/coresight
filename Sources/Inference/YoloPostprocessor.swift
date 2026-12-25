import Foundation

/// YOLO 输出解码（通用版，不写死类别数/锚点数）：
/// 1. 经典输出 `[1, C, N]`，也兼容转置写法 `[1, N, C]`，N 由模型自己决定（756 / 1344 / 2100 / 4032 / 8400…）。
///    头部有两种，按通道数 C 区分：
///    - YOLOv8/v11/v26 头：C = 4 + 类数，逐通道只有类别分数，置信度 = max(cls)
///    - YOLOv5/v7 头：C = 5 + 类数，ch4 是 objectness，置信度 = objectness × max(cls)
/// 2. End-to-end 输出 `[1, N, 6]`（每行 x1, y1, x2, y2, score, classId）
///
/// 输出坐标在模型输入像素空间（0..inputSize），做完置信度过滤 + 逐类 NMS 后交给上层。
struct YoloPostprocessor {
    let inputSize: Int
    let confThreshold: Float
    let iouThreshold: Float
    let maxDetections: Int
    /// 模型类别数（来自 ONNX metadata 的 names）；nil 表示未知，此时按通道数兜底推断头部类型
    let classCount: Int?
    /// 类别名（来自 metadata，暂时仅暴露供后续角色映射使用）
    let classNames: [String]

    init(
        inputSize: Int,
        confThreshold: Float = 0.25,
        iouThreshold: Float = 0.45,
        maxDetections: Int = 100,
        classCount: Int? = nil,
        classNames: [String] = []
    ) {
        self.inputSize = inputSize
        self.confThreshold = confThreshold
        self.iouThreshold = iouThreshold
        self.maxDetections = maxDetections
        self.classCount = classCount
        self.classNames = classNames
    }

    func decode(tensors: [(values: [Float], shape: [Int])]) -> [Detection] {
        var all: [Detection] = []
        for t in tensors {
            all.append(contentsOf: candidates(values: t.values, shape: t.shape))
        }
        guard !all.isEmpty else { return [] }
        return Self.nms(all, iouThreshold: iouThreshold, maxDetections: maxDetections)
    }

    func decode(values: [Float], shape: [Int]) -> [Detection] {
        decode(tensors: [(values, shape)])
    }

    private func candidates(values: [Float], shape: [Int]) -> [Detection] {
        let dims = shape.filter { $0 > 0 }
        guard dims.count >= 2 else { return [] }

        let a = dims[dims.count - 2]
        let b = dims[dims.count - 1]

        // End-to-end：[N, 6]，N 一般就是 max_det（300）
        if b == 6 && a > 0 && a <= 1000 {
            return endToEnd(values, rows: a)
        }

        // 经典 [C, anchors] / [anchors, C]
        let channels: Int
        let anchors: Int
        let channelMajor: Bool
        if b > a {
            channels = a
            anchors = b
            channelMajor = true   // values[c * anchors + i]
        } else {
            channels = b
            anchors = a
            channelMajor = false  // values[i * channels + c]
        }
        guard channels >= 5, anchors > 0, values.count >= channels * anchors else { return [] }

        // 带 objectness 的 YOLOv5/v7 头单独走一条分支；其余保持 v8 读法不变。
        if Self.hasObjectness(channels: channels, classCount: classCount) {
            return objectnessCandidates(values, channels: channels, anchors: anchors, channelMajor: channelMajor)
        }

        var found: [Detection] = []
        found.reserveCapacity(64)
        for i in 0..<anchors {
            let base = channelMajor ? i : i * channels
            let step = channelMajor ? anchors : 1

            let cx = values[base]
            let cy = values[base + step]
            let w = values[base + 2 * step]
            let h = values[base + 3 * step]
            guard cx.isFinite, cy.isFinite, w.isFinite, h.isFinite else { continue }
            guard w > 0, h > 0 else { continue }

            var best: Float = 0
            var bestClass = -1
            for c in 4..<channels {
                let s = values[base + c * step]
                if s.isFinite && s > best {
                    best = s
                    bestClass = c - 4
                }
            }
            guard bestClass >= 0, best >= confThreshold else { continue }

            let det = Detection(
                x1: cx - w / 2,
                y1: cy - h / 2,
                x2: cx + w / 2,
                y2: cy + h / 2,
                score: best,
                classId: bestClass
            )
            found.append(Self.clamped(det, size: Float(inputSize)))
        }
        return found
    }

    /// 头部判定（只看通道数 C）：
    /// - 类别数已知：C == 类数 + 5 → YOLOv5 头；C == 类数 + 4 → YOLOv8 头
    /// - 类别数未知：C == 7 → YOLOv5 头（nc=2）；C == 6 及其它 → YOLOv8 头（保持原有行为）
    static func hasObjectness(channels: Int, classCount: Int?) -> Bool {
        if let classCount, classCount > 0 {
            if channels == classCount + 5 { return true }
            if channels == classCount + 4 { return false }
        }
        return channels == 7
    }

    /// YOLOv5/v7 头：`cx, cy, w, h, objectness, cls0, cls1, …`
    /// 置信度 = objectness × max(cls)，类别下标从 ch4 之后算起（0 基）。
    private func objectnessCandidates(
        _ values: [Float],
        channels: Int,
        anchors: Int,
        channelMajor: Bool
    ) -> [Detection] {
        var found: [Detection] = []
        found.reserveCapacity(64)
        for i in 0..<anchors {
            let base = channelMajor ? i : i * channels
            let step = channelMajor ? anchors : 1

            let cx = values[base]
            let cy = values[base + step]
            let w = values[base + 2 * step]
            let h = values[base + 3 * step]
            guard cx.isFinite, cy.isFinite, w.isFinite, h.isFinite else { continue }
            guard w > 0, h > 0 else { continue }

            let objectness = values[base + 4 * step]
            guard objectness.isFinite, objectness > 0 else { continue }

            var best: Float = 0
            var bestClass = -1
            for c in 5..<channels {
                let s = values[base + c * step]
                if s.isFinite && s > best {
                    best = s
                    bestClass = c - 5
                }
            }
            guard bestClass >= 0 else { continue }

            let conf = objectness * best
            guard conf.isFinite, conf >= confThreshold else { continue }

            let det = Detection(
                x1: cx - w / 2,
                y1: cy - h / 2,
                x2: cx + w / 2,
                y2: cy + h / 2,
                score: conf,
                classId: bestClass
            )
            found.append(Self.clamped(det, size: Float(inputSize)))
        }
        return found
    }

    private func endToEnd(_ values: [Float], rows: Int) -> [Detection] {
        let stride = 6
        let count = min(rows, values.count / stride)
        var found: [Detection] = []
        found.reserveCapacity(min(count, 64))
        for i in 0..<count {
            let b = i * stride
            let score = values[b + 4]
            guard score.isFinite, score >= confThreshold else { continue }
            let rawClass = values[b + 5]
            guard rawClass.isFinite else { continue }
            let classId = Int(rawClass.rounded())
            guard classId >= 0 else { continue }

            let ax = values[b], ay = values[b + 1]
            let bx = values[b + 2], by = values[b + 3]
            guard ax.isFinite, ay.isFinite, bx.isFinite, by.isFinite else { continue }

            let det = Detection(
                x1: min(ax, bx),
                y1: min(ay, by),
                x2: max(ax, bx),
                y2: max(ay, by),
                score: score,
                classId: classId
            )
            found.append(Self.clamped(det, size: Float(inputSize)))
        }
        return found
    }

    /// 有些导出把坐标归一化到 0..1，这里自适应还原再裁到输入范围内。
    static func clamped(_ d: Detection, size: Float) -> Detection {
        var det = d
        if det.x2 <= 2.0 && det.y2 <= 2.0 && det.width <= 2.0 && det.height <= 2.0 {
            det.x1 *= size
            det.y1 *= size
            det.x2 *= size
            det.y2 *= size
        }
        det.x1 = min(max(det.x1, 0), size)
        det.y1 = min(max(det.y1, 0), size)
        det.x2 = min(max(det.x2, 0), size)
        det.y2 = min(max(det.y2, 0), size)
        return det
    }

    /// 逐类贪心 NMS，与 Android 端的逻辑保持一致。
    static func nms(_ input: [Detection], iouThreshold: Float, maxDetections: Int) -> [Detection] {
        guard !input.isEmpty else { return [] }
        let sorted = input.sorted { $0.score > $1.score }

        var suppressed = [Bool](repeating: false, count: sorted.count)
        var kept: [Detection] = []
        kept.reserveCapacity(min(sorted.count, maxDetections))

        for i in 0..<sorted.count {
            if suppressed[i] { continue }
            let a = sorted[i]
            kept.append(a)
            if kept.count >= maxDetections { break }
            for j in (i + 1)..<sorted.count where !suppressed[j] {
                guard sorted[j].classId == a.classId else { continue }
                if a.iou(sorted[j]) > iouThreshold {
                    suppressed[j] = true
                }
            }
        }
        return kept
    }
}
