import Foundation

/// 主机发来的请求包体：'YTC1' | seq u32 | tsMs u32 | jpegLen u32 | jpeg...
struct YTRequest {
    let seq: UInt32
    let tsMs: UInt32
    let jpeg: Data
}

/// 一个检测框：坐标是相对 ROI 的 0..1 归一化值（左上原点）。
struct YTBox {
    var classId: Float
    var score: Float
    var x1: Float
    var y1: Float
    var x2: Float
    var y2: Float
}

/// 回包：'YTS1' | seq u32 | inferMs u32 | totalMs u32 | count u16 | flags u16 | count * 6*f32
enum YTProtocol {
    static let requestHeaderSize = 16
    static let responseHeaderSize = 20
    static let boxSize = 24

    static func decodeRequest(_ body: Data) -> YTRequest? {
        guard body.count >= requestHeaderSize else { return nil }
        let b = [UInt8](body)
        guard b[0] == 0x59, b[1] == 0x54, b[2] == 0x43, b[3] == 0x31 else { return nil } // "YTC1"
        let seq = readU32(b, 4)
        let tsMs = readU32(b, 8)
        let jpegLen = readU32(b, 12)
        guard jpegLen > 0, Int(jpegLen) == body.count - requestHeaderSize else { return nil }
        let jpeg = body.subdata(in: requestHeaderSize..<body.count)
        return YTRequest(seq: seq, tsMs: tsMs, jpeg: jpeg)
    }

    static func encodeResponse(seq: UInt32, inferMs: UInt32, totalMs: UInt32, boxes: [YTBox]) -> Data {
        var data = Data(capacity: responseHeaderSize + boxes.count * boxSize)
        data.append(contentsOf: [0x59, 0x54, 0x53, 0x31]) // "YTS1"
        appendU32(seq, to: &data)
        appendU32(inferMs, to: &data)
        appendU32(totalMs, to: &data)
        appendU16(UInt16(min(boxes.count, Int(UInt16.max))), to: &data)
        appendU16(0, to: &data)
        for box in boxes {
            appendF32(box.classId, to: &data)
            appendF32(box.score, to: &data)
            appendF32(box.x1, to: &data)
            appendF32(box.y1, to: &data)
            appendF32(box.x2, to: &data)
            appendF32(box.y2, to: &data)
        }
        return data
    }

    private static func readU32(_ bytes: [UInt8], _ offset: Int) -> UInt32 {
        UInt32(bytes[offset])
            | (UInt32(bytes[offset + 1]) << 8)
            | (UInt32(bytes[offset + 2]) << 16)
            | (UInt32(bytes[offset + 3]) << 24)
    }

    private static func appendU16(_ value: UInt16, to data: inout Data) {
        var v = value.littleEndian
        withUnsafeBytes(of: &v) { data.append(contentsOf: $0) }
    }

    private static func appendU32(_ value: UInt32, to data: inout Data) {
        var v = value.littleEndian
        withUnsafeBytes(of: &v) { data.append(contentsOf: $0) }
    }

    private static func appendF32(_ value: Float, to data: inout Data) {
        appendU32(value.bitPattern, to: &data)
    }
}

/// 主机发来的帧：判断是不是 JPEG（FF D8）。
enum YTFrameUtil {
    static func isJPEG(_ data: Data) -> Bool {
        data.count > 4 && data[data.startIndex] == 0xFF && data[data.startIndex + 1] == 0xD8
    }
}
