import SwiftUI
import UniformTypeIdentifiers

struct ContentView: View {
    @StateObject private var vm = BrainViewModel()
    @State private var showImporter = false
    @State private var cleanupMessage = ""
    @AppStorage("yolotouch.showDetectionBoxes") private var showDetectionBoxes = true

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    statusCard
                    previewCard
                    modelCard

                    if let error = vm.lastError {
                        errorCard(error)
                    }
                }
                .padding(.horizontal, 16)
                .padding(.top, 6)
                .padding(.bottom, 28)
            }
            .scrollIndicators(.hidden)
            .background(Color(.systemGroupedBackground))
            .navigationTitle("双机·脑端")
            .navigationBarTitleDisplayMode(.large)
        }
        .sheet(isPresented: $showImporter) {
            ModelDocumentPicker(
                onPick: { vm.importModel(from: $0) },
                onCancel: {}
            )
        }
    }

    // MARK: - 状态卡

    private var statusCard: some View {
        Card {
            VStack(alignment: .leading, spacing: 16) {
                HStack(alignment: .center, spacing: 12) {
                    statusDot
                    VStack(alignment: .leading, spacing: 3) {
                        Text(vm.statusText)
                            .font(.headline)
                            .lineLimit(2)
                            .minimumScaleFactor(0.75)
                            .contentTransition(.opacity)
                        Text("端口 \(String(vm.port)) · 局域网直连")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    Spacer(minLength: 8)
                    statusTag
                }

                VStack(alignment: .leading, spacing: 12) {
                    HStack(spacing: 8) {
                        Image(systemName: "laptopcomputer")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        Text("客户端")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        Spacer(minLength: 8)
                        Text(vm.clientText)
                            .font(.footnote.weight(.medium))
                            .monospacedDigit()
                            .lineLimit(1)
                            .minimumScaleFactor(0.7)
                            .contentTransition(.opacity)
                    }

                    Divider().opacity(0.4)

                    LazyVGrid(
                        columns: [
                            GridItem(.flexible(), spacing: 12, alignment: .leading),
                            GridItem(.flexible(), spacing: 12, alignment: .leading)
                        ],
                        alignment: .leading,
                        spacing: 12
                    ) {
                        StatCell(title: "帧数", value: "\(vm.frames)")
                        StatCell(title: "fps", value: String(format: "%.1f", vm.fps))
                        StatCell(title: "推理耗时", value: "\(vm.inferMs)", unit: "ms")
                        StatCell(title: "框数", value: "\(vm.detCount)")
                    }
                }

                listenButton

                Label(
                    "平板连这台 iPhone 的热点，「副机地址」填 172.20.10.1、「端口」填 7900。",
                    systemImage: "wifi"
                )
                .font(.footnote)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            }
        }
        .animation(AppMotion.smooth, value: vm.isListening)
        .animation(AppMotion.smooth, value: vm.statusText)
        .animation(AppMotion.smooth, value: vm.clientText)
    }

    private var statusDot: some View {
        Circle()
            .fill(statusColor)
            .frame(width: 10, height: 10)
            .overlay(
                Circle()
                    .stroke(statusColor.opacity(0.22), lineWidth: 4)
            )
            .shadow(color: statusColor.opacity(0.45), radius: 5)
            .animation(AppMotion.smooth, value: statusColor)
            .accessibilityHidden(true)
    }

    private var statusColor: Color {
        if vm.statusText.hasPrefix("错误") { return .orange }
        if vm.isListening { return .green }
        return vm.lastError == nil ? .gray : .orange
    }

    private var statusTag: some View {
        Text(statusTagText)
            .font(.caption.weight(.semibold))
            .padding(.horizontal, 10)
            .padding(.vertical, 5)
            .foregroundStyle(statusColor)
            .background(Capsule().fill(statusColor.opacity(0.14)))
            .overlay(Capsule().strokeBorder(statusColor.opacity(0.22), lineWidth: 1))
            .contentTransition(.opacity)
    }

    private var statusTagText: String {
        if vm.statusText.hasPrefix("错误") { return "错误" }
        if vm.isListening {
            return vm.clientText.hasPrefix("已连接") ? "已连接" : "监听中"
        }
        return "未监听"
    }

    private var listenButton: some View {
        Button {
            withAnimation(AppMotion.smooth) { vm.toggleListening() }
        } label: {
            Label(
                vm.isListening ? "停止监听" : "开始监听",
                systemImage: vm.isListening ? "stop.fill" : "play.fill"
            )
            .font(.headline)
            .frame(maxWidth: .infinity)
            .padding(.vertical, 4)
        }
        .buttonStyle(.borderedProminent)
        .buttonBorderShape(.capsule)
        .controlSize(.large)
        .tint(vm.isListening ? Color.red : Color.accentColor)
        .bounceOnChange(vm.isListening)
    }

    // MARK: - 回显卡

    private var previewCard: some View {
        Card {
            VStack(alignment: .leading, spacing: 14) {
                HStack(alignment: .firstTextBaseline, spacing: 12) {
                    Text("实时回显")
                        .font(.headline)
                    Spacer(minLength: 8)
                    Toggle("检测框", isOn: $showDetectionBoxes)
                        .font(.subheadline)
                        .toggleStyle(.switch)
                        .fixedSize()
                }

                if let image = vm.latestFrame {
                    DetectionPreview(
                        image: image,
                        detections: vm.latestDetections,
                        inputSize: vm.previewInputSize,
                        showBoxes: showDetectionBoxes
                    )
                    .overlay(
                        RoundedRectangle(cornerRadius: 20, style: .continuous)
                            .strokeBorder(Color.white.opacity(0.10), lineWidth: 1)
                    )
                    .transition(.opacity)
                } else {
                    emptyPreview
                        .transition(.opacity)
                }
            }
        }
        .animation(AppMotion.smooth, value: vm.latestFrame != nil)
    }

    private var emptyPreview: some View {
        VStack(spacing: 10) {
            Image(systemName: "video.slash")
                .font(.title3)
                .foregroundStyle(.secondary)
            Text("等待主机画面…")
                .font(.footnote)
                .foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity, minHeight: 160)
        .background(
            RoundedRectangle(cornerRadius: 20, style: .continuous)
                .fill(.quaternary)
        )
    }

    // MARK: - 模型卡

    private var modelCard: some View {
        Card {
            VStack(alignment: .leading, spacing: 14) {
                Label("模型", systemImage: "shippingbox")
                    .font(.headline)
                    .labelStyle(.titleAndIcon)

                VStack(alignment: .leading, spacing: 3) {
                    Text(vm.modelName)
                        .font(.subheadline.weight(.medium))
                        .lineLimit(1)
                        .minimumScaleFactor(0.8)
                    Text(vm.engineSummary)
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                    if !vm.engineDetail.isEmpty {
                        Text(vm.engineDetail)
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }

                Divider().opacity(0.4)

                VStack(alignment: .leading, spacing: 10) {
                    Text("输入边长")
                        .font(.subheadline)
                    Picker("输入边长", selection: Binding(
                        get: { vm.inputSize },
                        set: { vm.setInputSize($0) }
                    )) {
                        ForEach(InputSizeStore.options, id: \.self) { size in
                            Text("\(size)").tag(size)
                        }
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                    Text("要和模型导出的 imgsz 一致；改动会自动停止监听，需要重新点「开始监听」。")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }

                Divider().opacity(0.4)

                HStack(spacing: 10) {
                    Button {
                        showImporter = true
                    } label: {
                        Label("导入 ONNX 模型", systemImage: "square.and.arrow.down")
                    }
                    .buttonStyle(.bordered)

                    Button {
                        withAnimation(AppMotion.smooth) { vm.deleteModel() }
                    } label: {
                        Label("删除模型", systemImage: "trash")
                    }
                    .buttonStyle(.bordered)
                    .tint(Color.red)

                    Spacer(minLength: 0)
                }

                HStack(spacing: 10) {
                    Button {
                        withAnimation(AppMotion.smooth) {
                            cleanupMessage = vm.cleanupTemporaryFiles()
                        }
                    } label: {
                        Label("清理缓存", systemImage: "wand.and.stars")
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)

                    Spacer(minLength: 0)
                }

                if !cleanupMessage.isEmpty {
                    Text(cleanupMessage)
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                        .transition(.opacity)
                }
            }
        }
        .animation(AppMotion.smooth, value: cleanupMessage)
        .animation(AppMotion.smooth, value: vm.modelName)
        .animation(AppMotion.smooth, value: vm.engineSummary)
    }

    // MARK: - 错误卡

    private func errorCard(_ message: String) -> some View {
        Card {
            HStack(alignment: .top, spacing: 10) {
                Image(systemName: "exclamationmark.triangle.fill")
                    .foregroundStyle(.orange)
                Text(message)
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                Spacer(minLength: 0)
            }
        }
        .transition(.opacity)
    }
}

// MARK: - 通用卡片 / 组件

private enum AppMotion {
    /// iOS 26 的 .smooth 曲线，旧系统回落到缓动。
    static var smooth: Animation {
        if #available(iOS 17.0, *) {
            return .smooth
        }
        return .easeInOut(duration: 0.25)
    }
}

private extension View {
    /// 状态切换时的 SF Symbol 弹跳，仅 iOS 17+ 生效。
    @ViewBuilder
    func bounceOnChange<T: Equatable>(_ value: T) -> some View {
        if #available(iOS 17.0, *) {
            self.symbolEffect(.bounce, value: value)
        } else {
            self
        }
    }
}

private struct Card<Content: View>: View {
    let content: Content

    init(@ViewBuilder content: () -> Content) {
        self.content = content()
    }

    var body: some View {
        content
            .padding(16)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(
                .regularMaterial,
                in: RoundedRectangle(cornerRadius: 24, style: .continuous)
            )
            .overlay(
                RoundedRectangle(cornerRadius: 24, style: .continuous)
                    .strokeBorder(Color.white.opacity(0.08), lineWidth: 1)
            )
    }
}

private struct StatCell: View {
    let title: String
    let value: String
    var unit: String? = nil

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(title)
                .font(.caption2)
                .foregroundStyle(.secondary)
            HStack(alignment: .firstTextBaseline, spacing: 2) {
                Text(value)
                    .font(.subheadline.weight(.semibold))
                    .monospacedDigit()
                    .contentTransition(.numericText())
                    .lineLimit(1)
                    .minimumScaleFactor(0.7)
                if let unit = unit {
                    Text(unit)
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

/// 原图与检测框共用同一个模型输入坐标系，缩放到预览区域后叠加。
struct DetectionPreview: View {
    let image: UIImage
    let detections: [Detection]
    let inputSize: Int
    let showBoxes: Bool

    var body: some View {
        Image(uiImage: image)
            .resizable()
            .interpolation(.none)
            .scaledToFit()
            .frame(maxWidth: .infinity, maxHeight: 320)
            .background(Color.black)
            .overlay {
                if showBoxes {
                    Canvas { context, size in
                        let side = CGFloat(max(inputSize, 1))
                        let scale = min(size.width / side, size.height / side)
                        let originX = (size.width - side * scale) / 2
                        let originY = (size.height - side * scale) / 2

                        for detection in detections {
                            let rect = CGRect(
                                x: originX + CGFloat(detection.x1) * scale,
                                y: originY + CGFloat(detection.y1) * scale,
                                width: CGFloat(detection.width) * scale,
                                height: CGFloat(detection.height) * scale
                            )
                            guard rect.width > 0, rect.height > 0 else { continue }
                            context.stroke(Path(rect), with: .color(.green), lineWidth: 2)
                        }
                    }
                    .allowsHitTesting(false)
                }
            }
            .clipShape(RoundedRectangle(cornerRadius: 20, style: .continuous))
            .clipped()
    }
}

/// 系统文档选择器先复制到 App 临时目录，避免 .onnx 类型识别和安全作用域导致导入失败。
struct ModelDocumentPicker: UIViewControllerRepresentable {
    let onPick: (URL) -> Void
    let onCancel: () -> Void

    func makeUIViewController(context: Context) -> UIDocumentPickerViewController {
        let picker = UIDocumentPickerViewController(
            forOpeningContentTypes: [.data, .item],
            asCopy: true
        )
        picker.allowsMultipleSelection = false
        picker.delegate = context.coordinator
        return picker
    }

    func updateUIViewController(_ controller: UIDocumentPickerViewController, context: Context) {}

    func makeCoordinator() -> Coordinator {
        Coordinator(onPick: onPick, onCancel: onCancel)
    }

    final class Coordinator: NSObject, UIDocumentPickerDelegate {
        private let onPick: (URL) -> Void
        private let onCancel: () -> Void

        init(onPick: @escaping (URL) -> Void, onCancel: @escaping () -> Void) {
            self.onPick = onPick
            self.onCancel = onCancel
        }

        func documentPicker(
            _ controller: UIDocumentPickerViewController,
            didPickDocumentsAt urls: [URL]
        ) {
            guard let url = urls.first else {
                onCancel()
                return
            }
            onPick(url)
        }

        func documentPickerWasCancelled(_ controller: UIDocumentPickerViewController) {
            onCancel()
        }
    }
}
