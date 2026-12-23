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
                VStack(alignment: .leading, spacing: 12) {
                    sectionCard {
                        VStack(alignment: .leading, spacing: 6) {
                            Text("状态：\(vm.statusText)").font(.headline)
                            Text("客户端：\(vm.clientText)").font(.subheadline).foregroundColor(.secondary)
                            Button(vm.isListening ? "停止监听" : "开始监听") { vm.toggleListening() }
                                .buttonStyle(.borderedProminent)
                                .padding(.top, 4)
                            Text("平板连这台 iPhone 的热点，平板里「副机地址」填 172.20.10.1、「端口」填 7900。")
                                .font(.footnote).foregroundColor(.secondary)
                        }
                    }

                    sectionCard {
                        VStack(alignment: .leading, spacing: 8) {
                            HStack {
                                Text("实时回显").font(.headline)
                                Spacer()
                                Toggle("显示检测框", isOn: $showDetectionBoxes)
                                    .font(.subheadline)
                            }
                            HStack(spacing: 16) {
                                stat("帧数", "\(vm.frames)")
                                stat("fps", String(format: "%.1f", vm.fps))
                                stat("推理", "\(vm.inferMs)ms")
                                stat("框数", "\(vm.detCount)")
                            }
                            if let image = vm.latestFrame {
                                DetectionPreview(
                                    image: image,
                                    detections: vm.latestDetections,
                                    inputSize: vm.previewInputSize,
                                    showBoxes: showDetectionBoxes
                                )
                            } else {
                                Text("等待主机画面…")
                                    .font(.footnote)
                                    .foregroundColor(.secondary)
                                    .frame(maxWidth: .infinity, minHeight: 120)
                            }
                        }
                    }

                    sectionCard {
                        VStack(alignment: .leading, spacing: 8) {
                            Text("模型").font(.headline)
                            Text(vm.modelName).font(.subheadline)
                            Text(vm.engineSummary).font(.footnote).foregroundColor(.secondary)
                            Text(vm.engineDetail).font(.caption).foregroundColor(.secondary)
                            HStack {
                                Button("导入 ONNX 模型") { showImporter = true }
                                    .buttonStyle(.bordered)
                                Button("删除模型") { vm.deleteModel() }
                                    .buttonStyle(.bordered)
                            }
                            Button("清理缓存") {
                                cleanupMessage = vm.cleanupTemporaryFiles()
                            }
                            .buttonStyle(.bordered)
                            if !cleanupMessage.isEmpty {
                                Text(cleanupMessage)
                                    .font(.caption)
                                    .foregroundColor(.secondary)
                            }
                            Picker("输入边长", selection: Binding(
                                get: { vm.inputSize },
                                set: { vm.setInputSize($0) }
                            )) {
                                ForEach(InputSizeStore.options, id: \.self) { size in
                                    Text("\(size)").tag(size)
                                }
                            }
                            .pickerStyle(.segmented)
                            Text("输入边长要和模型一致（导出的 imgsz）。换完会自动停掉监听，需要重新点一次「开始监听」。")
                                .font(.caption).foregroundColor(.secondary)
                        }
                    }

                    if let error = vm.lastError {
                        Text(error).font(.footnote).foregroundColor(.red)
                    }
                }
                .padding(16)
            }
            .navigationTitle("双机·脑端")
            .navigationBarTitleDisplayMode(.inline)
        }
        .sheet(isPresented: $showImporter) {
            ModelDocumentPicker(
                onPick: { url in vm.importModel(from: url) },
                onCancel: {}
            )
        }
    }

    private func stat(_ title: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title).font(.caption).foregroundColor(.secondary)
            Text(value).font(.system(.subheadline, design: .monospaced)).bold()
        }
    }

    @ViewBuilder
    private func sectionCard<Content: View>(@ViewBuilder _ content: () -> Content) -> some View {
        content()
            .padding(14)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Color(.secondarySystemBackground))
            .cornerRadius(14)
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
            .clipShape(RoundedRectangle(cornerRadius: 8))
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
