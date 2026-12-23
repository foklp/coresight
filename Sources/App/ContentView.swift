import SwiftUI
import UniformTypeIdentifiers

struct ContentView: View {
    @StateObject private var vm = BrainViewModel()
    @State private var showImporter = false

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
                        VStack(alignment: .leading, spacing: 6) {
                            Text("回包统计").font(.headline)
                            HStack(spacing: 16) {
                                stat("帧数", "\(vm.frames)")
                                stat("fps", String(format: "%.1f", vm.fps))
                                stat("推理", "\(vm.inferMs)ms")
                                stat("框数", "\(vm.detCount)")
                            }
                            if let image = vm.latestFrame {
                                Image(uiImage: image)
                                    .resizable()
                                    .interpolation(.none)
                                    .scaledToFit()
                                    .frame(maxHeight: 180)
                                    .cornerRadius(8)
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
        .fileImporter(
            isPresented: $showImporter,
            allowedContentTypes: [UTType(filenameExtension: "onnx") ?? .data]
        ) { result in
            switch result {
            case .success(let url):
                vm.importModel(from: url)
            case .failure(let error):
                vm.lastError = "选择失败：\(error.localizedDescription)"
            }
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
