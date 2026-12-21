import SwiftUI
import PhotosUI
import UniformTypeIdentifiers
import AVFoundation

struct ContentView: View {
    @State private var pipeline = VideoPipelineManager()
    @State private var selectedPhotoItem: PhotosPickerItem?
    @State private var showFileImporter = false
    @State private var isMuted = false
    @State private var showControls = true

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()

            MetalVideoView(textureProvider: pipeline)
                .ignoresSafeArea()
                .onTapGesture {
                    withAnimation(.easeInOut(duration: 0.2)) {
                        showControls.toggle()
                    }
                }

            if showControls {
                VStack {
                    topBar
                    Spacer()
                    hud
                    bottomControls
                }
                .padding()
            }
        }
        .onChange(of: selectedPhotoItem) { _, item in
            Task { await loadPhotoItem(item) }
        }
        .fileImporter(
            isPresented: $showFileImporter,
            allowedContentTypes: [.mpeg4Movie, .quickTimeMovie, .movie],
            allowsMultipleSelection: false
        ) { result in
            switch result {
            case .success(let urls):
                guard let url = urls.first else { return }
                _ = url.startAccessingSecurityScopedResource()
                pipeline.load(url: url)
            case .failure(let error):
                pipeline.lastError = error.localizedDescription
            }
        }
        .onAppear {
            pipeline.prepare()
        }
        .onDisappear {
            pipeline.teardown()
        }
    }

    private var topBar: some View {
        HStack {
            PhotosPicker(selection: $selectedPhotoItem, matching: .videos) {
                Label("Photos", systemImage: "photo.on.rectangle")
            }
            .buttonStyle(.borderedProminent)

            Button {
                showFileImporter = true
            } label: {
                Label("Files", systemImage: "folder")
            }
            .buttonStyle(.bordered)

            Spacer()

            Toggle("Interpolate", isOn: Binding(
                get: { pipeline.interpolationEnabled },
                set: { pipeline.setInterpolationEnabled($0) }
            ))
            .toggleStyle(.switch)
            .labelsHidden()

            Text("2×")
                .font(.caption.bold())
                .foregroundStyle(.white)
        }
        .padding(10)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 12))
    }

    private var hud: some View {
        HStack {
            VStack(alignment: .leading, spacing: 4) {
                Text(String(format: "Display FPS: %.1f", pipeline.displayFPS))
                Text(String(format: "Inference: %.1f ms", pipeline.lastInferenceMs))
                Text("Compute: \(pipeline.computeUnitDescription)")
                if let err = pipeline.lastError {
                    Text(err)
                        .foregroundStyle(.red)
                        .lineLimit(3)
                }
            }
            .font(.system(.caption, design: .monospaced))
            .foregroundStyle(.white)
            .padding(8)
            .background(.black.opacity(0.55), in: RoundedRectangle(cornerRadius: 8))
            Spacer()
        }
    }

    private var bottomControls: some View {
        VStack(spacing: 12) {
            Slider(
                value: Binding(
                    get: { pipeline.currentTime },
                    set: { pipeline.seek(to: $0) }
                ),
                in: 0...max(pipeline.duration, 0.001)
            )
            .tint(.white)

            HStack {
                Text(formatTime(pipeline.currentTime))
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.white)

                Spacer()

                Button {
                    pipeline.togglePlayPause()
                } label: {
                    Image(systemName: pipeline.isPlaying ? "pause.fill" : "play.fill")
                        .font(.title2)
                        .foregroundStyle(.white)
                        .frame(width: 44, height: 44)
                }

                Spacer()

                Button {
                    isMuted.toggle()
                    pipeline.setMuted(isMuted)
                } label: {
                    Image(systemName: isMuted ? "speaker.slash.fill" : "speaker.wave.2.fill")
                        .foregroundStyle(.white)
                }

                Text(formatTime(pipeline.duration))
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.white)
            }
        }
        .padding(12)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 12))
    }

    private func formatTime(_ t: Double) -> String {
        guard t.isFinite, t >= 0 else { return "0:00" }
        let s = Int(t.rounded(.down))
        return String(format: "%d:%02d", s / 60, s % 60)
    }

    private func loadPhotoItem(_ item: PhotosPickerItem?) async {
        guard let item else { return }
        do {
            if let movie = try await item.loadTransferable(type: VideoTransferable.self) {
                pipeline.load(url: movie.url)
            }
        } catch {
            pipeline.lastError = error.localizedDescription
        }
    }
}

struct VideoTransferable: Transferable {
    let url: URL

    static var transferRepresentation: some TransferRepresentation {
        FileRepresentation(contentType: .movie) { movie in
            SentTransferredFile(movie.url)
        } importing: { received in
            let dest = FileManager.default.temporaryDirectory
                .appendingPathComponent(UUID().uuidString)
                .appendingPathExtension(received.file.pathExtension)
            if FileManager.default.fileExists(atPath: dest.path) {
                try FileManager.default.removeItem(at: dest)
            }
            try FileManager.default.copyItem(at: received.file, to: dest)
            return VideoTransferable(url: dest)
        }
    }
}
