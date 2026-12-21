import Foundation
import AVFoundation
import CoreVideo
import Metal
import CoreML
import Observation
import UIKit

@MainActor
@Observable
final class VideoPipelineManager: TextureProviding {
    private(set) var displayTexture: MTLTexture?
    private(set) var isPlaying = false
    private(set) var currentTime: Double = 0
    private(set) var duration: Double = 0
    private(set) var displayFPS: Double = 0
    private(set) var lastInferenceMs: Double = 0
    private(set) var computeUnitDescription: String = "—"
    private(set) var interpolationEnabled = true
    var lastError: String?

    private var player: AVPlayer?
    private var videoOutput: AVPlayerItemVideoOutput?
    private var displayLink: CADisplayLink?
    private var timeObserver: Any?

    private let interpolator = RIFEInterpolator()
    private var preprocessor: MetalPreprocessor?
    private let metalDevice: MTLDevice?
    private var textureCache: CVMetalTextureCache?

    private var lastPixelBuffer: CVPixelBuffer?
    private var pendingMidTexture: MTLTexture?
    private var showMidNext = false
    private var inferenceBusy = false
    private var frameCounter = 0
    private var fpsTimestamp = CACurrentMediaTime()

    /// Drop interpolated frame if inference exceeds this (ms). Protects A/V sync.
    private let inferenceBudgetMs: Double = 33.0 * 1.25

    init() {
        metalDevice = MTLCreateSystemDefaultDevice()
        if let device = metalDevice {
            var cache: CVMetalTextureCache?
            CVMetalTextureCacheCreate(nil, nil, device, nil, &cache)
            textureCache = cache
        }
    }

    func prepare() {
        guard let device = metalDevice else {
            lastError = "Metal unavailable"
            return
        }
        do {
            preprocessor = try MetalPreprocessor(device: device)
        } catch {
            lastError = error.localizedDescription
        }

        Task {
            do {
                try await interpolator.loadModel()
                computeUnitDescription = await interpolator.computeUnitDescription
            } catch {
                lastError = error.localizedDescription
            }
        }
    }

    func teardown() {
        stopDisplayLink()
        if let obs = timeObserver, let player {
            player.removeTimeObserver(obs)
        }
        timeObserver = nil
        player?.pause()
        player = nil
        videoOutput = nil
        lastPixelBuffer = nil
        pendingMidTexture = nil
        displayTexture = nil
        isPlaying = false
    }

    func load(url: URL) {
        teardown()
        prepare()

        let item = AVPlayerItem(url: url)
        let attrs: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: Int(kCVPixelFormatType_32BGRA),
            kCVPixelBufferMetalCompatibilityKey as String: true
        ]
        let output = AVPlayerItemVideoOutput(pixelBufferAttributes: attrs)
        item.add(output)
        videoOutput = output

        let p = AVPlayer(playerItem: item)
        player = p

        Task {
            do {
                let d = try await item.asset.load(.duration)
                let seconds = d.seconds
                await MainActor.run {
                    self.duration = seconds.isFinite ? seconds : 0
                }
            } catch {
                await MainActor.run {
                    self.duration = 0
                }
            }
        }

        timeObserver = p.addPeriodicTimeObserver(
            forInterval: CMTime(seconds: 0.1, preferredTimescale: 600),
            queue: .main
        ) { [weak self] time in
            Task { @MainActor in
                self?.currentTime = time.seconds
            }
        }

        startDisplayLink()
        p.play()
        isPlaying = true
        lastError = nil
    }

    func togglePlayPause() {
        guard let player else { return }
        if isPlaying {
            player.pause()
            isPlaying = false
        } else {
            player.play()
            isPlaying = true
        }
    }

    func seek(to seconds: Double) {
        let t = CMTime(seconds: seconds, preferredTimescale: 600)
        player?.seek(to: t, toleranceBefore: .zero, toleranceAfter: .zero)
    }

    func setMuted(_ muted: Bool) {
        player?.isMuted = muted
    }

    func setInterpolationEnabled(_ enabled: Bool) {
        interpolationEnabled = enabled
        if !enabled {
            pendingMidTexture = nil
            showMidNext = false
        }
    }

    // MARK: - Display link

    private func startDisplayLink() {
        stopDisplayLink()
        let link = CADisplayLink(target: self, selector: #selector(onDisplayLink(_:)))
        link.preferredFrameRateRange = CAFrameRateRange(minimum: 30, maximum: 60, preferred: 60)
        link.add(to: .main, forMode: .common)
        displayLink = link
    }

    private func stopDisplayLink() {
        displayLink?.invalidate()
        displayLink = nil
    }

    @objc private func onDisplayLink(_ link: CADisplayLink) {
        frameCounter += 1
        let now = CACurrentMediaTime()
        if now - fpsTimestamp >= 1.0 {
            displayFPS = Double(frameCounter) / (now - fpsTimestamp)
            frameCounter = 0
            fpsTimestamp = now
        }

        guard let output = videoOutput else { return }
        let hostTime = link.targetTimestamp
        let itemTime = output.itemTime(forHostTime: hostTime)
        guard output.hasNewPixelBuffer(forItemTime: itemTime),
              let pb = output.copyPixelBuffer(forItemTime: itemTime, itemTimeForDisplay: nil) else {
            return
        }

        // Present previously computed midpoint on the interleaved slot
        if showMidNext, let mid = pendingMidTexture {
            displayTexture = mid
            pendingMidTexture = nil
            showMidNext = false
            lastPixelBuffer = pb
            return
        }

        // Present original decoded frame
        if let tex = makeTexture(from: pb) {
            displayTexture = tex
        }

        // Kick background interpolation: (prev, current) -> mid for next slot
        if interpolationEnabled,
           let prev = lastPixelBuffer,
           !inferenceBusy,
           let preprocessor {
            inferenceBusy = true
            let start = CACurrentMediaTime()
            let prevBuf = prev
            let currBuf = pb

            Task.detached(priority: .userInitiated) { [weak self] in
                guard let self else { return }
                do {
                    let orient = Self.orientation(for: currBuf)
                    try await self.interpolator.setOrientation(orient)
                    let outputArray = try await self.interpolator.interpolate(
                        frame0: prevBuf,
                        frame1: currBuf,
                        preprocessor: preprocessor
                    )
                    let h = orient.modelHeight
                    let w = orient.modelWidth
                    let tex = try preprocessor.planarRGBToTexture(
                        output: outputArray,
                        height: h,
                        width: w
                    )
                    let ms = (CACurrentMediaTime() - start) * 1000.0
                    await MainActor.run {
                        self.lastInferenceMs = ms
                        if ms <= self.inferenceBudgetMs {
                            self.pendingMidTexture = tex
                            self.showMidNext = true
                        } else {
                            // Drop interpolated frame to protect A/V sync
                            self.pendingMidTexture = nil
                            self.showMidNext = false
                        }
                        self.inferenceBusy = false
                    }
                } catch {
                    await MainActor.run {
                        self.lastError = error.localizedDescription
                        self.inferenceBusy = false
                        self.showMidNext = false
                    }
                }
            }
        }

        lastPixelBuffer = pb
    }

    private func makeTexture(from pixelBuffer: CVPixelBuffer) -> MTLTexture? {
        guard let cache = textureCache else { return nil }
        var cvTex: CVMetalTexture?
        let w = CVPixelBufferGetWidth(pixelBuffer)
        let h = CVPixelBufferGetHeight(pixelBuffer)
        let status = CVMetalTextureCacheCreateTextureFromImage(
            nil,
            cache,
            pixelBuffer,
            nil,
            .bgra8Unorm,
            w,
            h,
            0,
            &cvTex
        )
        guard status == kCVReturnSuccess, let cvTex else { return nil }
        return CVMetalTextureGetTexture(cvTex)
    }

    private static func orientation(for pb: CVPixelBuffer) -> RIFEInterpolator.Orientation {
        let w = CVPixelBufferGetWidth(pb)
        let h = CVPixelBufferGetHeight(pb)
        return h >= w ? .portrait : .landscape
    }
}

@MainActor
protocol TextureProviding: AnyObject {
    var displayTexture: MTLTexture? { get }
}
