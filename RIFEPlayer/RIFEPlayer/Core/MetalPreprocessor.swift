import Foundation
import Metal
import CoreVideo
import CoreML

final class MetalPreprocessor: @unchecked Sendable {
    private let device: MTLDevice
    private let commandQueue: MTLCommandQueue
    private let bgraToPlanarPipeline: MTLComputePipelineState
    private let planarToBGRAPipeline: MTLComputePipelineState
    private var textureCache: CVMetalTextureCache?

    init(device: MTLDevice) throws {
        self.device = device
        guard let queue = device.makeCommandQueue() else {
            throw PreprocessorError.noCommandQueue
        }
        self.commandQueue = queue

        guard let library = device.makeDefaultLibrary() else {
            throw PreprocessorError.noLibrary
        }

        guard let f1 = library.makeFunction(name: "bgraToPlanarRGB"),
              let f2 = library.makeFunction(name: "planarRGBToBGRA") else {
            throw PreprocessorError.missingKernel
        }

        self.bgraToPlanarPipeline = try device.makeComputePipelineState(function: f1)
        self.planarToBGRAPipeline = try device.makeComputePipelineState(function: f2)

        var cache: CVMetalTextureCache?
        let status = CVMetalTextureCacheCreate(nil, nil, device, nil, &cache)
        guard status == kCVReturnSuccess, let cache else {
            throw PreprocessorError.textureCache
        }
        self.textureCache = cache
    }

    func bgraToPlanarRGB(
        pixelBuffer: CVPixelBuffer,
        destination: MLMultiArray,
        height: Int,
        width: Int
    ) async throws {
        try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, Error>) in
            do {
                try encodeBGRAToPlanar(
                    pixelBuffer: pixelBuffer,
                    destination: destination,
                    height: height,
                    width: width
                )
                cont.resume()
            } catch {
                cont.resume(throwing: error)
            }
        }
    }

    func planarRGBToTexture(output: MLMultiArray, height: Int, width: Int) throws -> MTLTexture {
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bgra8Unorm,
            width: width,
            height: height,
            mipmapped: false
        )
        desc.usage = [.shaderWrite, .shaderRead]
        desc.storageMode = .shared

        guard let texture = device.makeTexture(descriptor: desc) else {
            throw PreprocessorError.textureCreate
        }

        guard let cmd = commandQueue.makeCommandBuffer(),
              let encoder = cmd.makeComputeCommandEncoder() else {
            throw PreprocessorError.encode
        }

        let byteCount = output.count * MemoryLayout<Float>.size
        guard let buffer = device.makeBuffer(
            bytes: output.dataPointer,
            length: byteCount,
            options: .storageModeShared
        ) else {
            throw PreprocessorError.buffer
        }

        encoder.setComputePipelineState(planarToBGRAPipeline)
        encoder.setBuffer(buffer, offset: 0, index: 0)
        encoder.setTexture(texture, index: 0)
        var dims = SIMD2<UInt32>(UInt32(width), UInt32(height))
        encoder.setBytes(&dims, length: MemoryLayout<SIMD2<UInt32>>.size, index: 1)

        let tw = planarToBGRAPipeline.threadExecutionWidth
        let th = max(1, planarToBGRAPipeline.maxTotalThreadsPerThreadgroup / tw)
        let threadsPerThreadgroup = MTLSize(width: tw, height: th, depth: 1)
        let threadsPerGrid = MTLSize(width: width, height: height, depth: 1)
        encoder.dispatchThreads(threadsPerGrid, threadsPerThreadgroup: threadsPerThreadgroup)
        encoder.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        return texture
    }

    // MARK: - Encode

    private func encodeBGRAToPlanar(
        pixelBuffer: CVPixelBuffer,
        destination: MLMultiArray,
        height: Int,
        width: Int
    ) throws {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        guard let cache = textureCache else {
            throw PreprocessorError.textureCache
        }

        var cvTexture: CVMetalTexture?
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
            &cvTexture
        )
        guard status == kCVReturnSuccess,
              let cvTexture,
              let inputTexture = CVMetalTextureGetTexture(cvTexture) else {
            throw PreprocessorError.textureFromImage
        }

        let floatCount = 1 * 3 * height * width
        let byteCount = floatCount * MemoryLayout<Float>.size
        guard let outBuffer = device.makeBuffer(length: byteCount, options: .storageModeShared) else {
            throw PreprocessorError.buffer
        }

        guard let cmd = commandQueue.makeCommandBuffer(),
              let encoder = cmd.makeComputeCommandEncoder() else {
            throw PreprocessorError.encode
        }

        encoder.setComputePipelineState(bgraToPlanarPipeline)
        encoder.setTexture(inputTexture, index: 0)
        encoder.setBuffer(outBuffer, offset: 0, index: 0)
        var outDims = SIMD2<UInt32>(UInt32(width), UInt32(height))
        var inDims = SIMD2<UInt32>(UInt32(w), UInt32(h))
        encoder.setBytes(&outDims, length: MemoryLayout<SIMD2<UInt32>>.size, index: 1)
        encoder.setBytes(&inDims, length: MemoryLayout<SIMD2<UInt32>>.size, index: 2)

        let tw = bgraToPlanarPipeline.threadExecutionWidth
        let th = max(1, bgraToPlanarPipeline.maxTotalThreadsPerThreadgroup / tw)
        let threadsPerThreadgroup = MTLSize(width: tw, height: th, depth: 1)
        let threadsPerGrid = MTLSize(width: width, height: height, depth: 1)
        encoder.dispatchThreads(threadsPerGrid, threadsPerThreadgroup: threadsPerThreadgroup)
        encoder.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()

        memcpy(destination.dataPointer, outBuffer.contents(), byteCount)
    }

    enum PreprocessorError: LocalizedError {
        case noCommandQueue
        case noLibrary
        case missingKernel
        case textureCache
        case textureCreate
        case encode
        case buffer
        case textureFromImage

        var errorDescription: String? {
            switch self {
            case .noCommandQueue: return "No Metal command queue"
            case .noLibrary: return "No Metal default library"
            case .missingKernel: return "Missing Metal kernel"
            case .textureCache: return "CVMetalTextureCache failed"
            case .textureCreate: return "MTLTexture create failed"
            case .encode: return "Metal encode failed"
            case .buffer: return "MTLBuffer failed"
            case .textureFromImage: return "CVMetalTexture from CVPixelBuffer failed"
            }
        }
    }
}
