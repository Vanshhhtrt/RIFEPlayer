import Foundation
import CoreML
import CoreVideo
import Metal

actor RIFEInterpolator {
    enum Orientation: Equatable {
        /// Model H×W = 544 × 960
        case portrait
        /// Model H×W = 960 × 544
        case landscape

        var modelHeight: Int {
            switch self {
            case .portrait: return 544
            case .landscape: return 960
            }
        }

        var modelWidth: Int {
            switch self {
            case .portrait: return 960
            case .landscape: return 544
            }
        }
    }

    private var model: MLModel?
    private var orientation: Orientation = .portrait
    private var frame0Array: MLMultiArray?
    private var frame1Array: MLMultiArray?
    private(set) var computeUnitDescription: String = "unloaded"
    private var preferredUnits: MLComputeUnits = .cpuAndNeuralEngine

    func setComputeUnits(_ units: MLComputeUnits) {
        preferredUnits = units
    }

    func loadModel() async throws {
        let config = MLModelConfiguration()
        config.computeUnits = preferredUnits

        let compiledURL = try await Self.resolveCompiledModelURL()
        let loaded = try MLModel(contentsOf: compiledURL, configuration: config)
        model = loaded
        computeUnitDescription = Self.describe(units: preferredUnits)
        try allocateBuffers(for: .portrait)

        #if DEBUG
        print("[RIFE] Model loaded from \(compiledURL.path)")
        print("[RIFE] computeUnits=\(computeUnitDescription)")
        #endif
    }

    func setOrientation(_ orientation: Orientation) throws {
        guard orientation != self.orientation || frame0Array == nil else { return }
        self.orientation = orientation
        try allocateBuffers(for: orientation)
    }

    func currentOrientation() -> Orientation { orientation }

    func interpolate(
        frame0: CVPixelBuffer,
        frame1: CVPixelBuffer,
        preprocessor: MetalPreprocessor
    ) async throws -> MLMultiArray {
        guard let model, let frame0Array, let frame1Array else {
            throw InterpolatorError.modelNotLoaded
        }

        let h = orientation.modelHeight
        let w = orientation.modelWidth

        try await preprocessor.bgraToPlanarRGB(
            pixelBuffer: frame0,
            destination: frame0Array,
            height: h,
            width: w
        )
        try await preprocessor.bgraToPlanarRGB(
            pixelBuffer: frame1,
            destination: frame1Array,
            height: h,
            width: w
        )

        let provider = try MLDictionaryFeatureProvider(dictionary: [
            "frame0": MLFeatureValue(multiArray: frame0Array),
            "frame1": MLFeatureValue(multiArray: frame1Array)
        ])

        let out = try model.prediction(from: provider)
        guard let output = out.featureValue(for: "output")?.multiArrayValue else {
            throw InterpolatorError.missingOutput
        }
        return output
    }

    // MARK: - Private

    private func allocateBuffers(for orientation: Orientation) throws {
        let shape: [NSNumber] = [
            1,
            3,
            NSNumber(value: orientation.modelHeight),
            NSNumber(value: orientation.modelWidth)
        ]
        frame0Array = try MLMultiArray(shape: shape, dataType: .float32)
        frame1Array = try MLMultiArray(shape: shape, dataType: .float32)
    }

    private static func resolveCompiledModelURL() async throws -> URL {
        let fm = FileManager.default
        let docs = fm.urls(for: .documentDirectory, in: .userDomainMask).first!

        let docsCompiled = docs.appendingPathComponent("RIFE.mlmodelc")
        if fm.fileExists(atPath: docsCompiled.path) {
            return docsCompiled
        }

        let docsPackage = docs.appendingPathComponent("RIFE.mlpackage")
        if fm.fileExists(atPath: docsPackage.path) {
            return try await MLModel.compileModel(at: docsPackage)
        }

        if let bundlePackage = Bundle.main.url(forResource: "RIFE", withExtension: "mlpackage") {
            return try await MLModel.compileModel(at: bundlePackage)
        }

        if let bundleCompiled = Bundle.main.url(forResource: "RIFE", withExtension: "mlmodelc") {
            return bundleCompiled
        }

        if let resourceURL = Bundle.main.resourceURL {
            let candidate = resourceURL.appendingPathComponent("RIFE.mlmodelc")
            if fm.fileExists(atPath: candidate.path) {
                return candidate
            }
            let pkg = resourceURL.appendingPathComponent("RIFE.mlpackage")
            if fm.fileExists(atPath: pkg.path) {
                return try await MLModel.compileModel(at: pkg)
            }
        }

        throw InterpolatorError.modelNotFound
    }

    private static func describe(units: MLComputeUnits) -> String {
        switch units {
        case .all: return "all"
        case .cpuOnly: return "cpuOnly"
        case .cpuAndGPU: return "cpuAndGPU"
        case .cpuAndNeuralEngine: return "cpuAndNeuralEngine"
        @unknown default: return "unknown"
        }
    }

    enum InterpolatorError: LocalizedError {
        case modelNotLoaded
        case modelNotFound
        case missingOutput

        var errorDescription: String? {
            switch self {
            case .modelNotLoaded:
                return "RIFE model not loaded"
            case .modelNotFound:
                return "RIFE.mlpackage / RIFE.mlmodelc not found in bundle or Documents"
            case .missingOutput:
                return "Model output feature 'output' missing"
            }
        }
    }
}
