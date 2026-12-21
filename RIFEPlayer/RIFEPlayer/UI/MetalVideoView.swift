import SwiftUI
import MetalKit
import Metal

struct MetalVideoView: UIViewRepresentable {
    let textureProvider: any TextureProviding

    func makeCoordinator() -> Coordinator {
        Coordinator(textureProvider: textureProvider)
    }

    func makeUIView(context: Context) -> MTKView {
        let device = MTLCreateSystemDefaultDevice()
        let view = MTKView(frame: .zero, device: device)
        view.framebufferOnly = true
        view.colorPixelFormat = .bgra8Unorm
        view.clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
        view.preferredFramesPerSecond = 60
        view.isPaused = false
        view.enableSetNeedsDisplay = false
        view.delegate = context.coordinator
        context.coordinator.setup(view: view)
        return view
    }

    func updateUIView(_ uiView: MTKView, context: Context) {
        context.coordinator.textureProvider = textureProvider
    }

    final class Coordinator: NSObject, MTKViewDelegate {
        var textureProvider: any TextureProviding
        private var commandQueue: MTLCommandQueue?
        private var pipelineState: MTLRenderPipelineState?
        private var sampler: MTLSamplerState?

        init(textureProvider: any TextureProviding) {
            self.textureProvider = textureProvider
        }

        func setup(view: MTKView) {
            guard let device = view.device else { return }
            commandQueue = device.makeCommandQueue()

            let library = device.makeDefaultLibrary()
            guard let vfunc = library?.makeFunction(name: "passthrough_vertex"),
                  let ffunc = library?.makeFunction(name: "passthrough_fragment") else {
                // Fallback: clear only; compute kernels still compile from same library
                return
            }

            let desc = MTLRenderPipelineDescriptor()
            desc.vertexFunction = vfunc
            desc.fragmentFunction = ffunc
            desc.colorAttachments[0].pixelFormat = view.colorPixelFormat
            pipelineState = try? device.makeRenderPipelineState(descriptor: desc)

            let sdesc = MTLSamplerDescriptor()
            sdesc.minFilter = .linear
            sdesc.magFilter = .linear
            sdesc.sAddressMode = .clampToEdge
            sdesc.tAddressMode = .clampToEdge
            sampler = device.makeSamplerState(descriptor: sdesc)
        }

        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

        func draw(in view: MTKView) {
            guard let drawable = view.currentDrawable,
                  let queue = commandQueue,
                  let texture = textureProvider.displayTexture,
                  let pipeline = pipelineState,
                  let rpd = view.currentRenderPassDescriptor else {
                return
            }

            rpd.colorAttachments[0].loadAction = .clear
            rpd.colorAttachments[0].storeAction = .store
            rpd.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)

            guard let cmd = queue.makeCommandBuffer(),
                  let enc = cmd.makeRenderCommandEncoder(descriptor: rpd) else {
                return
            }

            enc.setRenderPipelineState(pipeline)
            enc.setFragmentTexture(texture, index: 0)
            if let sampler {
                enc.setFragmentSamplerState(sampler, index: 0)
            }
            // 2 triangles = 6 vertices (fullscreen)
            enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 6)
            enc.endEncoding()
            cmd.present(drawable)
            cmd.commit()
        }
    }
}
