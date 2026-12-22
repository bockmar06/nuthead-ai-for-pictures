import Foundation
import Vision
import CoreML
import AppKit
import CoreImage
import CoreVideo

@available(macOS 14.0, *)
func saveGrayPNG(_ pixelBuffer: CVPixelBuffer, to url: URL, targetSize: CGSize? = nil, ciContext: CIContext) throws {
    var ci = CIImage(cvPixelBuffer: pixelBuffer)
    if let size = targetSize {
        let sx = size.width / max(ci.extent.width, 1.0)
        let sy = size.height / max(ci.extent.height, 1.0)
        if abs(sx - 1.0) > 1e-3 || abs(sy - 1.0) > 1e-3 {
            ci = ci.transformed(by: CGAffineTransform(scaleX: sx, y: sy))
        }
    }
    let extent = ci.extent
    let graySpace = CGColorSpaceCreateDeviceGray()
    guard let cg = ciContext.createCGImage(ci, from: extent, format: .L8, colorSpace: graySpace) else {
        throw NSError(domain: "vision_masks", code: 10, userInfo: [NSLocalizedDescriptionKey: "Failed to render gray CGImage"])
    }
    let rep = NSBitmapImageRep(cgImage: cg)
    guard let png = rep.representation(using: .png, properties: [:]) else {
        throw NSError(domain: "vision_masks", code: 11, userInfo: [NSLocalizedDescriptionKey: "Failed to encode PNG"])
    }
    try png.write(to: url)
}

/// `--no-ane`: the Neural Engine is shared with all programs. If its compiler service is stuck, every request that
/// needs it waits forever; the graphics processor computes the same networks without it.
@available(macOS 14.0, *)
func avoidNeuralEngine(_ requests: [VNRequest]) throws {
    for req in requests {
        for (stage, devices) in try req.supportedComputeStageDevices {
            let gpu = devices.first { if case .gpu = $0 { return true } else { return false } }
            let cpu = devices.first { if case .cpu = $0 { return true } else { return false } }
            if let device = gpu ?? cpu { req.setComputeDevice(device, for: stage) }
        }
    }
}

func performWithFallback(_ requests: [VNRequest], url: URL) throws -> VNImageRequestHandler {
    if CommandLine.arguments.contains("--no-ane"), #available(macOS 14.0, *) { try avoidNeuralEngine(requests) }
    let handler = VNImageRequestHandler(url: url, options: [:])
    do {
        try handler.perform(requests)
        return handler
    } catch {
        for req in requests {
            if let seg = req as? VNGeneratePersonSegmentationRequest {
                seg.usesCPUOnly = true
            }
            req.usesCPUOnly = true
        }
        let cpuHandler = VNImageRequestHandler(url: url, options: [:])
        try cpuHandler.perform(requests)
        return cpuHandler
    }
}

func run() throws {
    let args = CommandLine.arguments
    guard args.count >= 3 else {
        fputs("usage: vision_masks INPUT_IMAGE OUTPUT_DIR [--crop-seg]\n", stderr)
        exit(2)
    }
    let inputURL = URL(fileURLWithPath: args[1])
    let outputDir = URL(fileURLWithPath: args[2], isDirectory: true)
    let cropOnly = args.contains("--crop-seg")

    try FileManager.default.createDirectory(at: outputDir, withIntermediateDirectories: true)

    guard let baseCI = CIImage(contentsOf: inputURL) else {
        throw NSError(domain: "vision_masks", code: 1, userInfo: [NSLocalizedDescriptionKey: "Cannot load image"])
    }
    let orientedCI = baseCI.oriented(forExifOrientation: 1)
    let imgW = Int(orientedCI.extent.width.rounded())
    let imgH = Int(orientedCI.extent.height.rounded())
    let targetSize = CGSize(width: imgW, height: imgH)
    let ciContext = CIContext(options: [.useSoftwareRenderer: false])

    guard #available(macOS 14.0, *) else {
        throw NSError(domain: "vision_masks", code: 2, userInfo: [NSLocalizedDescriptionKey: "Requires macOS 14+"])
    }

    let segReq = VNGeneratePersonSegmentationRequest()
    segReq.qualityLevel = .accurate
    segReq.outputPixelFormat = kCVPixelFormatType_OneComponent8

    let pInstReq = VNGeneratePersonInstanceMaskRequest()

    if cropOnly {
        let handler = try performWithFallback([segReq, pInstReq], url: inputURL)
        if let segBuf = segReq.results?.first?.pixelBuffer {
            try saveGrayPNG(segBuf, to: outputDir.appendingPathComponent("person_seg.png"), targetSize: targetSize, ciContext: ciContext)
        }
        if let obs = pInstReq.results?.first, !obs.allInstances.isEmpty {
            let scaled = try obs.generateScaledMaskForImage(forInstances: obs.allInstances, from: handler)
            try saveGrayPNG(scaled, to: outputDir.appendingPathComponent("person_instances_union.png"), targetSize: targetSize, ciContext: ciContext)
        }
        return
    }

    let fgReq = VNGenerateForegroundInstanceMaskRequest()
    let handler = try performWithFallback([segReq, pInstReq, fgReq], url: inputURL)

    if let segBuf = segReq.results?.first?.pixelBuffer {
        try saveGrayPNG(segBuf, to: outputDir.appendingPathComponent("person_seg.png"), targetSize: targetSize, ciContext: ciContext)
    }
    if let fgObs = fgReq.results?.first, !fgObs.allInstances.isEmpty {
        let fgScaled = try fgObs.generateScaledMaskForImage(forInstances: fgObs.allInstances, from: handler)
        try saveGrayPNG(fgScaled, to: outputDir.appendingPathComponent("foreground_union.png"), targetSize: targetSize, ciContext: ciContext)
    }

    var instanceEntries: [[String: Any]] = []
    if let pObs = pInstReq.results?.first, !pObs.allInstances.isEmpty {
        let allScaled = try pObs.generateScaledMaskForImage(forInstances: pObs.allInstances, from: handler)
        try saveGrayPNG(allScaled, to: outputDir.appendingPathComponent("person_instances_union.png"), targetSize: targetSize, ciContext: ciContext)

        for idx in pObs.allInstances {
            let set = IndexSet(integer: idx)
            let instBuf = try pObs.generateScaledMaskForImage(forInstances: set, from: handler)
            let fname = String(format: "inst_%02d.png", idx)
            try saveGrayPNG(instBuf, to: outputDir.appendingPathComponent(fname), targetSize: targetSize, ciContext: ciContext)
            instanceEntries.append(["index": idx, "file": fname])
        }
    }

    let meta: [String: Any] = [
        "width": imgW,
        "height": imgH,
        "instances": instanceEntries,
    ]
    let jsonData = try JSONSerialization.data(withJSONObject: meta, options: [.prettyPrinted])
    try jsonData.write(to: outputDir.appendingPathComponent("masks.json"))
}

do {
    try run()
} catch {
    fputs("vision_masks error: \(error)\n", stderr)
    exit(1)
}
