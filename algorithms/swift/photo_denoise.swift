import Foundation
import CoreML

setbuf(stdout, nil)

struct ResultSummary: Encodable {
    let ok: Bool
    let tiles: Int
    let elapsedSec: Double
    let compute: String
    let fallbackTiles: Int
}

func parseArgs() -> (input: String, output: String, width: Int, height: Int, model: String, strength: Float, textureKeep: Float, tile: Int, overlap: Int, compute: String) {
    let args = CommandLine.arguments
    var input = ""
    var output = ""
    var width = 0
    var height = 0
    var model = ""
    var strength: Float = 0.88
    var textureKeep: Float = 0.22
    var tile = 512
    var overlap = 64
    var compute = "gpu"

    var i = 1
    while i < args.count {
        let a = args[i]
        func nextVal() -> String? {
            i += 1
            return i < args.count ? args[i] : nil
        }
        switch a {
        case "--input": input = nextVal() ?? ""
        case "--output": output = nextVal() ?? ""
        case "--width": width = Int(nextVal() ?? "0") ?? 0
        case "--height": height = Int(nextVal() ?? "0") ?? 0
        case "--model": model = nextVal() ?? ""
        case "--strength": strength = Float(nextVal() ?? "0.88") ?? 0.88
        case "--texture-keep": textureKeep = Float(nextVal() ?? "0.22") ?? 0.22
        case "--tile": tile = max(64, Int(nextVal() ?? "512") ?? 512)
        case "--overlap": overlap = max(0, Int(nextVal() ?? "64") ?? 64)
        case "--compute": compute = (nextVal() ?? "gpu").lowercased()
        default: break
        }
        i += 1
    }
    if input.isEmpty || output.isEmpty || model.isEmpty || width <= 0 || height <= 0 {
        fputs("usage: nuthead-photo-denoise --input <rgb16> --output <rgb16> --width <W> --height <H> --model <mlmodelc> [--strength 0.88] [--texture-keep 0.22] [--tile 512] [--overlap 64] [--compute all|gpu|cpu]\n", stderr)
        exit(2)
    }
    return (input, output, width, height, model, strength, textureKeep, tile, overlap, compute)
}

func computeUnitsFor(_ name: String) -> MLComputeUnits {
    switch name {
    case "all": return .all
    case "cpu": return .cpuOnly
    default: return .cpuAndGPU
    }
}

func tilePositions(length: Int, tile: Int, stride: Int) -> [Int] {
    if length <= tile { return [0] }
    var set = Set<Int>()
    var pos = 0
    while pos < max(1, length - stride) {
        let start = min(pos, length - tile)
        set.insert(max(0, start))
        pos += stride
    }
    set.insert(max(0, length - tile))
    return set.sorted()
}

func reflectIndex(_ idx: Int, _ maxLen: Int) -> Int {
    if maxLen <= 1 { return 0 }
    var i = idx
    while i < 0 || i >= maxLen {
        if i < 0 { i = -i }
        if i >= maxLen { i = 2 * maxLen - 2 - i }
    }
    return i
}

func gaussian1DKernel(sigma: Float, radius: Int) -> [Float] {
    var k = [Float](repeating: 0, count: 2 * radius + 1)
    var sum: Float = 0
    for i in -radius...radius {
        let v = exp(-0.5 * Float(i * i) / (sigma * sigma))
        k[i + radius] = v
        sum += v
    }
    for i in 0..<k.count { k[i] /= sum }
    return k
}

func run() throws {
    let opts = parseArgs()
    let t0 = DispatchTime.now()

    let w = opts.width
    let h = opts.height
    let totalPixels = w * h
    let expectedBytes = totalPixels * 3 * MemoryLayout<UInt16>.size

    let inData = try Data(contentsOf: URL(fileURLWithPath: opts.input), options: .mappedIfSafe)
    if inData.count != expectedBytes {
        throw NSError(domain: "photo_denoise", code: 1, userInfo: [NSLocalizedDescriptionKey: "Input byte count \(inData.count) != expected \(expectedBytes)"])
    }

    var srcF = [Float](repeating: 0, count: totalPixels * 3)
    inData.withUnsafeBytes { rawBuf in
        let u16 = rawBuf.bindMemory(to: UInt16.self)
        let inv: Float = 1.0 / 65535.0
        for i in 0..<(totalPixels * 3) {
            srcF[i] = Float(UInt16(littleEndian: u16[i])) * inv
        }
    }

    let tile = opts.tile
    let strength = min(max(opts.strength, 0.0), 1.0)
    var clean = srcF
    var tilesRun = 0
    var fallbackTiles = 0

    if strength > 0.02 {
        let wh = max(h, tile)
        let ww = max(w, tile)
        var work = [Float](repeating: 0, count: wh * ww * 3)
        if wh == h && ww == w {
            work = srcF
        } else {
            for y in 0..<wh {
                let sy = reflectIndex(y, h)
                for x in 0..<ww {
                    let sx = reflectIndex(x, w)
                    let di = (y * ww + x) * 3
                    let si = (sy * w + sx) * 3
                    work[di] = srcF[si]
                    work[di + 1] = srcF[si + 1]
                    work[di + 2] = srcF[si + 2]
                }
            }
        }

        let overlap = min(opts.overlap, tile - 16)
        let stride = max(16, tile - overlap)
        let pad = overlap / 2
        let ys = tilePositions(length: wh, tile: tile, stride: stride)
        let xs = tilePositions(length: ww, tile: tile, stride: stride)

        var ramp1D = [Float](repeating: 1.0, count: tile)
        if pad > 0 {
            for i in 0..<pad {
                let r = max(1e-3, 0.5 - 0.5 * cos(Float.pi * Float(i) / Float(max(pad - 1, 1))))
                ramp1D[i] *= r
                ramp1D[tile - 1 - i] *= r
            }
        }
        var wPatch = [Float](repeating: 0, count: tile * tile)
        for y in 0..<tile {
            let wy = ramp1D[y]
            let row = y * tile
            for x in 0..<tile {
                wPatch[row + x] = wy * ramp1D[x]
            }
        }

        let modelURL = URL(fileURLWithPath: opts.model)
        let cfg = MLModelConfiguration()
        cfg.computeUnits = computeUnitsFor(opts.compute)
        let model = try MLModel(contentsOf: modelURL, configuration: cfg)
        let inputName = model.modelDescription.inputDescriptionsByName.keys.first ?? "input_rgb"
        var cpuModel: MLModel? = nil

        let inArr = try MLMultiArray(shape: [1, 3, NSNumber(value: tile), NSNumber(value: tile)], dataType: .float32)
        let inPtr = inArr.dataPointer.assumingMemoryBound(to: Float32.self)
        let plane = tile * tile
        let provider = try MLDictionaryFeatureProvider(dictionary: [inputName: MLFeatureValue(multiArray: inArr)])

        var acc = [Float](repeating: 0, count: wh * ww * 3)
        var wAcc = [Float](repeating: 0, count: wh * ww)

        for y0 in ys {
            for x0 in xs {
                // Copy tile RGB HWC -> CHW float32
                for dy in 0..<tile {
                    let srcRow = ((y0 + dy) * ww + x0) * 3
                    let dstRow = dy * tile
                    for dx in 0..<tile {
                        let s = srcRow + dx * 3
                        let p = dstRow + dx
                        inPtr[p] = work[s]
                        inPtr[plane + p] = work[s + 1]
                        inPtr[2 * plane + p] = work[s + 2]
                    }
                }

                var pred = try model.prediction(from: provider)
                var outName = pred.featureNames.contains("denoised_rgb") ? "denoised_rgb" : (pred.featureNames.first ?? "denoised_rgb")
                var outArr = pred.featureValue(for: outName)?.multiArrayValue
                var outPtr = outArr?.dataPointer.assumingMemoryBound(to: Float32.self)
                var valid = (outPtr != nil)
                if let ptr = outPtr, outArr?.dataType == .float32 {
                    for k in 0..<(3 * plane) {
                        if !ptr[k].isFinite {
                            valid = false
                            break
                        }
                    }
                } else {
                    valid = false
                }

                if !valid && opts.compute != "cpu" {
                    fallbackTiles += 1
                    if cpuModel == nil {
                        let cpuCfg = MLModelConfiguration()
                        cpuCfg.computeUnits = .cpuOnly
                        cpuModel = try MLModel(contentsOf: modelURL, configuration: cpuCfg)
                    }
                    if let cm = cpuModel {
                        pred = try cm.prediction(from: provider)
                        outName = pred.featureNames.contains("denoised_rgb") ? "denoised_rgb" : (pred.featureNames.first ?? "denoised_rgb")
                        outArr = pred.featureValue(for: outName)?.multiArrayValue
                        outPtr = outArr?.dataPointer.assumingMemoryBound(to: Float32.self)
                        if let ptr = outPtr, outArr?.dataType == .float32 {
                            valid = true
                            for k in 0..<(3 * plane) {
                                if !ptr[k].isFinite {
                                    valid = false
                                    break
                                }
                            }
                        }
                    }
                }

                for dy in 0..<tile {
                    let wy = y0 + dy
                    let accRow = (wy * ww + x0)
                    let pRow = dy * tile
                    for dx in 0..<tile {
                        let p = pRow + dx
                        let wp = wPatch[p]
                        let aIdx = accRow + dx
                        let rgbIdx = aIdx * 3
                        let r: Float
                        let g: Float
                        let b: Float
                        if valid, let ptr = outPtr {
                            r = min(max(ptr[p], 0.0), 1.0)
                            g = min(max(ptr[plane + p], 0.0), 1.0)
                            b = min(max(ptr[2 * plane + p], 0.0), 1.0)
                        } else {
                            r = inPtr[p]
                            g = inPtr[plane + p]
                            b = inPtr[2 * plane + p]
                        }
                        acc[rgbIdx] += r * wp
                        acc[rgbIdx + 1] += g * wp
                        acc[rgbIdx + 2] += b * wp
                        wAcc[aIdx] += wp
                    }
                }
                tilesRun += 1
            }
        }

        let invStrength = 1.0 - strength
        for y in 0..<h {
            for x in 0..<w {
                let wIdx = y * ww + x
                let cIdx = (y * w + x) * 3
                let aIdx = wIdx * 3
                let denom = max(wAcc[wIdx], 1e-6)
                let dr = acc[aIdx] / denom
                let dg = acc[aIdx + 1] / denom
                let db = acc[aIdx + 2] / denom
                clean[cIdx] = srcF[cIdx] * invStrength + dr * strength
                clean[cIdx + 1] = srcF[cIdx + 1] * invStrength + dg * strength
                clean[cIdx + 2] = srcF[cIdx + 2] * invStrength + db * strength
            }
        }
    }

    // Monochrome luminance micro-texture return (preserves crisp photographic bite without chromatic speckle)
    if opts.textureKeep > 0.0 {
        var srcL = [Float](repeating: 0, count: totalPixels)
        for i in 0..<totalPixels {
            let b = i * 3
            srcL[i] = srcF[b] * 0.2126 + srcF[b + 1] * 0.7152 + srcF[b + 2] * 0.0722
        }
        let rad = 3
        let k = gaussian1DKernel(sigma: 1.0, radius: rad)
        var tmpH = [Float](repeating: 0, count: totalPixels)
        for y in 0..<h {
            let row = y * w
            for x in 0..<w {
                var s: Float = 0
                for dx in -rad...rad {
                    let xx = min(max(x + dx, 0), w - 1)
                    s += k[dx + rad] * srcL[row + xx]
                }
                tmpH[row + x] = s
            }
        }
        let tk = opts.textureKeep
        for y in 0..<h {
            let row = y * w
            for x in 0..<w {
                var blurL: Float = 0
                for dy in -rad...rad {
                    let yy = min(max(y + dy, 0), h - 1)
                    blurL += k[dy + rad] * tmpH[yy * w + x]
                }
                let idx = row + x
                let sl = srcL[idx]
                let rawLHf = min(max(sl - blurL, -0.025), 0.025)
                let litW = min(max((sl - 0.06) / 0.20, 0.0), 1.0)
                let add = rawLHf * tk * litW
                let b = idx * 3
                clean[b] = min(max(clean[b] + add, 0.0), 1.0)
                clean[b + 1] = min(max(clean[b + 1] + add, 0.0), 1.0)
                clean[b + 2] = min(max(clean[b + 2] + add, 0.0), 1.0)
            }
        }
    }

    var outData = Data(count: expectedBytes)
    outData.withUnsafeMutableBytes { rawBuf in
        let dst = rawBuf.bindMemory(to: UInt16.self)
        for i in 0..<(totalPixels * 3) {
            let q = UInt16((min(max(clean[i], 0.0), 1.0) * 65535.0).rounded())
            dst[i] = q.littleEndian
        }
    }

    let outURL = URL(fileURLWithPath: opts.output)
    try FileManager.default.createDirectory(at: outURL.deletingLastPathComponent(), withIntermediateDirectories: true)
    let tmpURL = URL(fileURLWithPath: opts.output + ".tmp")
    try outData.write(to: tmpURL, options: .atomic)
    _ = try? FileManager.default.removeItem(at: outURL)
    try FileManager.default.moveItem(at: tmpURL, to: outURL)

    let elapsed = Double(DispatchTime.now().uptimeNanoseconds - t0.uptimeNanoseconds) / 1e9
    let summary = ResultSummary(
        ok: true,
        tiles: tilesRun,
        elapsedSec: (elapsed * 100.0).rounded() / 100.0,
        compute: opts.compute,
        fallbackTiles: fallbackTiles
    )
    let json = try JSONEncoder().encode(summary)
    if let s = String(data: json, encoding: .utf8) {
        print(s)
    }
}

do {
    try run()
} catch {
    fputs("nuthead-photo-denoise error: \(error)\n", stderr)
    exit(1)
}
