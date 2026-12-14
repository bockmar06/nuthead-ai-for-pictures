import Foundation
import CoreImage
import ImageIO

setbuf(stdout, nil)

struct ProbeResult: Encodable {
    let readable: Bool
    let width: Int
    let height: Int
    let neutralTemperature: Float
    let neutralTint: Float
    let error: String?
}

func emitProbe(_ res: ProbeResult) {
    if let data = try? JSONEncoder().encode(res),
       let str = String(data: data, encoding: .utf8) {
        print(str)
    }
}

let args = CommandLine.arguments
if args.count < 2 {
    fputs("usage: nuthead-raw-decode <input_raw> [<output_tiff>] [--probe] [--half] [--exposure <linear_mult>]\n", stderr)
    exit(2)
}

var inputPath: String?
var outputPath: String?
var probeOnly = false
var halfSize = false
var exposureMult: Float = 1.0

var i = 1
while i < args.count {
    let arg = args[i]
    switch arg {
    case "--probe":
        probeOnly = true
    case "--half":
        halfSize = true
    case "--exposure":
        i += 1
        if i < args.count, let v = Float(args[i]), v > 0 {
            exposureMult = v
        }
    default:
        if inputPath == nil {
            inputPath = arg
        } else if outputPath == nil {
            outputPath = arg
        }
    }
    i += 1
}

guard let inPath = inputPath else {
    fputs("missing input path\n", stderr)
    exit(2)
}

let inURL = URL(fileURLWithPath: inPath)
guard let raw = CIRAWFilter(imageURL: inURL) else {
    if probeOnly {
        emitProbe(ProbeResult(readable: false, width: 0, height: 0, neutralTemperature: 0, neutralTint: 0, error: "CIRAWFilter unavailable for file"))
    } else {
        fputs("CIRAWFilter unavailable for \(inPath)\n", stderr)
    }
    exit(1)
}

let native = raw.nativeSize
if probeOnly {
    if native.width <= 0 || native.height <= 0 {
        emitProbe(ProbeResult(readable: false, width: 0, height: 0, neutralTemperature: 0, neutralTint: 0, error: "Invalid native dimensions"))
        exit(1)
    }
    emitProbe(ProbeResult(
        readable: true,
        width: Int(native.width.rounded()),
        height: Int(native.height.rounded()),
        neutralTemperature: raw.neutralTemperature,
        neutralTint: raw.neutralTint,
        error: nil
    ))
    exit(0)
}

guard let outPath = outputPath else {
    fputs("missing output path\n", stderr)
    exit(2)
}

raw.scaleFactor = halfSize ? 0.5 : 1.0
raw.exposure = log2(max(exposureMult, 0.01))
raw.boostShadowAmount = 0.0
raw.localToneMapAmount = 0.0
raw.sharpnessAmount = 0.0

guard let image = raw.outputImage else {
    fputs("no CIRAWFilter outputImage for \(inPath)\n", stderr)
    exit(1)
}

let ctx = CIContext(options: [.workingColorSpace: CGColorSpace(name: CGColorSpace.sRGB)!])
guard let cs = CGColorSpace(name: CGColorSpace.sRGB) else {
    fputs("sRGB colorspace unavailable\n", stderr)
    exit(1)
}

let outURL = URL(fileURLWithPath: outPath)
do {
    try ctx.writeTIFFRepresentation(of: image, to: outURL, format: .RGBA16, colorSpace: cs, options: [:])
} catch {
    fputs("writeTIFFRepresentation failed: \(error)\n", stderr)
    exit(1)
}
