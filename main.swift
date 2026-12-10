import Cocoa
import Metal
import ImageIO
import CoreGraphics
import Accelerate
import AVFoundation

// MARK: - Metal Compute Shader (MTLBuffer-backed: Supports >16K Panoramas, Pure Lanczos-3)
let metalShaderSource = """
#include <metal_stdlib>
using namespace metal;

constant float PI = 3.14159265358979323846f;

struct Params {
    int srcWidth;
    int srcHeight;
    int dstWidth;
    int dstHeight;
    int faceIndex;
    int yOffset;
    int is16Bit;
};

inline float sinc(float x) {
    if (abs(x) < 1e-6f) return 1.0f;
    float px = PI * x;
    return sin(px) / px;
}

inline float lanczos3(float x) {
    float ax = abs(x);
    if (ax >= 3.0f) return 0.0f;
    return sinc(x) * sinc(x / 3.0f);
}

inline float3 readBufferPixel(device const void* buf, long idx, int is16Bit) {
    if (is16Bit != 0) {
        ushort4 v = ((device const ushort4*)buf)[idx];
        return float3(v.rgb) / 65535.0f;
    } else {
        uchar4 v = ((device const uchar4*)buf)[idx];
        return float3(v.rgb) / 255.0f;
    }
}

inline void writeBufferPixel(device void* buf, long idx, float3 rgb, int is16Bit) {
    float3 c = clamp(rgb, 0.0f, 1.0f);
    if (is16Bit != 0) {
        ushort4 outV = ushort4(
            ushort(round(c.r * 65535.0f)),
            ushort(round(c.g * 65535.0f)),
            ushort(round(c.b * 65535.0f)),
            65535
        );
        ((device ushort4*)buf)[idx] = outV;
    } else {
        uchar4 outV = uchar4(
            uchar(round(c.r * 255.0f)),
            uchar(round(c.g * 255.0f)),
            uchar(round(c.b * 255.0f)),
            255
        );
        ((device uchar4*)buf)[idx] = outV;
    }
}

// Face order: 0=Front (+Z), 1=Right (+X), 2=Back (-Z), 3=Left (-X), 4=Up (+Y), 5=Down (-Y)
inline float3 faceUVToDir(int face, float u, float v) {
    switch (face) {
        case 0:  return float3( u, -v,  1.0f);
        case 1:  return float3( 1.0f, -v, -u);
        case 2:  return float3(-u, -v, -1.0f);
        case 3:  return float3(-1.0f, -v,  u);
        case 4:  return float3( u,  1.0f,  v);
        default: return float3( u, -1.0f, -v);
    }
}

inline void dirToFaceUV(float3 d, thread int &face, thread float &u, thread float &v) {
    float ax = abs(d.x);
    float ay = abs(d.y);
    float az = abs(d.z);
    if (az >= ax && az >= ay) {
        if (d.z >= 0.0f) {
            face = 0;
            u =  d.x / az;
            v = -d.y / az;
        } else {
            face = 2;
            u = -d.x / az;
            v = -d.y / az;
        }
    } else if (ax >= ay && ax >= az) {
        if (d.x >= 0.0f) {
            face = 1;
            u = -d.z / ax;
            v = -d.y / ax;
        } else {
            face = 3;
            u =  d.z / ax;
            v = -d.y / ax;
        }
    } else {
        if (d.y >= 0.0f) {
            face = 4;
            u =  d.x / ay;
            v =  d.z / ay;
        } else {
            face = 5;
            u =  d.x / ay;
            v = -d.z / ay;
        }
    }
}

inline float3 readEquiSeamless(device const void* srcBuf, int ix, int iy, int W, int H, int is16Bit) {
    int y = iy;
    int x = ix;
    if (y < 0) {
        y = -y - 1;
        x += W / 2;
    } else if (y >= H) {
        y = 2 * H - 1 - y;
        x += W / 2;
    }
    x = ((x % W) + W) % W;
    y = clamp(y, 0, H - 1);
    long idx = long(y) * long(W) + long(x);
    return readBufferPixel(srcBuf, idx, is16Bit);
}

inline float3 readFacePixel(device const void* f0,
                            device const void* f1,
                            device const void* f2,
                            device const void* f3,
                            device const void* f4,
                            device const void* f5,
                            int face, long idx, int is16Bit) {
    switch (face) {
        case 0:  return readBufferPixel(f0, idx, is16Bit);
        case 1:  return readBufferPixel(f1, idx, is16Bit);
        case 2:  return readBufferPixel(f2, idx, is16Bit);
        case 3:  return readBufferPixel(f3, idx, is16Bit);
        case 4:  return readBufferPixel(f4, idx, is16Bit);
        default: return readBufferPixel(f5, idx, is16Bit);
    }
}

inline float3 readCubeSeamless(device const void* f0,
                               device const void* f1,
                               device const void* f2,
                               device const void* f3,
                               device const void* f4,
                               device const void* f5,
                               int face, int ix, int iy, int N, int is16Bit) {
    int targetFace = face;
    int tx = ix;
    int ty = iy;
    if (ix < 0 || ix >= N || iy < 0 || iy >= N) {
        float u = (2.0f * (float(ix) + 0.5f) / float(N)) - 1.0f;
        float v = (2.0f * (float(iy) + 0.5f) / float(N)) - 1.0f;
        float3 dir = faceUVToDir(face, u, v);
        float au, av;
        dirToFaceUV(dir, targetFace, au, av);
        tx = clamp(int(floor((au + 1.0f) * 0.5f * float(N))), 0, N - 1);
        ty = clamp(int(floor((av + 1.0f) * 0.5f * float(N))), 0, N - 1);
    }
    long idx = long(ty) * long(N) + long(tx);
    return readFacePixel(f0, f1, f2, f3, f4, f5, targetFace, idx, is16Bit);
}

// Kernel 1: Equirectangular 2:1 -> Cube Face
kernel void equiToCube(device const void* srcBuf [[buffer(0)]],
                       device void* dstBuf [[buffer(1)]],
                       constant Params &p [[buffer(2)]],
                       uint2 gid [[thread_position_in_grid]]) {
    int dstY = int(gid.y) + p.yOffset;
    if (int(gid.x) >= p.dstWidth || dstY >= p.dstHeight) return;

    float u = (2.0f * (float(gid.x) + 0.5f) / float(p.dstWidth)) - 1.0f;
    float v = (2.0f * (float(dstY) + 0.5f) / float(p.dstHeight)) - 1.0f;

    float3 d = normalize(faceUVToDir(p.faceIndex, u, v));
    float theta = atan2(d.x, d.z);
    float phi = asin(clamp(d.y, -1.0f, 1.0f));

    float sx = ((theta / (2.0f * PI)) + 0.5f) * float(p.srcWidth) - 0.5f;
    float sy = (0.5f - (phi / PI)) * float(p.srcHeight) - 0.5f;

    int ix0 = int(floor(sx));
    int iy0 = int(floor(sy));

    float3 accum = float3(0.0f);
    float wSum = 0.0f;

    for (int dy = -2; dy <= 3; ++dy) {
        float wy = lanczos3(sy - float(iy0 + dy));
        if (wy == 0.0f) continue;
        for (int dx = -2; dx <= 3; ++dx) {
            float wx = lanczos3(sx - float(ix0 + dx));
            float w = wx * wy;
            if (w == 0.0f) continue;
            float3 tap = readEquiSeamless(srcBuf, ix0 + dx, iy0 + dy, p.srcWidth, p.srcHeight, p.is16Bit);
            accum += tap * w;
            wSum += w;
        }
    }

    float3 finalRGB = (wSum > 0.0f) ? (accum / wSum) : float3(0.0f);
    long outIdx = long(dstY) * long(p.dstWidth) + long(gid.x);
    writeBufferPixel(dstBuf, outIdx, finalRGB, p.is16Bit);
}

// Kernel 2: 6 Cube Faces -> Equirectangular 2:1
kernel void cubeToEqui(device const void* f0 [[buffer(0)]],
                       device const void* f1 [[buffer(1)]],
                       device const void* f2 [[buffer(2)]],
                       device const void* f3 [[buffer(3)]],
                       device const void* f4 [[buffer(4)]],
                       device const void* f5 [[buffer(5)]],
                       device void* dstBuf [[buffer(6)]],
                       constant Params &p [[buffer(7)]],
                       uint2 gid [[thread_position_in_grid]]) {
    int dstY = int(gid.y) + p.yOffset;
    if (int(gid.x) >= p.dstWidth || dstY >= p.dstHeight) return;

    int N = p.srcWidth;
    float theta = (((float(gid.x) + 0.5f) / float(p.dstWidth)) - 0.5f) * 2.0f * PI;
    float phi   = (0.5f - ((float(dstY) + 0.5f) / float(p.dstHeight))) * PI;

    float cosPhi = cos(phi);
    float3 d = float3(cosPhi * sin(theta), sin(phi), cosPhi * cos(theta));

    int face;
    float u, v;
    dirToFaceUV(d, face, u, v);

    float fx = ((u + 1.0f) * 0.5f) * float(N) - 0.5f;
    float fy = ((v + 1.0f) * 0.5f) * float(N) - 0.5f;

    int ix0 = int(floor(fx));
    int iy0 = int(floor(fy));

    float3 accum = float3(0.0f);
    float wSum = 0.0f;

    for (int dy = -2; dy <= 3; ++dy) {
        float wy = lanczos3(fy - float(iy0 + dy));
        if (wy == 0.0f) continue;
        for (int dx = -2; dx <= 3; ++dx) {
            float wx = lanczos3(fx - float(ix0 + dx));
            float w = wx * wy;
            if (w == 0.0f) continue;
            float3 tap = readCubeSeamless(f0, f1, f2, f3, f4, f5, face, ix0 + dx, iy0 + dy, N, p.is16Bit);
            accum += tap * w;
            wSum += w;
        }
    }

    float3 finalRGB = (wSum > 0.0f) ? (accum / wSum) : float3(0.0f);
    long outIdx = long(dstY) * long(p.dstWidth) + long(gid.x);
    writeBufferPixel(dstBuf, outIdx, finalRGB, p.is16Bit);
}
"""

// MARK: - Cubeface Naming Conventions
struct CubeNamingScheme: Hashable {
    let id: String
    let label: String
    let tokens: [String]
    let standaloneOnly: Bool

    static let exportScheme = CubeNamingScheme(
        id: "std_underscore",
        label: "Standard (_f/_r/_b/_l/_u/_d)",
        tokens: ["_f", "_r", "_b", "_l", "_u", "_d"],
        standaloneOnly: false
    )

    static let allImportSchemes: [CubeNamingScheme] = [
        CubeNamingScheme(id: "std_underscore", label: "_f/_r/_b/_l/_u/_d", tokens: ["_f", "_r", "_b", "_l", "_u", "_d"], standaloneOnly: false),
        CubeNamingScheme(id: "std_dash",       label: "-f/-r/-b/-l/-u/-d", tokens: ["-f", "-r", "-b", "-l", "-u", "-d"], standaloneOnly: false),
        CubeNamingScheme(id: "std_dot",        label: ".f/.r/.b/.l/.u/.d", tokens: [".f", ".r", ".b", ".l", ".u", ".d"], standaloneOnly: false),
        CubeNamingScheme(id: "std_bare",       label: "f/r/b/l/u/d",       tokens: ["f", "r", "b", "l", "u", "d"],       standaloneOnly: true),

        CubeNamingScheme(id: "dir_underscore", label: "_front/_right/_back/_left/_up/_down", tokens: ["_front", "_right", "_back", "_left", "_up", "_down"], standaloneOnly: false),
        CubeNamingScheme(id: "dir_dash",       label: "-front/-right/-back/-left/-up/-down", tokens: ["-front", "-right", "-back", "-left", "-up", "-down"], standaloneOnly: false),
        CubeNamingScheme(id: "dir_dot",        label: ".front/.right/.back/.left/.up/.down", tokens: [".front", ".right", ".back", ".left", ".up", ".down"], standaloneOnly: false),
        CubeNamingScheme(id: "dir_bare",       label: "front/right/back/left/up/down",       tokens: ["front", "right", "back", "left", "up", "down"],       standaloneOnly: true),

        CubeNamingScheme(id: "tb_underscore",  label: "_front/_right/_back/_left/_top/_bottom", tokens: ["_front", "_right", "_back", "_left", "_top", "_bottom"], standaloneOnly: false),
        CubeNamingScheme(id: "tb_dash",        label: "-front/-right/-back/-left/-top/-bottom", tokens: ["-front", "-right", "-back", "-left", "-top", "-bottom"], standaloneOnly: false),
        CubeNamingScheme(id: "tb_dot",         label: ".front/.right/.back/.left/.top/.bottom", tokens: [".front", ".right", ".back", ".left", ".top", ".bottom"], standaloneOnly: false),
        CubeNamingScheme(id: "tb_bare",        label: "front/right/back/left/top/bottom",       tokens: ["front", "right", "back", "left", "top", "bottom"],       standaloneOnly: true),

        CubeNamingScheme(id: "gl_short_us",    label: "_pz/_px/_nz/_nx/_py/_ny",         tokens: ["_pz", "_px", "_nz", "_nx", "_py", "_ny"],         standaloneOnly: false),
        CubeNamingScheme(id: "gl_short_dash",  label: "-pz/-px/-nz/-nx/-py/-ny",         tokens: ["-pz", "-px", "-nz", "-nx", "-py", "-ny"],         standaloneOnly: false),
        CubeNamingScheme(id: "gl_short_bare",  label: "pz/px/nz/nx/py/ny",               tokens: ["pz", "px", "nz", "nx", "py", "ny"],               standaloneOnly: true),
        CubeNamingScheme(id: "gl_long_us",     label: "_posz/_posx/_negz/_negx/_posy/_negy", tokens: ["_posz", "_posx", "_negz", "_negx", "_posy", "_negy"], standaloneOnly: false),
        CubeNamingScheme(id: "gl_long_dash",   label: "-posz/-posx/-negz/-negx/-posy/-negy", tokens: ["-posz", "-posx", "-negz", "-negx", "-posy", "-negy"], standaloneOnly: false),
        CubeNamingScheme(id: "gl_long_bare",   label: "posz/posx/negz/negx/posy/negy",       tokens: ["posz", "posx", "negz", "negx", "posy", "negy"],       standaloneOnly: true),

        CubeNamingScheme(id: "num1_us",        label: "_1/_2/_3/_4/_5/_6",      tokens: ["_1", "_2", "_3", "_4", "_5", "_6"],      standaloneOnly: false),
        CubeNamingScheme(id: "num1_dash",      label: "-1/-2/-3/-4/-5/-6",      tokens: ["-1", "-2", "-3", "-4", "-5", "-6"],      standaloneOnly: false),
        CubeNamingScheme(id: "num1_dot",       label: ".1/.2/.3/.4/.5/.6",      tokens: [".1", ".2", ".3", ".4", ".5", ".6"],      standaloneOnly: false),
        CubeNamingScheme(id: "num1_face_us",   label: "_face1.._face6",         tokens: ["_face1", "_face2", "_face3", "_face4", "_face5", "_face6"], standaloneOnly: false),
        CubeNamingScheme(id: "num1_cube_us",   label: "_cube1.._cube6",         tokens: ["_cube1", "_cube2", "_cube3", "_cube4", "_cube5", "_cube6"], standaloneOnly: false),
        CubeNamingScheme(id: "num1_face_bare", label: "face_1..face_6",         tokens: ["face_1", "face_2", "face_3", "face_4", "face_5", "face_6"], standaloneOnly: true),
        CubeNamingScheme(id: "num1_bare",      label: "1..6",                   tokens: ["1", "2", "3", "4", "5", "6"],                 standaloneOnly: true),

        CubeNamingScheme(id: "num0_us",        label: "_0/_1/_2/_3/_4/_5",      tokens: ["_0", "_1", "_2", "_3", "_4", "_5"],      standaloneOnly: false),
        CubeNamingScheme(id: "num0_dash",      label: "-0/-1/-2/-3/-4/-5",      tokens: ["-0", "-1", "-2", "-3", "-4", "-5"],      standaloneOnly: false),
        CubeNamingScheme(id: "num0_dot",       label: ".0/.1/.2/.3/.4/.5",      tokens: [".0", ".1", ".2", ".3", ".4", ".5"],      standaloneOnly: false),
        CubeNamingScheme(id: "num0_face_us",   label: "_face0.._face5",         tokens: ["_face0", "_face1", "_face2", "_face3", "_face4", "_face5"], standaloneOnly: false),
        CubeNamingScheme(id: "num0_cube_us",   label: "_cube0.._cube5",         tokens: ["_cube0", "_cube1", "_cube2", "_cube3", "_cube4", "_cube5"], standaloneOnly: false),
        CubeNamingScheme(id: "num0_face_bare", label: "face_0..face_5",         tokens: ["face_0", "face_1", "face_2", "face_3", "face_4", "face_5"], standaloneOnly: true),
        CubeNamingScheme(id: "num0_bare",      label: "0..5",                   tokens: ["0", "1", "2", "3", "4", "5"],                 standaloneOnly: true)
    ]

    func fileStem(for baseName: String, faceIndex: Int) -> String {
        let tok = tokens[faceIndex]
        if standaloneOnly || baseName.isEmpty {
            return tok
        }
        return baseName + tok
    }

    static func detectScheme(for stem: String, in directory: URL) -> (baseName: String, scheme: CubeNamingScheme)? {
        let lowerStem = stem.lowercased()
        var candidates: [(baseName: String, scheme: CubeNamingScheme)] = []

        for scheme in allImportSchemes {
            for tok in scheme.tokens {
                let lowerTok = tok.lowercased()
                if scheme.standaloneOnly {
                    if lowerStem == lowerTok {
                        candidates.append((baseName: "", scheme: scheme))
                    }
                } else {
                    if lowerStem.count > lowerTok.count && lowerStem.hasSuffix(lowerTok) {
                        let base = String(stem.dropLast(tok.count))
                        candidates.append((baseName: base, scheme: scheme))
                    }
                }
            }
        }

        if candidates.isEmpty { return nil }
        if candidates.count == 1 { return candidates[0] }

        let allowedExts = Set(["tif", "tiff", "png", "jpg", "jpeg"])
        let dirStems: Set<String>
        if let items = try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles]) {
            dirStems = Set(items.compactMap { url -> String? in
                guard allowedExts.contains(url.pathExtension.lowercased()) else { return nil }
                return url.deletingPathExtension().lastPathComponent.lowercased()
            })
        } else {
            dirStems = []
        }

        var bestCandidate = candidates[0]
        var bestScore = -1

        for cand in candidates {
            var score = 0
            for idx in 0..<6 {
                let expected = cand.scheme.fileStem(for: cand.baseName, faceIndex: idx).lowercased()
                if dirStems.contains(expected) {
                    score += 1
                }
            }
            if score > bestScore {
                bestScore = score
                bestCandidate = cand
            }
        }

        return bestCandidate
    }
}

// MARK: - Job & UI Row Models
struct ShaderParams {
    var srcWidth: Int32
    var srcHeight: Int32
    var dstWidth: Int32
    var dstHeight: Int32
    var faceIndex: Int32
    var yOffset: Int32
    var is16Bit: Int32
}

enum ConversionJob {
    case equiToCube(sourceURL: URL, width: Int, height: Int)
    case cubeToEqui(directory: URL, baseName: String, scheme: CubeNamingScheme, faceSize: Int)

    var uniqueKey: String {
        switch self {
        case .equiToCube(let url, _, _):
            return "equi|\(url.path.lowercased())"
        case .cubeToEqui(let dir, let baseName, let scheme, _):
            return "cube|\(dir.path.lowercased())|\(baseName.lowercased())|\(scheme.id)"
        }
    }

    var title: String {
        switch self {
        case .equiToCube(let url, _, _):
            return url.lastPathComponent
        case .cubeToEqui(_, let baseName, let scheme, _):
            let name = baseName.isEmpty ? "cubefaces" : baseName
            return "\(name) (\(scheme.label))"
        }
    }

    var subtitle: String {
        switch self {
        case .equiToCube(_, let w, let h):
            let face = Int(round(Double(w) / Double.pi))
            return "Sphere \(w)x\(h) => Cube \(face)x\(face) (tif)"
        case .cubeToEqui(_, _, _, let face):
            let rawW = Int(round(Double(face) * Double.pi))
            let outW = (rawW % 2 == 0) ? rawW : rawW + 1
            let outH = outW / 2
            return "Cube \(face)x\(face) => Sphere \(outW)x\(outH) (tif)"
        }
    }
}

struct QueuedTask {
    let rowIndex: Int
    let job: ConversionJob
}

struct JobRowItem {
    let index: Int
    let title: String
    var subtitle: String
    var targetPct: Double
    var displayedPct: Double
    var isError: Bool
    var isCancelled: Bool
}

struct LoadedImageBuffer {
    let buffer: MTLBuffer
    let width: Int
    let height: Int
    let is16Bit: Bool
    let colorSpace: CGColorSpace
    let properties: [CFString: Any]
    let xmpMetadata: CGImageMetadata?
}

// MARK: - Metal Panorama Engine (MTLBuffer-Based for Arbitrary Resolution >16K)
final class PanoEngine {
    let device: MTLDevice
    let commandQueue: MTLCommandQueue
    let equiToCubePipeline: MTLComputePipelineState
    let cubeToEquiPipeline: MTLComputePipelineState

    init?() {
        guard let dev = MTLCreateSystemDefaultDevice(),
              let queue = dev.makeCommandQueue() else {
            return nil
        }
        self.device = dev
        self.commandQueue = queue

        do {
            let library = try dev.makeLibrary(source: metalShaderSource, options: nil)
            guard let fn1 = library.makeFunction(name: "equiToCube"),
                  let fn2 = library.makeFunction(name: "cubeToEqui") else {
                return nil
            }
            self.equiToCubePipeline = try dev.makeComputePipelineState(function: fn1)
            self.cubeToEquiPipeline = try dev.makeComputePipelineState(function: fn2)
        } catch {
            NSLog("Metal compilation error: \(error)")
            return nil
        }
    }

    static func peekImageDimensions(from url: URL) -> (width: Int, height: Int)? {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let props = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
              let w = props[kCGImagePropertyPixelWidth] as? Int,
              let h = props[kCGImagePropertyPixelHeight] as? Int else {
            return nil
        }
        return (w, h)
    }

    static func fileModificationDate(for url: URL) -> Date {
        if let vals = try? url.resourceValues(forKeys: [.contentModificationDateKey]),
           let date = vals.contentModificationDate {
            return date
        }
        return .distantPast
    }

    static func latestCubefaceModificationDate(directory: URL, baseName: String, scheme: CubeNamingScheme) -> Date {
        guard let items = try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: [.contentModificationDateKey], options: [.skipsHiddenFiles]) else {
            return .distantPast
        }
        let allowedExts = Set(["tif", "tiff", "png", "jpg", "jpeg"])
        let expectedStems = Set((0..<6).map { scheme.fileStem(for: baseName, faceIndex: $0).lowercased() })

        var newest = Date.distantPast
        for url in items {
            let ext = url.pathExtension.lowercased()
            guard allowedExts.contains(ext) else { continue }
            let stem = url.deletingPathExtension().lastPathComponent.lowercased()
            if expectedStems.contains(stem) {
                let d = fileModificationDate(for: url)
                if d > newest {
                    newest = d
                }
            }
        }
        return newest
    }

    func loadBuffer(from url: URL, forceIs16Bit: Bool? = nil) throws -> LoadedImageBuffer {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let cgImage = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
            throw NSError(domain: "PanoEngine", code: 1, userInfo: [NSLocalizedDescriptionKey: "Cannot read image: \(url.lastPathComponent)"])
        }

        let width = cgImage.width
        let height = cgImage.height
        let bpc = cgImage.bitsPerComponent
        let is16Bit = forceIs16Bit ?? (bpc > 8)

        let rawProps = (CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any]) ?? [:]
        let rawXMP = CGImageSourceCopyMetadataAtIndex(source, 0, nil)

        let targetColorSpace: CGColorSpace
        if let cs = cgImage.colorSpace, cs.model == .rgb {
            targetColorSpace = cs
        } else {
            targetColorSpace = CGColorSpace(name: CGColorSpace.sRGB)!
        }

        let bytesPerComponent = is16Bit ? 2 : 1
        let dstBytesPerRow = width * 4 * bytesPerComponent
        let dstTotalBytes = height * dstBytesPerRow

        guard let mtlBuffer = device.makeBuffer(length: dstTotalBytes, options: .storageModeShared) else {
            throw NSError(domain: "PanoEngine", code: 3, userInfo: [NSLocalizedDescriptionKey: "GPU/RAM buffer allocation failed (\(dstTotalBytes / (1024 * 1024)) MB)"])
        }

        let dstBitmapInfo = CGBitmapInfo(
            rawValue: CGImageAlphaInfo.noneSkipLast.rawValue | (is16Bit ? CGBitmapInfo.byteOrder16Little.rawValue : 0)
        )

        var converted = false

        if cgImage.colorSpace?.model == .rgb || cgImage.colorSpace == nil {
            var srcFormat = vImage_CGImageFormat(
                bitsPerComponent: UInt32(bpc),
                bitsPerPixel: UInt32(cgImage.bitsPerPixel),
                colorSpace: nil,
                bitmapInfo: cgImage.bitmapInfo,
                version: 0,
                decode: nil,
                renderingIntent: .defaultIntent
            )

            var srcBuffer = vImage_Buffer()
            let initErr = vImageBuffer_InitWithCGImage(
                &srcBuffer,
                &srcFormat,
                nil,
                cgImage,
                vImage_Flags(kvImageNoAllocate)
            )

            var dstFormat = vImage_CGImageFormat(
                bitsPerComponent: is16Bit ? 16 : 8,
                bitsPerPixel: is16Bit ? 64 : 32,
                colorSpace: nil,
                bitmapInfo: dstBitmapInfo,
                version: 0,
                decode: nil,
                renderingIntent: .defaultIntent
            )

            if initErr == kvImageNoError {
                defer { free(srcBuffer.data) }

                var convertErr: vImage_Error = kvImageNoError
                let converter = vImageConverter_CreateWithCGImageFormat(
                    &srcFormat,
                    &dstFormat,
                    nil,
                    vImage_Flags(kvImageDoNotTile),
                    &convertErr
                )?.takeRetainedValue()

                if convertErr == kvImageNoError, let converter = converter {
                    var dstBuffer = vImage_Buffer(
                        data: mtlBuffer.contents(),
                        height: vImagePixelCount(height),
                        width: vImagePixelCount(width),
                        rowBytes: dstBytesPerRow
                    )
                    let err = vImageConvert_AnyToAny(
                        converter,
                        &srcBuffer,
                        &dstBuffer,
                        nil,
                        vImage_Flags(kvImageDoNotTile)
                    )
                    if err == kvImageNoError {
                        converted = true
                    }
                }
            }
        }

        if !converted {
            guard let ctx = CGContext(data: mtlBuffer.contents(),
                                      width: width,
                                      height: height,
                                      bitsPerComponent: is16Bit ? 16 : 8,
                                      bytesPerRow: dstBytesPerRow,
                                      space: targetColorSpace,
                                      bitmapInfo: dstBitmapInfo.rawValue) else {
                throw NSError(domain: "PanoEngine", code: 2, userInfo: [NSLocalizedDescriptionKey: "Failed decoding pixel buffer: \(url.lastPathComponent)"])
            }
            ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))
        }

        return LoadedImageBuffer(buffer: mtlBuffer,
                                 width: width,
                                 height: height,
                                 is16Bit: is16Bit,
                                 colorSpace: targetColorSpace,
                                 properties: rawProps,
                                 xmpMetadata: rawXMP)
    }

    private func buildOutputProperties(from sourceProps: [CFString: Any], width: Int, height: Int) -> [CFString: Any] {
        var result = sourceProps
        result[kCGImagePropertyPixelWidth] = width
        result[kCGImagePropertyPixelHeight] = height
        result.removeValue(forKey: kCGImagePropertyOrientation)
        result.removeValue(forKey: kCGImagePropertyProfileName)
        result.removeValue(forKey: kCGImagePropertyColorModel)
        result[kCGImageDestinationMergeMetadata] = kCFBooleanTrue

        var tiffDict = (result[kCGImagePropertyTIFFDictionary] as? [CFString: Any]) ?? [:]
        tiffDict[kCGImagePropertyTIFFOrientation] = 1
        tiffDict[kCGImagePropertyTIFFSoftware] = "CubeConverter"
        tiffDict[kCGImagePropertyTIFFCompression] = 5
        result[kCGImagePropertyTIFFDictionary] = tiffDict

        if var exifDict = result[kCGImagePropertyExifDictionary] as? [CFString: Any] {
            exifDict[kCGImagePropertyExifPixelXDimension] = width
            exifDict[kCGImagePropertyExifPixelYDimension] = height
            result[kCGImagePropertyExifDictionary] = exifDict
        }
        return result
    }

    private func buildOutputMetadata(from sourceXMP: CGImageMetadata?, width: Int, height: Int, setGPano: Bool) -> CGMutableImageMetadata {
        let mutableMeta: CGMutableImageMetadata
        if let src = sourceXMP, let copy = CGImageMetadataCreateMutableCopy(src) {
            mutableMeta = copy
        } else {
            mutableMeta = CGImageMetadataCreateMutable()
        }

        if setGPano {
            CGImageMetadataRegisterNamespaceForPrefix(mutableMeta,
                                                      "http://ns.google.com/photos/1.0/panorama/" as CFString,
                                                      "GPano" as CFString,
                                                      nil)
            CGImageMetadataSetValueWithPath(mutableMeta, nil, "GPano:ProjectionType" as CFString, "equirectangular" as CFString)
            CGImageMetadataSetValueWithPath(mutableMeta, nil, "GPano:UsePanoramaViewer" as CFString, kCFBooleanTrue)
            CGImageMetadataSetValueWithPath(mutableMeta, nil, "GPano:FullPanoWidthPixels" as CFString, NSNumber(value: width))
            CGImageMetadataSetValueWithPath(mutableMeta, nil, "GPano:FullPanoHeightPixels" as CFString, NSNumber(value: height))
            CGImageMetadataSetValueWithPath(mutableMeta, nil, "GPano:CroppedAreaImageWidthPixels" as CFString, NSNumber(value: width))
            CGImageMetadataSetValueWithPath(mutableMeta, nil, "GPano:CroppedAreaImageHeightPixels" as CFString, NSNumber(value: height))
            CGImageMetadataSetValueWithPath(mutableMeta, nil, "GPano:CroppedAreaLeftPixels" as CFString, NSNumber(value: 0))
            CGImageMetadataSetValueWithPath(mutableMeta, nil, "GPano:CroppedAreaTopPixels" as CFString, NSNumber(value: 0))
        }
        return mutableMeta
    }

    func saveBuffer(_ outBuffer: MTLBuffer,
                    width: Int,
                    height: Int,
                    to url: URL,
                    is16Bit: Bool,
                    colorSpace: CGColorSpace,
                    properties: [CFString: Any],
                    xmpMetadata: CGImageMetadata?,
                    setGPano: Bool) throws {
        let bytesPerComponent = is16Bit ? 2 : 1
        let bytesPerPixel = 4 * bytesPerComponent
        let bytesPerRow = width * bytesPerPixel
        let totalBytes = height * bytesPerRow

        let retainedBuf = Unmanaged.passRetained(outBuffer as AnyObject)
        guard let provider = CGDataProvider(
            dataInfo: retainedBuf.toOpaque(),
            data: outBuffer.contents(),
            size: totalBytes,
            releaseData: { info, _, _ in
                if let info = info {
                    Unmanaged<AnyObject>.fromOpaque(info).release()
                }
            }
        ) else {
            retainedBuf.release()
            throw NSError(domain: "PanoEngine", code: 4, userInfo: [NSLocalizedDescriptionKey: "CGDataProvider error"])
        }

        let bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue | (is16Bit ? CGBitmapInfo.byteOrder16Little.rawValue : 0))
        guard let cgImage = CGImage(width: width,
                                    height: height,
                                    bitsPerComponent: is16Bit ? 16 : 8,
                                    bitsPerPixel: is16Bit ? 64 : 32,
                                    bytesPerRow: bytesPerRow,
                                    space: colorSpace,
                                    bitmapInfo: bitmapInfo,
                                    provider: provider,
                                    decode: nil,
                                    shouldInterpolate: false,
                                    intent: .defaultIntent) else {
            throw NSError(domain: "PanoEngine", code: 5, userInfo: [NSLocalizedDescriptionKey: "CGImage output error"])
        }

        guard let dest = CGImageDestinationCreateWithURL(url as CFURL, "public.tiff" as CFString, 1, nil) else {
            throw NSError(domain: "PanoEngine", code: 6, userInfo: [NSLocalizedDescriptionKey: "Cannot write TIFF: \(url.lastPathComponent)"])
        }

        let outProps = buildOutputProperties(from: properties, width: width, height: height)
        let outMeta = buildOutputMetadata(from: xmpMetadata, width: width, height: height, setGPano: setGPano)

        CGImageDestinationAddImageAndMetadata(dest, cgImage, outMeta, outProps as CFDictionary)

        guard CGImageDestinationFinalize(dest) else {
            throw NSError(domain: "PanoEngine", code: 7, userInfo: [NSLocalizedDescriptionKey: "TIFF finalize failed: \(url.lastPathComponent)"])
        }
    }

    func processEquiToCube(sourceURL: URL, onProgress: (Double) -> Void) throws {
        onProgress(2.0)
        let loaded = try loadBuffer(from: sourceURL)
        onProgress(12.0)

        guard loaded.width == loaded.height * 2 else {
            throw NSError(domain: "PanoEngine", code: 10, userInfo: [
                NSLocalizedDescriptionKey: "Invalid aspect ratio (\(loaded.width)x\(loaded.height)), expected 2:1"
            ])
        }

        let faceSize = Int(round(Double(loaded.width) / Double.pi))
        let baseName = sourceURL.deletingPathExtension().lastPathComponent
        let dir = sourceURL.deletingLastPathComponent()

        let bytesPerComponent = loaded.is16Bit ? 2 : 1
        let faceBytes = faceSize * faceSize * 4 * bytesPerComponent
        guard let outBuf = device.makeBuffer(length: faceBytes, options: .storageModeShared) else {
            throw NSError(domain: "PanoEngine", code: 11, userInfo: [NSLocalizedDescriptionKey: "GPU/RAM buffer allocation failed"])
        }

        let tgSize = MTLSize(width: 16, height: 16, depth: 1)
        let stripsPerFace = 8
        let bandHeight = max(1, (faceSize + stripsPerFace - 1) / stripsPerFace)
        let faceBudget = 88.0 / 6.0

        for idx in 0..<6 {
            let faceBasePct = 12.0 + Double(idx) * faceBudget
            let suffix = CubeNamingScheme.exportScheme.tokens[idx]

            var yOff = 0
            while yOff < faceSize {
                let currentH = min(bandHeight, faceSize - yOff)
                var params = ShaderParams(
                    srcWidth: Int32(loaded.width),
                    srcHeight: Int32(loaded.height),
                    dstWidth: Int32(faceSize),
                    dstHeight: Int32(faceSize),
                    faceIndex: Int32(idx),
                    yOffset: Int32(yOff),
                    is16Bit: loaded.is16Bit ? 1 : 0
                )

                guard let cmdBuf = commandQueue.makeCommandBuffer(),
                      let encoder = cmdBuf.makeComputeCommandEncoder() else {
                    throw NSError(domain: "PanoEngine", code: 12, userInfo: [NSLocalizedDescriptionKey: "Metal command queue error"])
                }

                encoder.setComputePipelineState(equiToCubePipeline)
                encoder.setBuffer(loaded.buffer, offset: 0, index: 0)
                encoder.setBuffer(outBuf, offset: 0, index: 1)
                encoder.setBytes(&params, length: MemoryLayout<ShaderParams>.stride, index: 2)
                encoder.dispatchThreads(MTLSize(width: faceSize, height: currentH, depth: 1), threadsPerThreadgroup: tgSize)
                encoder.endEncoding()

                cmdBuf.commit()
                cmdBuf.waitUntilCompleted()

                yOff += currentH
                let gpuRatio = Double(yOff) / Double(faceSize)
                onProgress(faceBasePct + gpuRatio * (faceBudget * 0.6))
            }

            let outURL = dir.appendingPathComponent("\(baseName)\(suffix).tif")
            try saveBuffer(outBuf,
                           width: faceSize,
                           height: faceSize,
                           to: outURL,
                           is16Bit: loaded.is16Bit,
                           colorSpace: loaded.colorSpace,
                           properties: loaded.properties,
                           xmpMetadata: loaded.xmpMetadata,
                           setGPano: false)

            onProgress(faceBasePct + faceBudget)
        }
    }

    func processCubeToEqui(directory: URL, baseName: String, scheme: CubeNamingScheme, onProgress: (Double) -> Void) throws {
        onProgress(2.0)
        let fm = FileManager.default
        let dirItems = try fm.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles])
        let allowedExts = Set(["tif", "tiff", "png", "jpg", "jpeg"])

        var faceURLs: [URL] = []
        var missingTokens: [String] = []

        for idx in 0..<6 {
            let expectedStem = scheme.fileStem(for: baseName, faceIndex: idx).lowercased()
            let matches = dirItems.filter { url in
                let ext = url.pathExtension.lowercased()
                let stem = url.deletingPathExtension().lastPathComponent.lowercased()
                return allowedExts.contains(ext) && stem == expectedStem
            }
            if let preferred = matches.first(where: { ["tif", "tiff"].contains($0.pathExtension.lowercased()) }) ?? matches.first {
                faceURLs.append(preferred)
            } else {
                missingTokens.append(scheme.tokens[idx])
            }
        }

        if !missingTokens.isEmpty {
            throw NSError(domain: "PanoEngine", code: 20, userInfo: [
                NSLocalizedDescriptionKey: "Missing faces: \(missingTokens.joined(separator: ", "))"
            ])
        }

        var any16Bit = false
        for url in faceURLs {
            if let src = CGImageSourceCreateWithURL(url as CFURL, nil),
               let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any],
               let depth = props[kCGImagePropertyDepth] as? Int, depth > 8 {
                any16Bit = true
                break
            }
        }

        var loadedFaces: [LoadedImageBuffer] = []
        for (idx, url) in faceURLs.enumerated() {
            loadedFaces.append(try loadBuffer(from: url, forceIs16Bit: any16Bit))
            onProgress(2.0 + Double(idx + 1) * 4.0)
        }

        let faceSize = loadedFaces[0].width
        for (idx, face) in loadedFaces.enumerated() {
            guard face.width == face.height else {
                throw NSError(domain: "PanoEngine", code: 21, userInfo: [
                    NSLocalizedDescriptionKey: "Face \(scheme.tokens[idx]) is not square (\(face.width)x\(face.height))"
                ])
            }
            guard face.width == faceSize else {
                throw NSError(domain: "PanoEngine", code: 22, userInfo: [
                    NSLocalizedDescriptionKey: "Mismatched face dimensions (\(face.width) vs \(faceSize))"
                ])
            }
        }

        let is16Bit = any16Bit
        let rawW = Int(round(Double(faceSize) * Double.pi))
        let outW = (rawW % 2 == 0) ? rawW : rawW + 1
        let outH = outW / 2

        let bytesPerComponent = is16Bit ? 2 : 1
        let outBytes = outW * outH * 4 * bytesPerComponent
        guard let outBuf = device.makeBuffer(length: outBytes, options: .storageModeShared) else {
            throw NSError(domain: "PanoEngine", code: 23, userInfo: [NSLocalizedDescriptionKey: "GPU/RAM buffer allocation failed"])
        }

        let tgSize = MTLSize(width: 16, height: 16, depth: 1)
        let totalStrips = 32
        let bandHeight = max(1, (outH + totalStrips - 1) / totalStrips)

        var yOff = 0
        while yOff < outH {
            let currentH = min(bandHeight, outH - yOff)
            var params = ShaderParams(
                srcWidth: Int32(faceSize),
                srcHeight: Int32(faceSize),
                dstWidth: Int32(outW),
                dstHeight: Int32(outH),
                faceIndex: 0,
                yOffset: Int32(yOff),
                is16Bit: is16Bit ? 1 : 0
            )

            guard let cmdBuf = commandQueue.makeCommandBuffer(),
                  let encoder = cmdBuf.makeComputeCommandEncoder() else {
                throw NSError(domain: "PanoEngine", code: 24, userInfo: [NSLocalizedDescriptionKey: "Metal command queue error"])
            }

            encoder.setComputePipelineState(cubeToEquiPipeline)
            for i in 0..<6 {
                encoder.setBuffer(loadedFaces[i].buffer, offset: 0, index: i)
            }
            encoder.setBuffer(outBuf, offset: 0, index: 6)
            encoder.setBytes(&params, length: MemoryLayout<ShaderParams>.stride, index: 7)
            encoder.dispatchThreads(MTLSize(width: outW, height: currentH, depth: 1), threadsPerThreadgroup: tgSize)
            encoder.endEncoding()

            cmdBuf.commit()
            cmdBuf.waitUntilCompleted()

            yOff += currentH
            let gpuRatio = Double(yOff) / Double(outH)
            onProgress(26.0 + gpuRatio * 52.0)
        }

        let safeBase = baseName.isEmpty ? "panorama" : baseName
        var outURL = directory.appendingPathComponent("\(safeBase).tif")
        if fm.fileExists(atPath: outURL.path) {
            outURL = directory.appendingPathComponent("\(safeBase)_equi.tif")
        }

        let metaSource = loadedFaces.first(where: {
            $0.properties[kCGImagePropertyExifDictionary] != nil || $0.properties[kCGImagePropertyGPSDictionary] != nil
        }) ?? loadedFaces.first(where: { $0.xmpMetadata != nil }) ?? loadedFaces[0]

        try saveBuffer(outBuf,
                       width: outW,
                       height: outH,
                       to: outURL,
                       is16Bit: is16Bit,
                       colorSpace: loadedFaces[0].colorSpace,
                       properties: metaSource.properties,
                       xmpMetadata: metaSource.xmpMetadata,
                       setGPano: true)

        onProgress(100.0)
    }
}

// MARK: - Modern Dark Matte Droplet View
final class CubeConverterView: NSView {
    var onFilesDropped: (([URL]) -> Void)?
    var onClickedToBrowse: (() -> Void)?
    var onClickedToDismissErrors: (() -> Void)?
    var onAllAnimationsCompleted: (() -> Void)?

    private var isHighlighted = false {
        didSet { needsDisplay = true }
    }

    private var isSelectButtonHovered = false {
        didSet { needsDisplay = true }
    }

    private var isFooterLinkHovered = false {
        didSet { needsDisplay = true }
    }

    var customStatusBanner: String? {
        didSet { needsDisplay = true }
    }

    var targetOverallPct: Double = 0.0
    var displayedOverallPct: Double = 0.0
    var recalculatingDownward: Bool = false
    var isQueueFinished: Bool = false
    var waitingForErrorDismiss: Bool = false

    private var accumulatedElapsed: TimeInterval = 0.0
    private var activeSegmentStart: Date?

    var rows: [JobRowItem] = [] {
        didSet { needsDisplay = true }
    }

    // Exact 5-card viewport geometry: 38px card height + 6px gap = 44px pitch -> 5 * 44 = 220px
    private var currentScrollOffset: CGFloat = 0.0
    private var targetScrollOffset: CGFloat = 0.0
    private var userScrolledManually: Bool = false
    private let cardHeight: CGFloat = 38.0
    private let cardGap: CGFloat = 6.0
    private var rowPitch: CGFloat { return cardHeight + cardGap }
    private let visibleRowSlots: Int = 5
    private let footerHeight: CGFloat = 32.0
    private let outerMargin: CGFloat = 18.0

    private var smoothTimer: Timer?
    private var transitionProgress: CGFloat = 0.0
    private var transitionTimer: Timer?
    private var targetTransition: CGFloat = 0.0
    private var trackingArea: NSTrackingArea?

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        registerForDraggedTypes([.fileURL])
    }

    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    override func updateTrackingAreas() {
        super.updateTrackingAreas()
        if let existing = trackingArea {
            removeTrackingArea(existing)
        }
        let area = NSTrackingArea(
            rect: bounds,
            options: [.mouseMoved, .activeInKeyWindow, .inVisibleRect],
            owner: self,
            userInfo: nil
        )
        addTrackingArea(area)
        trackingArea = area
    }

    override func resetCursorRects() {
        super.resetCursorRects()
        if transitionProgress < 0.2 {
            addCursorRect(footerLinkRect(), cursor: .pointingHand)
        }
    }

    override func mouseMoved(with event: NSEvent) {
        let pt = convert(event.locationInWindow, from: nil)
        let isIdle = (transitionProgress < 0.2)
        let btnHovered = isIdle && selectButtonRect().contains(pt)
        if btnHovered != isSelectButtonHovered {
            isSelectButtonHovered = btnHovered
        }
        let linkHovered = isIdle && footerLinkRect().contains(pt)
        if linkHovered != isFooterLinkHovered {
            isFooterLinkHovered = linkHovered
        }
    }

    private func selectButtonRect() -> NSRect {
        return NSRect(x: bounds.midX - 62, y: 116, width: 124, height: 34)
    }

    private func footerLinkRect() -> NSRect {
        let font = NSFont.monospacedDigitSystemFont(ofSize: 12.0, weight: .regular)
        let textWidth = ("foto360.pl" as NSString).size(withAttributes: [.font: font]).width
        let hitW = ceil(textWidth) + 8.0
        return NSRect(x: bounds.width - outerMargin - hitW + 4.0, y: 2.0, width: hitW, height: footerHeight - 3.0)
    }

    private func listViewportMetrics() -> (listTopY: CGFloat, listBottomY: CGFloat, viewportHeight: CGFloat, maxScroll: CGFloat) {
        let viewportHeight = CGFloat(visibleRowSlots) * rowPitch // 220.0 pt exact
        let listBottomY: CGFloat = footerHeight + 6.0             // 38.0 pt
        let listTopY = listBottomY + viewportHeight               // 258.0 pt
        let totalContent = CGFloat(rows.count) * rowPitch
        let maxScroll = max(0.0, totalContent - viewportHeight)
        return (listTopY, listBottomY, viewportHeight, maxScroll)
    }

    func focusOnRow(_ rowIndex: Int) {
        guard !userScrolledManually else { return }
        let metrics = listViewportMetrics()
        let desiredTopRow = max(0, rowIndex - 1)
        let snappedOffset = CGFloat(desiredTopRow) * rowPitch
        targetScrollOffset = max(0.0, min(metrics.maxScroll, snappedOffset))
    }

    func resetScrollState() {
        currentScrollOffset = 0.0
        targetScrollOffset = 0.0
        userScrolledManually = false
    }

    func updateRecalculatedOverallTarget(_ newTarget: Double) {
        targetOverallPct = newTarget
        if displayedOverallPct > newTarget {
            recalculatingDownward = true
        } else {
            recalculatingDownward = false
        }
        needsDisplay = true
    }

    func startSmoothProgress(resetTimer: Bool) {
        isQueueFinished = false
        waitingForErrorDismiss = false
        customStatusBanner = nil
        if resetTimer {
            accumulatedElapsed = 0.0
            recalculatingDownward = false
            resetScrollState()
        }
        if activeSegmentStart == nil {
            activeSegmentStart = Date()
        }
        if smoothTimer == nil {
            smoothTimer = Timer.scheduledTimer(withTimeInterval: 1.0 / 60.0, repeats: true) { [weak self] _ in
                self?.tickSmoothProgress()
            }
        }
    }

    private func freezeElapsedClock() {
        if let start = activeSegmentStart {
            accumulatedElapsed += max(0.0, Date().timeIntervalSince(start))
            activeSegmentStart = nil
        }
    }

    private func formattedElapsedText() -> String {
        let currentSegment = activeSegmentStart.map { max(0.0, Date().timeIntervalSince($0)) } ?? 0.0
        let seconds = accumulatedElapsed + currentSegment

        let totalTenths = Int(floor(seconds * 10.0))
        let tenths = totalTenths % 10
        let totalSecs = totalTenths / 10
        let secs = totalSecs % 60
        let mins = (totalSecs / 60) % 60
        let hours = totalSecs / 3600

        if hours > 0 {
            return String(format: "Processing time: %02d:%02d:%02d.%d", hours, mins, secs, tenths)
        } else {
            return String(format: "Processing time: %02d:%02d.%d", mins, secs, tenths)
        }
    }

    private func tickSmoothProgress() {
        var needsRedraw = false

        if activeSegmentStart != nil {
            needsRedraw = true
        }

        let metrics = listViewportMetrics()
        targetScrollOffset = max(0.0, min(metrics.maxScroll, targetScrollOffset))
        if abs(targetScrollOffset - currentScrollOffset) > 0.25 {
            currentScrollOffset += (targetScrollOffset - currentScrollOffset) * 0.22
            needsRedraw = true
        } else if currentScrollOffset != targetScrollOffset {
            currentScrollOffset = targetScrollOffset
            needsRedraw = true
        }

        if recalculatingDownward {
            if displayedOverallPct > targetOverallPct {
                let diff = displayedOverallPct - targetOverallPct
                let step = max(1.0, diff * 0.30)
                displayedOverallPct = max(targetOverallPct, displayedOverallPct - step)
                needsRedraw = true
            } else {
                recalculatingDownward = false
            }
        } else if displayedOverallPct < targetOverallPct {
            let diff = targetOverallPct - displayedOverallPct
            let step = isQueueFinished ? max(0.8, diff * 0.35) : max(0.25, diff * 0.25)
            displayedOverallPct = min(targetOverallPct, displayedOverallPct + step)
            needsRedraw = true
        }

        for i in 0..<rows.count {
            if rows[i].isError || rows[i].isCancelled { continue }
            let t = rows[i].targetPct
            let d = rows[i].displayedPct
            if d < t {
                let diff = t - d
                let step = (t >= 100.0) ? max(0.9, diff * 0.36) : max(0.35, diff * 0.26)
                rows[i].displayedPct = min(t, d + step)
                needsRedraw = true
            } else if t > 0 && t < 98.0 && d < min(98.0, t + 6.0) {
                rows[i].displayedPct = min(98.0, d + 0.12)
                needsRedraw = true
            }
        }

        if isQueueFinished && !recalculatingDownward && displayedOverallPct >= 99.7 {
            displayedOverallPct = 100.0
            for i in 0..<rows.count where (!rows[i].isError && !rows[i].isCancelled) {
                rows[i].displayedPct = 100.0
            }
            freezeElapsedClock()
            smoothTimer?.invalidate()
            smoothTimer = nil
            needsDisplay = true
            onAllAnimationsCompleted?()
            return
        }

        if needsRedraw {
            needsDisplay = true
        }
    }

    func animateToActive() {
        startTransition(to: 1.0, clearWhenDone: false)
    }

    func animateBackToIdle() {
        waitingForErrorDismiss = false
        freezeElapsedClock()
        startTransition(to: 0.0, clearWhenDone: true)
    }

    private func startTransition(to target: CGFloat, clearWhenDone: Bool) {
        transitionTimer?.invalidate()
        targetTransition = target
        let step: CGFloat = 1.0 / 27.0
        transitionTimer = Timer.scheduledTimer(withTimeInterval: 1.0 / 60.0, repeats: true) { [weak self] timer in
            guard let self = self else {
                timer.invalidate()
                return
            }
            if self.targetTransition > self.transitionProgress {
                self.transitionProgress = min(1.0, self.transitionProgress + step)
            } else {
                self.transitionProgress = max(0.0, self.transitionProgress - step)
            }
            self.needsDisplay = true

            if abs(self.transitionProgress - self.targetTransition) < 0.001 {
                self.transitionProgress = self.targetTransition
                timer.invalidate()
                self.transitionTimer = nil
                if clearWhenDone {
                    self.rows = []
                    self.customStatusBanner = nil
                    self.targetOverallPct = 0.0
                    self.displayedOverallPct = 0.0
                    self.recalculatingDownward = false
                    self.isQueueFinished = false
                    self.accumulatedElapsed = 0.0
                    self.activeSegmentStart = nil
                    self.isFooterLinkHovered = false
                    self.resetScrollState()
                }
                self.window?.invalidateCursorRects(for: self)
                self.needsDisplay = true
            }
        }
    }

    override func scrollWheel(with event: NSEvent) {
        guard !rows.isEmpty else { return }
        let metrics = listViewportMetrics()
        guard metrics.maxScroll > 0 else { return }

        userScrolledManually = true
        let multiplier: CGFloat = event.hasPreciseScrollingDeltas ? 1.0 : 14.0
        targetScrollOffset = max(0.0, min(metrics.maxScroll, targetScrollOffset - event.scrollingDeltaY * multiplier))
        currentScrollOffset = targetScrollOffset
        needsDisplay = true
    }

    override func mouseDown(with event: NSEvent) {
        let pt = convert(event.locationInWindow, from: nil)
        if transitionProgress < 0.2 && footerLinkRect().contains(pt) {
            if let url = URL(string: "https://foto360.pl") {
                NSWorkspace.shared.open(url)
            }
            return
        }
        if waitingForErrorDismiss {
            onClickedToDismissErrors?()
            return
        }
        if transitionProgress < 0.2 && selectButtonRect().contains(pt) {
            onClickedToBrowse?()
            return
        }
        if event.clickCount == 2 {
            onClickedToBrowse?()
        }
    }

    override func draggingEntered(_ sender: NSDraggingInfo) -> NSDragOperation {
        isHighlighted = true
        return .copy
    }

    override func draggingExited(_ sender: NSDraggingInfo?) {
        isHighlighted = false
    }

    override func performDragOperation(_ sender: NSDraggingInfo) -> Bool {
        isHighlighted = false
        guard let urls = sender.draggingPasteboard.readObjects(
            forClasses: [NSURL.self],
            options: [.urlReadingFileURLsOnly: true]
        ) as? [URL], !urls.isEmpty else {
            return false
        }
        onFilesDropped?(urls)
        return true
    }

    private func drawPanoramaToCubeIllustration(in rect: NSRect) {
        guard let ctx = NSGraphicsContext.current?.cgContext else { return }
        ctx.saveGState()

        let w = rect.width
        let h = rect.height
        let ox = rect.minX
        let oy = rect.minY

        func pt(_ nx: CGFloat, _ ny: CGFloat) -> CGPoint {
            return CGPoint(x: ox + nx * w, y: oy + ny * h)
        }

        let strokeW = max(1.8, w * 0.022)
        let darkStroke = NSColor(calibratedRed: 0.06, green: 0.06, blue: 0.08, alpha: 1.0).cgColor

        ctx.saveGState()
        NSColor(calibratedWhite: 0.0, alpha: 0.40).setFill()
        NSBezierPath(ovalIn: NSRect(x: ox + 0.06 * w, y: oy + 0.05 * h, width: 0.45 * w, height: 0.08 * h)).fill()
        NSBezierPath(ovalIn: NSRect(x: ox + 0.60 * w, y: oy + 0.03 * h, width: 0.34 * w, height: 0.08 * h)).fill()
        ctx.restoreGState()

        let panoPath = CGMutablePath()
        panoPath.move(to: pt(0.04, 0.62))
        panoPath.addQuadCurve(to: pt(0.52, 0.62), control: pt(0.28, 0.54))
        panoPath.addLine(to: pt(0.52, 0.17))
        panoPath.addQuadCurve(to: pt(0.04, 0.17), control: pt(0.28, 0.10))
        panoPath.closeSubpath()

        ctx.saveGState()
        ctx.addPath(panoPath)
        ctx.clip()

        let skyColors = [
            NSColor(calibratedRed: 0.22, green: 0.67, blue: 0.99, alpha: 1.0).cgColor,
            NSColor(calibratedRed: 0.72, green: 0.90, blue: 1.00, alpha: 1.0).cgColor
        ] as CFArray
        if let skyGrad = CGGradient(colorsSpace: CGColorSpaceCreateDeviceRGB(), colors: skyColors, locations: [0.0, 1.0]) {
            ctx.drawLinearGradient(skyGrad, start: pt(0.28, 0.62), end: pt(0.28, 0.14), options: [])
        }

        let sunR = w * 0.072
        let sunCenter = pt(0.18, 0.45)
        ctx.setFillColor(NSColor(calibratedRed: 1.0, green: 0.82, blue: 0.02, alpha: 1.0).cgColor)
        ctx.fillEllipse(in: CGRect(x: sunCenter.x - sunR, y: sunCenter.y - sunR, width: sunR * 2, height: sunR * 2))

        let hill2 = CGMutablePath()
        hill2.move(to: pt(0.22, 0.10))
        hill2.addCurve(to: pt(0.38, 0.44), control1: pt(0.28, 0.22), control2: pt(0.33, 0.44))
        hill2.addCurve(to: pt(0.54, 0.20), control1: pt(0.43, 0.44), control2: pt(0.48, 0.28))
        hill2.addLine(to: pt(0.54, 0.10))
        hill2.closeSubpath()
        ctx.setFillColor(NSColor(calibratedRed: 0.15, green: 0.60, blue: 0.22, alpha: 1.0).cgColor)
        ctx.addPath(hill2)
        ctx.fillPath()

        let hill1 = CGMutablePath()
        hill1.move(to: pt(0.02, 0.22))
        hill1.addCurve(to: pt(0.20, 0.36), control1: pt(0.09, 0.26), control2: pt(0.14, 0.36))
        hill1.addCurve(to: pt(0.46, 0.12), control1: pt(0.27, 0.36), control2: pt(0.36, 0.18))
        hill1.addLine(to: pt(0.02, 0.10))
        hill1.closeSubpath()
        ctx.setFillColor(NSColor(calibratedRed: 0.25, green: 0.76, blue: 0.32, alpha: 1.0).cgColor)
        ctx.addPath(hill1)
        ctx.fillPath()

        ctx.restoreGState()

        ctx.saveGState()
        ctx.addPath(panoPath)
        ctx.setLineJoin(.round)
        ctx.setLineWidth(strokeW)
        ctx.setStrokeColor(darkStroke)
        ctx.strokePath()
        ctx.restoreGState()

        let arrowPath = CGMutablePath()
        arrowPath.move(to: pt(0.28, 0.67))
        arrowPath.addQuadCurve(to: pt(0.60, 0.81), control: pt(0.44, 0.95))
        arrowPath.addLine(to: pt(0.61, 0.88))
        arrowPath.addLine(to: pt(0.70, 0.73))
        arrowPath.addLine(to: pt(0.56, 0.66))
        arrowPath.addLine(to: pt(0.58, 0.72))
        arrowPath.addQuadCurve(to: pt(0.28, 0.67), control: pt(0.43, 0.83))
        arrowPath.closeSubpath()

        ctx.saveGState()
        ctx.addPath(arrowPath)
        ctx.setFillColor(NSColor(calibratedRed: 0.94, green: 0.95, blue: 0.97, alpha: 1.0).cgColor)
        ctx.fillPath()

        ctx.addPath(arrowPath)
        ctx.setLineJoin(.round)
        ctx.setLineWidth(strokeW * 0.88)
        ctx.setStrokeColor(darkStroke)
        ctx.strokePath()
        ctx.restoreGState()

        let pCenter = pt(0.77, 0.43)
        let pTop    = pt(0.77, 0.65)
        let pTopR   = pt(0.95, 0.54)
        let pBotR   = pt(0.95, 0.22)
        let pBot    = pt(0.77, 0.10)
        let pBotL   = pt(0.59, 0.22)
        let pTopL   = pt(0.59, 0.54)

        let cubeOuter = CGMutablePath()
        cubeOuter.move(to: pTop)
        cubeOuter.addLine(to: pTopR)
        cubeOuter.addLine(to: pBotR)
        cubeOuter.addLine(to: pBot)
        cubeOuter.addLine(to: pBotL)
        cubeOuter.addLine(to: pTopL)
        cubeOuter.closeSubpath()

        let topFace = CGMutablePath()
        topFace.move(to: pTop)
        topFace.addLine(to: pTopR)
        topFace.addLine(to: pCenter)
        topFace.addLine(to: pTopL)
        topFace.closeSubpath()

        ctx.saveGState()
        ctx.addPath(topFace)
        ctx.clip()
        let topSky = [
            NSColor(calibratedRed: 0.30, green: 0.72, blue: 1.00, alpha: 1.0).cgColor,
            NSColor(calibratedRed: 0.74, green: 0.91, blue: 1.00, alpha: 1.0).cgColor
        ] as CFArray
        if let g = CGGradient(colorsSpace: CGColorSpaceCreateDeviceRGB(), colors: topSky, locations: [0.0, 1.0]) {
            ctx.drawLinearGradient(g, start: pTop, end: pCenter, options: [])
        }
        let sunCubeCenter = pt(0.77, 0.54)
        ctx.setFillColor(NSColor(calibratedRed: 1.0, green: 0.82, blue: 0.02, alpha: 1.0).cgColor)
        ctx.fillEllipse(in: CGRect(x: sunCubeCenter.x - w * 0.068, y: sunCubeCenter.y - h * 0.036, width: w * 0.136, height: h * 0.072))
        ctx.restoreGState()

        let leftFace = CGMutablePath()
        leftFace.move(to: pTopL)
        leftFace.addLine(to: pCenter)
        leftFace.addLine(to: pBot)
        leftFace.addLine(to: pBotL)
        leftFace.closeSubpath()

        ctx.saveGState()
        ctx.addPath(leftFace)
        ctx.clip()
        if let g = CGGradient(colorsSpace: CGColorSpaceCreateDeviceRGB(), colors: skyColors, locations: [0.0, 1.0]) {
            ctx.drawLinearGradient(g, start: pTopL, end: pBotL, options: [])
        }
        let leftHill = CGMutablePath()
        leftHill.move(to: pt(0.58, 0.25))
        leftHill.addQuadCurve(to: pt(0.78, 0.23), control: pt(0.68, 0.38))
        leftHill.addLine(to: pt(0.78, 0.09))
        leftHill.addLine(to: pt(0.58, 0.18))
        leftHill.closeSubpath()
        ctx.setFillColor(NSColor(calibratedRed: 0.24, green: 0.75, blue: 0.31, alpha: 1.0).cgColor)
        ctx.addPath(leftHill)
        ctx.fillPath()
        ctx.restoreGState()

        let rightFace = CGMutablePath()
        rightFace.move(to: pCenter)
        rightFace.addLine(to: pTopR)
        rightFace.addLine(to: pBotR)
        rightFace.addLine(to: pBot)
        rightFace.closeSubpath()

        ctx.saveGState()
        ctx.addPath(rightFace)
        ctx.clip()
        let rightSky = [
            NSColor(calibratedRed: 0.20, green: 0.61, blue: 0.93, alpha: 1.0).cgColor,
            NSColor(calibratedRed: 0.64, green: 0.85, blue: 0.97, alpha: 1.0).cgColor
        ] as CFArray
        if let g = CGGradient(colorsSpace: CGColorSpaceCreateDeviceRGB(), colors: rightSky, locations: [0.0, 1.0]) {
            ctx.drawLinearGradient(g, start: pTopR, end: pBotR, options: [])
        }
        let rightHill = CGMutablePath()
        rightHill.move(to: pt(0.76, 0.23))
        rightHill.addQuadCurve(to: pt(0.96, 0.27), control: pt(0.87, 0.42))
        rightHill.addLine(to: pt(0.96, 0.18))
        rightHill.addLine(to: pt(0.76, 0.09))
        rightHill.closeSubpath()
        ctx.setFillColor(NSColor(calibratedRed: 0.18, green: 0.66, blue: 0.25, alpha: 1.0).cgColor)
        ctx.addPath(rightHill)
        ctx.fillPath()
        ctx.restoreGState()

        ctx.saveGState()
        ctx.addPath(cubeOuter)
        ctx.move(to: pCenter)
        ctx.addLine(to: pTopL)
        ctx.move(to: pCenter)
        ctx.addLine(to: pTopR)
        ctx.move(to: pCenter)
        ctx.addLine(to: pBot)
        ctx.setLineJoin(.round)
        ctx.setLineCap(.round)
        ctx.setLineWidth(strokeW)
        ctx.setStrokeColor(darkStroke)
        ctx.strokePath()
        ctx.restoreGState()

        ctx.restoreGState()
    }

    private func drawCircularProgressRing(center: NSPoint, radius: CGFloat, progress: Double, isError: Bool, isCancelled: Bool, alpha: CGFloat) {
        guard let ctx = NSGraphicsContext.current?.cgContext else { return }
        ctx.saveGState()

        let lineW: CGFloat = 2.0
        ctx.setLineWidth(lineW)
        let ringRect = CGRect(x: center.x - radius, y: center.y - radius, width: radius * 2.0, height: radius * 2.0)

        if isError {
            ctx.setStrokeColor(NSColor(calibratedRed: 0.96, green: 0.42, blue: 0.42, alpha: alpha).cgColor)
            ctx.strokeEllipse(in: ringRect)
        } else {
            let clamped = CGFloat(max(0.0, min(1.0, progress / 100.0)))
            if clamped >= 0.999 && !isCancelled {
                ctx.setStrokeColor(NSColor(calibratedRed: 0.32, green: 0.82, blue: 0.54, alpha: alpha).cgColor)
                ctx.strokeEllipse(in: ringRect)
            } else {
                ctx.setStrokeColor(NSColor(calibratedWhite: 1.0, alpha: 0.14 * alpha).cgColor)
                ctx.strokeEllipse(in: ringRect)

                if clamped > 0.001 {
                    let arcColor = isCancelled
                        ? NSColor(calibratedRed: 0.95, green: 0.72, blue: 0.32, alpha: alpha).cgColor
                        : NSColor(calibratedRed: 0.38, green: 0.56, blue: 0.98, alpha: alpha).cgColor
                    ctx.setStrokeColor(arcColor)
                    ctx.setLineCap(.round)
                    let start = CGFloat.pi / 2.0
                    let end = start - clamped * CGFloat.pi * 2.0
                    ctx.addArc(center: center, radius: radius, startAngle: start, endAngle: end, clockwise: true)
                    ctx.strokePath()
                }
            }
        }

        ctx.restoreGState()
    }

    override func draw(_ dirtyRect: NSRect) {
        super.draw(dirtyRect)

        // Deep matte dark slate background
        NSColor(calibratedRed: 0.095, green: 0.095, blue: 0.110, alpha: 1.0).setFill()
        bounds.fill()

        let t = transitionProgress
        let eased = t * t * (3.0 - 2.0 * t)

        // Window height 514px, footerHeight = 32.0 (1px higher than 31.0)
        // listTopY = 258.0 -> activeDropRect minY = 268.0 (10px gap above cards)
        let idleDropRect = NSRect(
            x: outerMargin,
            y: footerHeight + outerMargin,
            width: bounds.width - outerMargin * 2.0,
            height: bounds.height - footerHeight - outerMargin * 2.0
        )
        let activeDropRect = NSRect(
            x: outerMargin,
            y: 268.0,
            width: bounds.width - outerMargin * 2.0,
            height: bounds.height - 268.0 - outerMargin
        )
        let dropRect = NSRect(
            x: idleDropRect.origin.x + (activeDropRect.origin.x - idleDropRect.origin.x) * eased,
            y: idleDropRect.origin.y + (activeDropRect.origin.y - idleDropRect.origin.y) * eased,
            width: idleDropRect.width + (activeDropRect.width - idleDropRect.width) * eased,
            height: idleDropRect.height + (activeDropRect.height - idleDropRect.height) * eased
        )

        let cardPath = NSBezierPath(roundedRect: dropRect, xRadius: 14, yRadius: 14)

        let fillColor = isHighlighted
            ? NSColor(calibratedRed: 0.14, green: 0.15, blue: 0.22, alpha: 1.0)
            : NSColor(calibratedRed: 0.122, green: 0.122, blue: 0.142, alpha: 1.0)
        fillColor.setFill()
        cardPath.fill()

        if let ctx = NSGraphicsContext.current?.cgContext {
            ctx.saveGState()
            cardPath.addClip()

            ctx.setStrokeColor(NSColor(calibratedWhite: 1.0, alpha: 0.025).cgColor)
            ctx.setLineWidth(1.0)
            let step: CGFloat = 11.0
            var startX = dropRect.minX - dropRect.height
            while startX < dropRect.maxX {
                ctx.move(to: CGPoint(x: startX, y: dropRect.minY))
                ctx.addLine(to: CGPoint(x: startX + dropRect.height, y: dropRect.maxY))
                startX += step
            }
            ctx.strokePath()

            let glowAlpha: CGFloat = isHighlighted ? 0.28 : 0.08
            let glowColors = [
                NSColor(calibratedRed: 0.34, green: 0.42, blue: 0.96, alpha: glowAlpha).cgColor,
                NSColor(calibratedRed: 0.34, green: 0.42, blue: 0.96, alpha: 0.0).cgColor
            ] as CFArray
            if let glowGrad = CGGradient(colorsSpace: CGColorSpaceCreateDeviceRGB(), colors: glowColors, locations: [0.0, 1.0]) {
                ctx.drawLinearGradient(
                    glowGrad,
                    start: CGPoint(x: dropRect.midX, y: dropRect.minY),
                    end: CGPoint(x: dropRect.midX, y: dropRect.minY + dropRect.height * 0.45),
                    options: []
                )
            }
            ctx.restoreGState()
        }

        cardPath.lineWidth = isHighlighted ? 1.8 : 1.2
        let dashPattern: [CGFloat] = [6.0, 5.0]
        cardPath.setLineDash(dashPattern, count: 2, phase: 0)
        let strokeColor = isHighlighted
            ? NSColor(calibratedRed: 0.42, green: 0.52, blue: 1.0, alpha: 0.95)
            : NSColor(calibratedWhite: 1.0, alpha: 0.16)
        strokeColor.setStroke()
        cardPath.stroke()

        // Active logo width flush with "SPHERE to CUBE" headline width
        let activeHeadlineFont = NSFont.systemFont(ofSize: 16.0, weight: .semibold)
        let measuredHeadlineW = ceil(("SPHERE to CUBE" as NSString).size(withAttributes: [.font: activeHeadlineFont]).width)
        let activeIllusW: CGFloat = max(124.0, measuredHeadlineW)
        let activeIllusH: CGFloat = round(activeIllusW * (110.0 / 185.0))

        let illusW: CGFloat = 185.0 + (activeIllusW - 185.0) * eased
        let illusH: CGFloat = 110.0 + (activeIllusH - 110.0) * eased
        let illusBottomY: CGFloat = 309.0 + (410.0 - 309.0) * eased
        let illusRect = NSRect(
            x: dropRect.midX - illusW * 0.5,
            y: illusBottomY,
            width: illusW,
            height: illusH
        )
        drawPanoramaToCubeIllustration(in: illusRect)

        let paraCenter = NSMutableParagraphStyle()
        paraCenter.alignment = .center

        let paraLeft = NSMutableParagraphStyle()
        paraLeft.alignment = .left
        paraLeft.lineBreakMode = .byTruncatingMiddle

        let paraRight = NSMutableParagraphStyle()
        paraRight.alignment = .right

        let headlineSize: CGFloat = 18.5 + (16.0 - 18.5) * eased
        let headlineAttrs: [NSAttributedString.Key: Any] = [
            .font: NSFont.systemFont(ofSize: headlineSize, weight: .semibold),
            .foregroundColor: NSColor(calibratedWhite: 0.96, alpha: 1.0),
            .paragraphStyle: paraCenter
        ]

        let subSize: CGFloat = 14.0 + (13.0 - 14.0) * eased
        let subAttrs: [NSAttributedString.Key: Any] = [
            .font: NSFont.systemFont(ofSize: subSize, weight: .regular),
            .foregroundColor: NSColor(calibratedRed: 0.62, green: 0.62, blue: 0.68, alpha: 1.0),
            .paragraphStyle: paraCenter
        ]

        let h1Y: CGFloat = 231.0 + (356.0 - 231.0) * eased
        let h1H: CGFloat = 50.0 + (40.0 - 50.0) * eased
        let h1 = "SPHERE to CUBE\nCUBE to SPHERE" as NSString
        h1.draw(in: NSRect(x: dropRect.minX + 14, y: h1Y, width: dropRect.width - 28, height: h1H), withAttributes: headlineAttrs)

        let h2Y: CGFloat = 175.0 + (326.0 - 175.0) * eased
        let h2H: CGFloat = 44.0 + (22.0 - 44.0) * eased
        let h2Text = (eased > 0.5)
            ? "Drop spherical or cubical images here to convert"
            : "Drop spherical or cubical images here\nto convert them to each other"
        (h2Text as NSString).draw(in: NSRect(x: dropRect.minX + 14, y: h2Y, width: dropRect.width - 28, height: h2H), withAttributes: subAttrs)

        // "Select files" pill button in idle state
        let idleAlpha = max(0.0, 1.0 - eased * 2.2)
        if idleAlpha > 0.01 {
            let btnRect = selectButtonRect()
            let btnPath = NSBezierPath(roundedRect: btnRect, xRadius: 7, yRadius: 7)
            let btnFill = isSelectButtonHovered
                ? NSColor(calibratedRed: 0.22, green: 0.22, blue: 0.26, alpha: idleAlpha)
                : NSColor(calibratedRed: 0.17, green: 0.17, blue: 0.20, alpha: idleAlpha)
            btnFill.setFill()
            btnPath.fill()

            NSColor(calibratedWhite: 1.0, alpha: 0.14 * idleAlpha).setStroke()
            btnPath.lineWidth = 1.0
            btnPath.stroke()

            let btnAttrs: [NSAttributedString.Key: Any] = [
                .font: NSFont.systemFont(ofSize: 13.0, weight: .medium),
                .foregroundColor: NSColor(calibratedWhite: 0.90, alpha: idleAlpha),
                .paragraphStyle: paraCenter
            ]
            ("Select files" as NSString).draw(
                in: NSRect(x: btnRect.minX, y: btnRect.minY + 8, width: btnRect.width, height: 19),
                withAttributes: btnAttrs
            )
        }

        let alpha = eased
        if !rows.isEmpty && alpha > 0.01 {
            // Overall Processing Status Pill inside bottom of compact dropzone card
            let statusPillRect = NSRect(x: dropRect.midX - 124, y: dropRect.minY + 15, width: 248, height: 26)
            let statusPillPath = NSBezierPath(roundedRect: statusPillRect, xRadius: 13, yRadius: 13)
            NSColor(calibratedRed: 0.16, green: 0.16, blue: 0.19, alpha: alpha).setFill()
            statusPillPath.fill()
            NSColor(calibratedWhite: 1.0, alpha: 0.10 * alpha).setStroke()
            statusPillPath.lineWidth = 1.0
            statusPillPath.stroke()

            let bannerText = customStatusBanner ?? "Processing: \(Int(round(displayedOverallPct)))%"
            let bannerColor = waitingForErrorDismiss
                ? NSColor(calibratedRed: 0.98, green: 0.52, blue: 0.48, alpha: alpha)
                : NSColor(calibratedWhite: 0.92, alpha: alpha)
            let procAttrs: [NSAttributedString.Key: Any] = [
                .font: NSFont.monospacedDigitSystemFont(ofSize: 12.5, weight: .medium),
                .foregroundColor: bannerColor,
                .paragraphStyle: paraCenter
            ]
            (bannerText as NSString).draw(
                in: NSRect(x: statusPillRect.minX + 6, y: statusPillRect.minY + 4, width: statusPillRect.width - 12, height: 18),
                withAttributes: procAttrs
            )

            // Job Cards Viewport (5 exact full-height rounded dark cards, 38px height each)
            let metrics = listViewportMetrics()
            let listTopY = metrics.listTopY
            let listBottomY = metrics.listBottomY

            NSGraphicsContext.saveGraphicsState()
            NSBezierPath(rect: NSRect(x: 0, y: listBottomY, width: bounds.width, height: metrics.viewportHeight)).addClip()

            let idxAttrs: [NSAttributedString.Key: Any] = [
                .font: NSFont.monospacedDigitSystemFont(ofSize: 12.0, weight: .regular),
                .foregroundColor: NSColor(calibratedRed: 0.55, green: 0.55, blue: 0.62, alpha: alpha),
                .paragraphStyle: paraLeft
            ]
            let fileAttrs: [NSAttributedString.Key: Any] = [
                .font: NSFont.systemFont(ofSize: 12.5, weight: .medium),
                .foregroundColor: NSColor(calibratedWhite: 0.95, alpha: alpha),
                .paragraphStyle: paraLeft
            ]

            for (i, item) in rows.enumerated() {
                let slotTop = listTopY - CGFloat(i) * rowPitch + currentScrollOffset
                let cardY = slotTop - cardHeight - (cardGap * 0.5)
                if cardY >= listTopY { continue }
                if cardY + cardHeight <= listBottomY { break }

                let itemRect = NSRect(x: outerMargin, y: cardY, width: bounds.width - outerMargin * 2.0, height: cardHeight)
                let itemPath = NSBezierPath(roundedRect: itemRect, xRadius: 8, yRadius: 8)
                NSColor(calibratedRed: 0.125, green: 0.125, blue: 0.148, alpha: alpha).setFill()
                itemPath.fill()

                let borderAlpha = (item.displayedPct > 0 && item.displayedPct < 100 && !item.isError && !item.isCancelled) ? 0.22 : 0.09
                NSColor(calibratedWhite: 1.0, alpha: borderAlpha * alpha).setStroke()
                itemPath.lineWidth = 1.0
                itemPath.stroke()

                // Row index vertically centered in 38px card
                ("\(item.index)" as NSString).draw(
                    in: NSRect(x: itemRect.minX + 10, y: cardY + 11.0, width: 24, height: 16),
                    withAttributes: idxAttrs
                )

                // Title at cardY + 19
                (item.title as NSString).draw(
                    in: NSRect(x: itemRect.minX + 34, y: cardY + 19.0, width: itemRect.width - 112, height: 16),
                    withAttributes: fileAttrs
                )

                let subColor: NSColor
                if item.isError {
                    subColor = NSColor(calibratedRed: 0.96, green: 0.42, blue: 0.42, alpha: alpha)
                } else if item.isCancelled {
                    subColor = NSColor(calibratedRed: 0.95, green: 0.72, blue: 0.32, alpha: alpha)
                } else {
                    subColor = NSColor(calibratedRed: 0.44, green: 0.64, blue: 0.98, alpha: alpha)
                }

                let currentSubAttrs: [NSAttributedString.Key: Any] = [
                    .font: NSFont.systemFont(ofSize: 11.0, weight: .regular),
                    .foregroundColor: subColor,
                    .paragraphStyle: paraLeft
                ]

                (item.subtitle as NSString).draw(
                    in: NSRect(x: itemRect.minX + 34, y: cardY + 3.0, width: itemRect.width - 112, height: 15),
                    withAttributes: currentSubAttrs
                )

                let statusColor: NSColor
                let rowStatus: String
                if item.isError {
                    statusColor = NSColor(calibratedRed: 0.96, green: 0.42, blue: 0.42, alpha: alpha)
                    rowStatus = "Error"
                } else if item.isCancelled {
                    statusColor = NSColor(calibratedRed: 0.95, green: 0.72, blue: 0.32, alpha: alpha)
                    rowStatus = "Stopped"
                } else {
                    statusColor = NSColor(calibratedWhite: 0.88, alpha: alpha)
                    rowStatus = "\(Int(round(item.displayedPct)))%"
                }

                let statusAttrs: [NSAttributedString.Key: Any] = [
                    .font: NSFont.monospacedDigitSystemFont(ofSize: 12.0, weight: .regular),
                    .foregroundColor: statusColor,
                    .paragraphStyle: paraRight
                ]
                (rowStatus as NSString).draw(
                    in: NSRect(x: itemRect.maxX - 76, y: cardY + 11.0, width: 48, height: 16),
                    withAttributes: statusAttrs
                )

                let ringCenter = NSPoint(x: itemRect.maxX - 16, y: cardY + cardHeight * 0.5)
                drawCircularProgressRing(
                    center: ringCenter,
                    radius: 6.5,
                    progress: item.displayedPct,
                    isError: item.isError,
                    isCancelled: item.isCancelled,
                    alpha: alpha
                )
            }

            if metrics.maxScroll > 0 {
                let totalContent = CGFloat(rows.count) * rowPitch
                let thumbRatio = metrics.viewportHeight / totalContent
                let thumbHeight = max(22.0, metrics.viewportHeight * thumbRatio)
                let scrollRatio = currentScrollOffset / metrics.maxScroll
                let thumbY = listTopY - thumbHeight - scrollRatio * (metrics.viewportHeight - thumbHeight)

                let trackRect = NSRect(x: bounds.width - 10, y: listBottomY + 2, width: 4, height: metrics.viewportHeight - 4)
                NSColor(calibratedWhite: 1.0, alpha: 0.06 * alpha).setFill()
                NSBezierPath(roundedRect: trackRect, xRadius: 2.0, yRadius: 2.0).fill()

                let thumbRect = NSRect(x: bounds.width - 10, y: thumbY, width: 4, height: thumbHeight)
                NSColor(calibratedWhite: 1.0, alpha: 0.32 * alpha).setFill()
                NSBezierPath(roundedRect: thumbRect, xRadius: 2.0, yRadius: 2.0).fill()
            }

            NSGraphicsContext.restoreGraphicsState()
        }

        // Bottom divider line 1px higher (y = footerHeight = 32.0)
        NSColor(calibratedWhite: 1.0, alpha: 0.10).setStroke()
        let divider = NSBezierPath()
        divider.lineWidth = 1.0
        divider.move(to: NSPoint(x: outerMargin, y: footerHeight))
        divider.line(to: NSPoint(x: bounds.width - outerMargin, y: footerHeight))
        divider.stroke()

        let footerFont = NSFont.monospacedDigitSystemFont(ofSize: 12.0, weight: .regular)
        let baseFooterColor = NSColor(calibratedRed: 0.62, green: 0.62, blue: 0.68, alpha: 1.0)

        // Idle footer texts 1px higher (y = 8)
        let idleFooterAlpha = max(0.0, 1.0 - eased)
        if idleFooterAlpha > 0.01 {
            let copyAttrs: [NSAttributedString.Key: Any] = [
                .font: footerFont,
                .foregroundColor: baseFooterColor.withAlphaComponent(idleFooterAlpha),
                .paragraphStyle: paraLeft
            ]
            ("© FOTO360" as NSString).draw(
                in: NSRect(x: outerMargin, y: 8, width: 160, height: 17),
                withAttributes: copyAttrs
            )

            let linkColor = isFooterLinkHovered
                ? NSColor(calibratedWhite: 1.0, alpha: idleFooterAlpha)
                : baseFooterColor.withAlphaComponent(idleFooterAlpha)
            let linkAttrs: [NSAttributedString.Key: Any] = [
                .font: footerFont,
                .foregroundColor: linkColor,
                .paragraphStyle: paraRight
            ]
            ("foto360.pl" as NSString).draw(
                in: NSRect(x: bounds.width - outerMargin - 160, y: 8, width: 160, height: 17),
                withAttributes: linkAttrs
            )
        }

        // Active footer text 1px higher (y = 8)
        if !rows.isEmpty && alpha > 0.01 {
            let timeAttrs: [NSAttributedString.Key: Any] = [
                .font: footerFont,
                .foregroundColor: baseFooterColor.withAlphaComponent(alpha),
                .paragraphStyle: paraLeft
            ]
            (formattedElapsedText() as NSString).draw(
                in: NSRect(x: outerMargin, y: 8, width: bounds.width - outerMargin * 2.0, height: 17),
                withAttributes: timeAttrs
            )
        }
    }
}

// MARK: - App Delegate
final class AppDelegate: NSObject, NSApplicationDelegate {
    private var window: NSWindow!
    private var dropletView: CubeConverterView!
    private let engine = PanoEngine()
    private let workQueue = DispatchQueue(label: "com.cubeconverter.queue", qos: .userInitiated)

    private let queueLock = NSLock()
    private var pendingTasks: [QueuedTask] = []
    private var inFlightJobKeys = Set<String>()
    private var isWorkerRunning: Bool = false
    private var isCancelRequested: Bool = false
    private var completedJobsCount: Int = 0
    private var totalScheduledJobsCount: Int = 0
    private var currentJobProgress: Double = 0.0

    private var resetWorkItem: DispatchWorkItem?
    private var shortcutsConfigured = false
    private var activeSound: NSSound?
    private var audioPlayer: AVAudioPlayer?

    private func setupMenuAndShortcuts() {
        guard !shortcutsConfigured else { return }
        shortcutsConfigured = true

        let mainMenu = NSMenu()
        let appMenuItem = NSMenuItem()
        mainMenu.addItem(appMenuItem)

        let appMenu = NSMenu()
        appMenu.addItem(withTitle: "Quit CubeConverter", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        appMenuItem.submenu = appMenu
        NSApp.mainMenu = mainMenu

        NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] event in
            let flags = event.modifierFlags.intersection(.deviceIndependentFlagsMask)
            let key = event.charactersIgnoringModifiers?.lowercased()
            if key == "q" && (flags == .control || flags == .command) {
                NSApp.terminate(nil)
                return nil
            }
            if key == "w" && flags == .command {
                NSApp.terminate(nil)
                return nil
            }
            if event.keyCode == 53 {
                self?.handleEscapeKey()
                return nil
            }
            return event
        }
    }

    private func findBlowSoundURL() -> URL? {
        let fm = FileManager.default
        var candidateURLs: [URL] = []

        // Locale-independent system Library directory via Foundation API
        if let sysLibURL = fm.urls(for: .libraryDirectory, in: .systemDomainMask).first {
            candidateURLs.append(sysLibURL.appendingPathComponent("Sounds/Blow.aiff"))
        }
        // Standard POSIX path (Finder displays "Library" localized, e.g. "Biblioteki", while disk path is always /System/Library)
        candidateURLs.append(URL(fileURLWithPath: "/System/Library/Sounds/Blow.aiff"))

        for url in candidateURLs where fm.fileExists(atPath: url.path) {
            return url
        }

        // Case-insensitive fallback scan inside /System/Library/Sounds
        let soundsDir = URL(fileURLWithPath: "/System/Library/Sounds")
        if let items = try? fm.contentsOfDirectory(at: soundsDir, includingPropertiesForKeys: nil) {
            if let match = items.first(where: { $0.lastPathComponent.lowercased() == "blow.aiff" }) {
                return match
            }
        }
        return nil
    }

    private func playCompletionSound() {
        if let url = findBlowSoundURL() {
            if let fileSound = NSSound(contentsOf: url, byReference: false) {
                fileSound.stop()
                fileSound.volume = 1.0
                activeSound = fileSound
                if fileSound.play() {
                    return
                }
            }
            if let player = try? AVAudioPlayer(contentsOf: url) {
                audioPlayer = player
                player.volume = 1.0
                player.prepareToPlay()
                if player.play() {
                    return
                }
            }
        }

        if let namedSound = NSSound(named: NSSound.Name("Blow")) {
            namedSound.stop()
            namedSound.volume = 1.0
            activeSound = namedSound
            if namedSound.play() {
                return
            }
        }

        NSSound.beep()
    }

    private func handleEscapeKey() {
        queueLock.lock()
        if isWorkerRunning {
            isCancelRequested = true
            let cancelledTasks = pendingTasks
            pendingTasks.removeAll()
            for task in cancelledTasks {
                inFlightJobKeys.remove(task.job.uniqueKey)
            }
            totalScheduledJobsCount = completedJobsCount + 1
            let updatedOverall = ((Double(completedJobsCount) + currentJobProgress / 100.0) / Double(max(1, totalScheduledJobsCount))) * 100.0
            queueLock.unlock()

            DispatchQueue.main.async {
                for task in cancelledTasks where task.rowIndex < self.dropletView.rows.count {
                    self.dropletView.rows[task.rowIndex].isCancelled = true
                    self.dropletView.rows[task.rowIndex].subtitle = "Cancelled"
                }
                self.dropletView.customStatusBanner = "Stopping after current file..."
                self.dropletView.recalculatingDownward = false
                self.dropletView.targetOverallPct = updatedOverall
            }
        } else {
            queueLock.unlock()
            if dropletView.waitingForErrorDismiss {
                dismissCompletedList()
            }
        }
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        setupMenuAndShortcuts()
        setupUI()
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        return true
    }

    func application(_ application: NSApplication, open urls: [URL]) {
        setupMenuAndShortcuts()
        setupUI()
        enqueueFiles(urls)
    }

    private func setupUI() {
        guard window == nil else {
            window.makeKeyAndOrderFront(nil)
            NSApp.activate(ignoringOtherApps: true)
            return
        }

        let winRect = NSRect(x: 0, y: 0, width: 420, height: 514)
        window = NSWindow(contentRect: winRect,
                          styleMask: [.titled, .closable, .miniaturizable],
                          backing: .buffered,
                          defer: false)
        window.title = "CubeConverter"
        window.appearance = NSAppearance(named: .darkAqua)
        window.isReleasedWhenClosed = false
        window.center()

        dropletView = CubeConverterView(frame: winRect)
        dropletView.onFilesDropped = { [weak self] urls in
            self?.enqueueFiles(urls)
        }
        dropletView.onClickedToBrowse = { [weak self] in
            self?.openFileDialog()
        }
        dropletView.onClickedToDismissErrors = { [weak self] in
            self?.dismissCompletedList()
        }

        window.contentView = dropletView
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    private func openFileDialog() {
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = true
        panel.canChooseDirectories = true
        panel.canChooseFiles = true
        panel.allowedContentTypes = [.tiff, .png, .jpeg, .folder]
        if panel.runModal() == .OK {
            enqueueFiles(panel.urls)
        }
    }

    private func dismissCompletedList() {
        queueLock.lock()
        let busy = isWorkerRunning
        if !busy {
            completedJobsCount = 0
            totalScheduledJobsCount = 0
            currentJobProgress = 0.0
            isCancelRequested = false
            inFlightJobKeys.removeAll()
        }
        queueLock.unlock()

        if !busy {
            dropletView.animateBackToIdle()
        }
    }

    private func scheduleSmoothReset() {
        resetWorkItem?.cancel()
        let item = DispatchWorkItem { [weak self] in
            guard let self = self else { return }
            self.queueLock.lock()
            let busy = self.isWorkerRunning
            self.queueLock.unlock()
            guard !busy else { return }
            self.dismissCompletedList()
        }
        resetWorkItem = item
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.2, execute: item)
    }

    private func expandDroppedURLsOneLevel(_ urls: [URL]) -> [URL] {
        var result: [URL] = []
        let fm = FileManager.default

        for url in urls {
            var isDir: ObjCBool = false
            if fm.fileExists(atPath: url.path, isDirectory: &isDir), isDir.boolValue {
                if let children = try? fm.contentsOfDirectory(
                    at: url,
                    includingPropertiesForKeys: nil,
                    options: [.skipsHiddenFiles]
                ) {
                    let sorted = children.sorted {
                        $0.lastPathComponent.localizedStandardCompare($1.lastPathComponent) == .orderedAscending
                    }
                    for child in sorted {
                        var childIsDir: ObjCBool = false
                        if fm.fileExists(atPath: child.path, isDirectory: &childIsDir), !childIsDir.boolValue {
                            result.append(child)
                        }
                    }
                }
            } else {
                result.append(url)
            }
        }
        return result
    }

    private func enqueueFiles(_ rawURLs: [URL]) {
        guard let engine = engine else { return }
        resetWorkItem?.cancel()

        let urls = expandDroppedURLsOneLevel(rawURLs)
        let allowedExts = Set(["tif", "tiff", "png", "jpg", "jpeg"])

        struct EquiCandidate {
            let order: Int
            let url: URL
            let width: Int
            let height: Int
            let modDate: Date
        }

        struct CubeCandidate {
            let order: Int
            let directory: URL
            let baseName: String
            let scheme: CubeNamingScheme
            let faceSize: Int
            let latestModDate: Date
        }

        struct ErrorCandidate {
            let order: Int
            let title: String
            let subtitle: String
        }

        var equiByGroupKey: [String: [EquiCandidate]] = [:]
        var cubeByGroupKey: [String: CubeCandidate] = [:]
        var seenCubeSchemeKeys = Set<String>()
        var seenEquiPaths = Set<String>()
        var invalidItems: [ErrorCandidate] = []
        var orderCounter = 0

        for url in urls {
            let ext = url.pathExtension.lowercased()
            guard allowedExts.contains(ext) else { continue }
            guard let dims = PanoEngine.peekImageDimensions(from: url) else { continue }

            let dir = url.deletingLastPathComponent()
            let stem = url.deletingPathExtension().lastPathComponent
            let currentOrder = orderCounter
            orderCounter += 1

            if dims.width == dims.height * 2 {
                let fileKey = url.path
                guard !seenEquiPaths.contains(fileKey) else { continue }
                seenEquiPaths.insert(fileKey)

                let groupKey = "\(dir.path)|\(stem.lowercased())"
                let modDate = PanoEngine.fileModificationDate(for: url)
                equiByGroupKey[groupKey, default: []].append(
                    EquiCandidate(order: currentOrder, url: url, width: dims.width, height: dims.height, modDate: modDate)
                )
            } else if dims.width == dims.height {
                if let detected = CubeNamingScheme.detectScheme(for: stem, in: dir) {
                    let schemeKey = "\(dir.path)|\(detected.baseName.lowercased())|\(detected.scheme.id)"
                    guard !seenCubeSchemeKeys.contains(schemeKey) else { continue }
                    seenCubeSchemeKeys.insert(schemeKey)

                    let groupKey = "\(dir.path)|\(detected.baseName.lowercased())"
                    let latestCubeDate = PanoEngine.latestCubefaceModificationDate(
                        directory: dir,
                        baseName: detected.baseName,
                        scheme: detected.scheme
                    )
                    if let existing = cubeByGroupKey[groupKey] {
                        if latestCubeDate > existing.latestModDate {
                            cubeByGroupKey[groupKey] = CubeCandidate(
                                order: min(existing.order, currentOrder),
                                directory: dir,
                                baseName: detected.baseName,
                                scheme: detected.scheme,
                                faceSize: dims.width,
                                latestModDate: latestCubeDate
                            )
                        }
                    } else {
                        cubeByGroupKey[groupKey] = CubeCandidate(
                            order: currentOrder,
                            directory: dir,
                            baseName: detected.baseName,
                            scheme: detected.scheme,
                            faceSize: dims.width,
                            latestModDate: latestCubeDate
                        )
                    }
                } else {
                    invalidItems.append(ErrorCandidate(
                        order: currentOrder,
                        title: url.lastPathComponent,
                        subtitle: "Unrecognized cubeface suffix (\(dims.width)x\(dims.height))"
                    ))
                }
            } else {
                invalidItems.append(ErrorCandidate(
                    order: currentOrder,
                    title: url.lastPathComponent,
                    subtitle: "Invalid dimensions \(dims.width)x\(dims.height) (expected 2:1 or 1:1)"
                ))
            }
        }

        struct OrderedEntry {
            let order: Int
            let job: ConversionJob?
            let errorTitle: String?
            let errorSubtitle: String?
        }

        var resolvedEntries: [OrderedEntry] = []
        let allGroupKeys = Set(equiByGroupKey.keys).union(cubeByGroupKey.keys)

        for key in allGroupKeys {
            let equis = equiByGroupKey[key] ?? []
            let cube = cubeByGroupKey[key]

            if !equis.isEmpty && cube != nil {
                let c = cube!
                let newestEqui = equis.max(by: { $0.modDate < $1.modDate })!
                if c.latestModDate >= newestEqui.modDate {
                    resolvedEntries.append(OrderedEntry(
                        order: min(c.order, newestEqui.order),
                        job: .cubeToEqui(directory: c.directory, baseName: c.baseName, scheme: c.scheme, faceSize: c.faceSize),
                        errorTitle: nil,
                        errorSubtitle: nil
                    ))
                } else {
                    resolvedEntries.append(OrderedEntry(
                        order: min(c.order, newestEqui.order),
                        job: .equiToCube(sourceURL: newestEqui.url, width: newestEqui.width, height: newestEqui.height),
                        errorTitle: nil,
                        errorSubtitle: nil
                    ))
                }
            } else if let c = cube {
                resolvedEntries.append(OrderedEntry(
                    order: c.order,
                    job: .cubeToEqui(directory: c.directory, baseName: c.baseName, scheme: c.scheme, faceSize: c.faceSize),
                    errorTitle: nil,
                    errorSubtitle: nil
                ))
            } else {
                for eq in equis {
                    resolvedEntries.append(OrderedEntry(
                        order: eq.order,
                        job: .equiToCube(sourceURL: eq.url, width: eq.width, height: eq.height),
                        errorTitle: nil,
                        errorSubtitle: nil
                    ))
                }
            }
        }

        for err in invalidItems {
            resolvedEntries.append(OrderedEntry(
                order: err.order,
                job: nil,
                errorTitle: err.title,
                errorSubtitle: err.subtitle
            ))
        }

        resolvedEntries.sort { $0.order < $1.order }

        queueLock.lock()
        let isFreshSession = !isWorkerRunning
        isCancelRequested = false

        if isFreshSession {
            completedJobsCount = 0
            totalScheduledJobsCount = 0
            currentJobProgress = 0.0
            inFlightJobKeys.removeAll()
        }

        var updatedRows = isFreshSession ? [] : dropletView.rows
        var addedTasks: [QueuedTask] = []

        for entry in resolvedEntries {
            if let job = entry.job {
                let key = job.uniqueKey
                if inFlightJobKeys.contains(key) {
                    continue
                }
                inFlightJobKeys.insert(key)
                let newRowIndex = updatedRows.count
                updatedRows.append(JobRowItem(
                    index: newRowIndex + 1,
                    title: job.title,
                    subtitle: job.subtitle,
                    targetPct: 0,
                    displayedPct: 0,
                    isError: false,
                    isCancelled: false
                ))
                addedTasks.append(QueuedTask(rowIndex: newRowIndex, job: job))
            } else if let errTitle = entry.errorTitle, let errSub = entry.errorSubtitle {
                let newRowIndex = updatedRows.count
                updatedRows.append(JobRowItem(
                    index: newRowIndex + 1,
                    title: errTitle,
                    subtitle: errSub,
                    targetPct: 0,
                    displayedPct: 0,
                    isError: true,
                    isCancelled: false
                ))
            }
        }

        if addedTasks.isEmpty {
            let currentlyBusy = isWorkerRunning
            queueLock.unlock()

            if !updatedRows.isEmpty && (isFreshSession || updatedRows.count != dropletView.rows.count) {
                dropletView.rows = updatedRows
                if !currentlyBusy {
                    dropletView.customStatusBanner = "Finished with errors - click or Esc to reset"
                    dropletView.waitingForErrorDismiss = true
                    dropletView.animateToActive()
                }
            }
            return
        }

        pendingTasks.append(contentsOf: addedTasks)
        totalScheduledJobsCount += addedTasks.count
        let updatedOverall = ((Double(completedJobsCount) + currentJobProgress / 100.0) / Double(max(1, totalScheduledJobsCount))) * 100.0
        let shouldStartWorker = !isWorkerRunning
        if shouldStartWorker {
            isWorkerRunning = true
        }
        queueLock.unlock()

        if isFreshSession {
            dropletView.targetOverallPct = 0.0
            dropletView.displayedOverallPct = 0.0
            dropletView.rows = updatedRows
            dropletView.startSmoothProgress(resetTimer: true)
            dropletView.animateToActive()
        } else {
            dropletView.rows = updatedRows
            dropletView.updateRecalculatedOverallTarget(updatedOverall)
            dropletView.startSmoothProgress(resetTimer: false)
            dropletView.animateToActive()
        }

        dropletView.onAllAnimationsCompleted = { [weak self] in
            guard let self = self else { return }
            self.queueLock.lock()
            let stillBusy = self.isWorkerRunning
            let wasCancelled = self.isCancelRequested
            self.queueLock.unlock()
            guard !stillBusy else { return }

            self.playCompletionSound()
            let anyError = self.dropletView.rows.contains { $0.isError }
            let anyCancelled = wasCancelled || self.dropletView.rows.contains { $0.isCancelled }
            if anyCancelled {
                self.dropletView.customStatusBanner = "Cancelled - click or Esc to reset"
                self.dropletView.waitingForErrorDismiss = true
            } else if anyError {
                self.dropletView.customStatusBanner = "Finished with errors - click or Esc to reset"
                self.dropletView.waitingForErrorDismiss = true
            } else {
                self.dropletView.customStatusBanner = "Done (100%)"
                self.scheduleSmoothReset()
            }
        }

        if shouldStartWorker {
            startQueueWorker(engine: engine)
        }
    }

    private func startQueueWorker(engine: PanoEngine) {
        workQueue.async { [weak self] in
            guard let self = self else { return }

            while true {
                self.queueLock.lock()
                if self.pendingTasks.isEmpty {
                    self.isWorkerRunning = false
                    self.currentJobProgress = 0.0
                    self.queueLock.unlock()

                    DispatchQueue.main.async {
                        self.dropletView.targetOverallPct = 100.0
                        self.dropletView.recalculatingDownward = false
                        self.dropletView.isQueueFinished = true
                    }
                    break
                }

                let task = self.pendingTasks.removeFirst()
                self.currentJobProgress = 0.0
                self.queueLock.unlock()

                let rowIndex = task.rowIndex
                let job = task.job

                DispatchQueue.main.async {
                    self.dropletView.focusOnRow(rowIndex)
                }

                autoreleasepool {
                    do {
                        let updatePct: (Double) -> Void = { pct in
                            self.queueLock.lock()
                            self.currentJobProgress = pct
                            let overall = ((Double(self.completedJobsCount) + pct / 100.0) / Double(max(1, self.totalScheduledJobsCount))) * 100.0
                            self.queueLock.unlock()

                            DispatchQueue.main.async {
                                if rowIndex < self.dropletView.rows.count {
                                    self.dropletView.rows[rowIndex].targetPct = pct
                                }
                                self.dropletView.targetOverallPct = overall
                            }
                        }

                        switch job {
                        case .equiToCube(let sourceURL, _, _):
                            try engine.processEquiToCube(sourceURL: sourceURL, onProgress: updatePct)
                        case .cubeToEqui(let directory, let baseName, let scheme, _):
                            try engine.processCubeToEqui(directory: directory, baseName: baseName, scheme: scheme, onProgress: updatePct)
                        }

                        self.queueLock.lock()
                        self.completedJobsCount += 1
                        self.currentJobProgress = 0.0
                        self.inFlightJobKeys.remove(job.uniqueKey)
                        let overall = (Double(self.completedJobsCount) / Double(max(1, self.totalScheduledJobsCount))) * 100.0
                        self.queueLock.unlock()

                        DispatchQueue.main.async {
                            if rowIndex < self.dropletView.rows.count {
                                self.dropletView.rows[rowIndex].targetPct = 100.0
                            }
                            self.dropletView.targetOverallPct = overall
                        }
                    } catch {
                        let errMsg = error.localizedDescription

                        self.queueLock.lock()
                        self.completedJobsCount += 1
                        self.currentJobProgress = 0.0
                        self.inFlightJobKeys.remove(job.uniqueKey)
                        let overall = (Double(self.completedJobsCount) / Double(max(1, self.totalScheduledJobsCount))) * 100.0
                        self.queueLock.unlock()

                        DispatchQueue.main.async {
                            if rowIndex < self.dropletView.rows.count {
                                self.dropletView.rows[rowIndex].subtitle = errMsg
                                self.dropletView.rows[rowIndex].isError = true
                            }
                            self.dropletView.targetOverallPct = overall
                        }
                    }
                }
            }
        }
    }
}

let app = NSApplication.shared
app.setActivationPolicy(.regular)
let delegate = AppDelegate()
app.delegate = delegate
app.run()
