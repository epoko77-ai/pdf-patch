// CoreGraphics (macOS Preview/PDFKit engine) renderer for seam tests.
// usage: render_cg <pdf> <pageIndex0> <outPrefix> <zoom> [zoom ...]
// Renders the crop box, unrotated, grayscale, white background -> <outPrefix>_<zoom>.png
import Foundation
import CoreGraphics
import ImageIO
import UniformTypeIdentifiers

let a = CommandLine.arguments
guard a.count >= 5, let doc = CGPDFDocument(URL(fileURLWithPath: a[1]) as CFURL),
      let page = doc.page(at: Int(a[2])! + 1) else { FileHandle.standardError.write("bad args\n".data(using: .utf8)!); exit(2) }
let box = page.getBoxRect(.cropBox)
for z in a[4...] {
    let zoom = CGFloat(Double(z)!)
    let w = Int((box.width * zoom).rounded(.up)), h = Int((box.height * zoom).rounded(.up))
    guard let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 0,
                              space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue) else { exit(3) }
    ctx.setFillColor(gray: 1, alpha: 1)
    ctx.fill(CGRect(x: 0, y: 0, width: w, height: h))
    ctx.interpolationQuality = .high
    // CG bitmaps are y-up; anchor the crop box's top edge at the bitmap's top row so that
    // PNG pixel (0,0) == crop box top-left, matching MuPDF/PDFium (rounding slack goes to the bottom).
    ctx.translateBy(x: 0, y: CGFloat(h) - box.height * zoom)
    ctx.scaleBy(x: zoom, y: zoom)
    ctx.translateBy(x: -box.minX, y: -box.minY)
    ctx.drawPDFPage(page)
    let out = URL(fileURLWithPath: "\(a[3])_\(z).png") as CFURL
    let dest = CGImageDestinationCreateWithURL(out, UTType.png.identifier as CFString, 1, nil)!
    CGImageDestinationAddImage(dest, ctx.makeImage()!, nil)
    CGImageDestinationFinalize(dest)
}
