"""Capture the README on macOS with Xcode Command Line Tools and pip install -e '.[dev]'.

Run .venv/bin/python -IB tools/make_readme_media.py from a checkout. WebKit loads the
real app through the UI tests' in-memory HTTP transport. All PDF inputs come from
the bundled demo forms. Temporary PDFs and unoptimized frames stay in a temp folder.
Use --review-only to regenerate just the three review views in both languages and themes.
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from urllib.parse import urlsplit

import pymupdf
from PIL import Image

from pdf_patch import fill, overlay, policy, ui
from pdf_patch.assets import samples

ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path(samples.__file__).parent
sys.path.insert(0, str(ROOT / "tests"))
from test_ui_upload import PORT, TOKEN, _dispatch

# macOS's single-process WebView lets NSURLProtocol deliver responses without a socket.
# Keep this small capture host here so regeneration does not need a prebuilt app.
WEBKIT = r"""
#import <Cocoa/Cocoa.h>
#import <WebKit/WebKit.h>

static void sendMessage(NSDictionary *message) {
    NSData *data = [NSJSONSerialization dataWithJSONObject:message options:0 error:NULL];
    fwrite(data.bytes, 1, data.length, stdout);
    fputc('\n', stdout);
    fflush(stdout);
}

@interface MemoryHTTP : NSURLProtocol
@end
@implementation MemoryHTTP
+ (BOOL)canInitWithRequest:(NSURLRequest *)request {
    return [request.URL.host isEqual:@"127.0.0.1"];
}
+ (NSURLRequest *)canonicalRequestForRequest:(NSURLRequest *)request { return request; }
- (void)startLoading {
    @synchronized(MemoryHTTP.class) {
        NSURLRequest *request = self.request;
        NSData *body = request.HTTPBody;
        NSInputStream *stream = request.HTTPBodyStream;
        if (!body && stream) {
            NSMutableData *buffer = [NSMutableData data];
            uint8_t bytes[32768];
            NSInteger count;
            [stream open];
            while ((count = [stream read:bytes maxLength:sizeof bytes]) > 0)
                [buffer appendBytes:bytes length:count];
            [stream close];
            body = buffer;
        }
        sendMessage(@{@"url":request.URL.absoluteString, @"method":request.HTTPMethod,
                      @"headers":request.allHTTPHeaderFields ?: @{},
                      @"body":[body base64EncodedStringWithOptions:0] ?: @""});
        char *line = NULL;
        size_t capacity = 0;
        ssize_t length = getline(&line, &capacity, stdin);
        if (length <= 0) exit(1);
        NSData *replyData = [NSData dataWithBytes:line length:length];
        free(line);
        NSDictionary *reply = [NSJSONSerialization JSONObjectWithData:replyData options:0 error:NULL];
        NSHTTPURLResponse *response = [[NSHTTPURLResponse alloc] initWithURL:request.URL
            statusCode:[reply[@"status"] integerValue] HTTPVersion:@"HTTP/1.1" headerFields:reply[@"headers"]];
        [self.client URLProtocol:self didReceiveResponse:response cacheStoragePolicy:NSURLCacheStorageNotAllowed];
        [self.client URLProtocol:self didLoadData:[[NSData alloc] initWithBase64EncodedString:reply[@"data"] options:0]];
        [self.client URLProtocolDidFinishLoading:self];
    }
}
- (void)stopLoading {}
@end

static void tick(void) {
    [NSRunLoop.currentRunLoop runUntilDate:[NSDate dateWithTimeIntervalSinceNow:0.025]];
}

int main(int argc, char **argv) {
    @autoreleasepool {
        NSURLCache.sharedURLCache = [[NSURLCache alloc] initWithMemoryCapacity:0 diskCapacity:0 diskPath:nil];
        [NSApplication sharedApplication];
        [NSURLProtocol registerClass:MemoryHTTP.class];
        NSString *folder = @(argv[1]);
        NSRect frame = NSMakeRect(0, 0, 1120, 800);
        WebView *web = [[WebView alloc] initWithFrame:frame frameName:nil groupName:nil];
        [web.mainFrame loadRequest:[NSURLRequest requestWithURL:[NSURL URLWithString:@(argv[2])]]];
        NSString *ready = @"document.readyState === 'complete' && !!document.getElementById('sample')";
        for (int i = 0; i < 600 && ![[web stringByEvaluatingJavaScriptFromString:ready] boolValue]; i++) tick();
        NSString *script = [NSString stringWithContentsOfFile:[folder stringByAppendingPathComponent:@"steps.js"]
                                                     encoding:NSUTF8StringEncoding error:NULL];
        [web stringByEvaluatingJavaScriptFromString:script];
        for (int i = 0; i < 5000; i++) {
            @autoreleasepool {
                tick();
                NSString *name = [web stringByEvaluatingJavaScriptFromString:@"window.captureName || ''"];
                if (name.length) {
                    NSView *view = web.mainFrame.frameView.documentView;
                    NSRect rect = view.visibleRect;
                    rect.size.width = MIN(rect.size.width, frame.size.width);
                    rect.size.height = MIN(rect.size.height, frame.size.height);
                    NSBitmapImageRep *rep = [view bitmapImageRepForCachingDisplayInRect:rect];
                    [view cacheDisplayInRect:rect toBitmapImageRep:rep];
                    NSString *path = [folder stringByAppendingPathComponent:[name stringByAppendingString:@".png"]];
                    if (![[rep representationUsingType:NSBitmapImageFileTypePNG properties:@{}]
                            writeToFile:path atomically:YES]) return 2;
                    [web stringByEvaluatingJavaScriptFromString:@"window.captureName = ''"];
                }
                NSString *result = [web stringByEvaluatingJavaScriptFromString:@"window.captureResult || ''"];
                if (result.length) {
                    sendMessage(@{@"result":result});
                    return [result isEqual:@"ok"] ? 0 : 1;
                }
            }
        }
        return 3;
    }
}
"""

STEPS = r"""
(async () => {
    const el = id => document.getElementById(id);
    const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
    async function wait(test, label) {
        for (let i = 0; i < 500; i++) {
            if (test()) return;
            await pause(40);
        }
        throw Error(label + ' | ' + el('status').textContent + ' | ' + el('dialog-status').textContent);
    }
    async function snap(name) {
        await pause(100);
        window.captureName = name;
        await wait(() => !window.captureName, name);
    }
    function input(id, value) {
        el(id).value = value;
        el(id).dispatchEvent(new Event('input', {bubbles: true}));
    }
    async function chooseFile(id, data, name, type) {
        const files = new DataTransfer();
        files.items.add(new File([Uint8Array.from(atob(data), c => c.charCodeAt(0))], name, {type}));
        const target = el(id);
        target.files = files.files;
        // The app serializes edits. Wait for the actual file picker handler to finish.
        await target.onchange({target});
    }
    function mode(number) {
        document.querySelector('.modes [data-mode="' + number + '"]').click();
    }
    const press = (id, key) => el(id).dispatchEvent(new KeyboardEvent('keydown',
        {key, bubbles: true, cancelable: true}));
    async function reviewViews() {
        mode(4);
        await wait(() => !el('machine').hidden && el('review-name').textContent === settings.reviewSample, 'review sample');
        el('review-scan').click();
        const select = el('review-select');
        await wait(() => Array.from(select.options).some(o => o.textContent.includes('1O,000원')), 'review queue');
        select.value = Array.from(select.options).find(o => o.textContent.includes('1O,000원')).value;
        select.dispatchEvent(new Event('change'));
        await wait(() => el('review-suggested').textContent === '10,000원' &&
            el('review-crop').complete && el('review-crop').naturalWidth && el('review-image').naturalWidth, 'fee crop');
        document.querySelector('.review-nav').scrollIntoView({block: 'start'});
        await snap('review');
        el('review-accept').click();
        document.querySelector('[data-review-view="order"]').click();
        const blocks = el('review-layout-data');
        await wait(() => blocks.querySelectorAll('li').length && el('review-boxes').querySelector('span'), 'order blocks');
        const rows = () => Array.from(blocks.querySelectorAll('li'));
        const row = text => rows().find(li => li.textContent.includes(text));
        // Move the fee schedule below the collection instructions using the UI arrows.
        const moves = rows().indexOf(row('받는다.')) - rows().indexOf(row('별표'));
        for (let i = 0; i < moves; i++) row('별표').querySelectorAll('button')[1].click();
        const column = row('가. 신청 방법');
        if (!column || rows().indexOf(row('별표')) !== rows().indexOf(row('받는다.')) + 1)
            throw Error('Unexpected column order');
        blocks.scrollTop += column.getBoundingClientRect().top - blocks.getBoundingClientRect().top;
        document.querySelector('.review-nav').scrollIntoView({block: 'start'});
        await snap('review-order');
        document.querySelector('[data-review-view="tables"]').click();
        await wait(() => blocks.querySelector('table')?.rows.length === 3 &&
            blocks.querySelector('table').rows[2].cells[2]?.textContent === '10,000원', 'corrected fee table');
        await snap('review-table');
    }
    try {
        await wait(() => el('sample-cover').naturalWidth &&
            (settings.reviewSample ? el('doc-name').textContent === settings.reviewSample : !el('start-view').hidden), 'start');
        el('language').value = settings.language;
        el('language').dispatchEvent(new Event('change'));
        if (document.documentElement.dataset.theme !== settings.theme) el('theme').click();
        await wait(() => document.documentElement.lang === settings.language &&
            document.documentElement.dataset.theme === settings.theme, 'language/theme');
        if (settings.reviewSample) {
            await reviewViews();
            window.captureResult = 'ok';
            return;
        }
        await snap('start');
        el('scan-sample').click();
        await wait(() => !el('editor').hidden && document.querySelector('.page img')?.naturalWidth, 'scan');
        window.scrollTo(0, 170);
        await snap('opened');
        for (const [i, value] of ['한가람', '1998. 4. 12.', '서울시 가람로 12'].entries()) {
            await wait(() => el('field-list').value === 'p1-f0' + (i + 1), 'field ' + i);
            input('entry', value.slice(0, 2));
            await snap('typing-' + i);
            input('entry', value);
            await snap(i === 2 ? 'fill' : 'value-' + i);
            press('entry', 'Enter');
            await wait(() => document.querySelectorAll('.f.filled').length === i + 1, 'apply ' + i);
        }
        el('mark').click();
        await wait(() => el('dialog').open, 'seal dialog');
        // On an image-only page without label OCR the underline has a positional ID.
        el('mark-target').value = 'p1-f10';
        el('mark-target').dispatchEvent(new Event('change'));
        await chooseFile('seal-file', settings.seal, 'sample-seal.jpg', 'image/jpeg');
        await wait(() => !el('placement').hidden && el('placement-art').naturalWidth &&
            el('placement-page').naturalWidth, 'seal preview');
        el('confirm-mark').scrollIntoView({block: 'nearest'});
        await snap('seal-start');
        for (let i = 0; i < 36; i++) press('placement-box', 'ArrowLeft');
        await snap('seal');
        el('confirm-mark').click();
        await wait(() => !el('dialog').open && document.querySelectorAll('.f.filled').length === 4, 'seal applied');
        await wait(() => document.querySelector('.page img')?.naturalWidth, 'stamped page');
        document.querySelector('.f[data-id="p1-f10"]').scrollIntoView({block: 'center'});
        await snap('stamped');
        el('compare').click();
        await wait(() => el('dialog').open && el('before').naturalWidth && el('after').naturalWidth, 'comparison');
        for (const [pos, name] of [[100, 'before'], [31, 'wipe'], [0, 'after']]) {
            input('wipe', pos);
            await snap(name);
        }
        el('dialog-close').click();
        mode(2);
        await wait(() => !el('agency-heading').hidden, 'design');
        el('accept').click();
        el('field-list').value = 'p1-f01';
        el('field-list').dispatchEvent(new Event('change'));
        await wait(() => el('properties').dataset.field === 'p1-f01', 'field properties');
        input('rule-name', settings.language === 'ko' ? '성명' : 'Name');
        if (!el('required').checked) el('required').click();
        el('properties').scrollIntoView({block: 'center'});
        await snap('design');
        mode(3);
        await wait(() => !el('receipt').hidden, 'receipt');
        await chooseFile('reference-file', settings.reference, 'policy.json', 'application/json');
        await wait(() => !el('clear-reference').disabled, 'issuer reference');
        for (const [name, verdict] of [['pass', 'PASS'], ['fail', 'FAIL']]) {
            await chooseFile('submission-file', settings[name], name + '.pdf', 'application/pdf');
            await wait(() => el('verdict').textContent === verdict &&
                el('receipt-sheet').querySelector('img')?.naturalWidth, verdict);
            if (name === 'fail') await wait(() => !!document.querySelector('.region'), 'highlight');
            window.scrollTo(0, 160);
            await snap(name);
        }
        window.captureResult = 'ok';
    } catch (err) {
        window.captureResult = String(err) + ' ' + err.stack;
    }
})();
"""

TIMELINE = [
    ("start", 1400), ("opened", 600),
    ("typing-0", 230), ("value-0", 850), ("typing-1", 230), ("value-1", 850),
    ("typing-2", 230), ("fill", 1300), ("seal-start", 650), ("seal", 1250),
    ("stamped", 950), ("before", 850), ("wipe", 700), ("after", 1800),
]

# Crops from the 1120 × 800 WebView. Keep each shot at 16:10 so GitHub's narrow
# README column still shows the words being entered and the ink on the seal.
START_SHOT = (0, 0, 1120, 700)
ENTRY_SHOT = (24, 188, 744, 638)
SEAL_SHOT = (232, 382, 888, 792)
STAMPED_SHOT = (0, 260, 768, 740)
COMPARE_SHOT = (176, 40, 944, 520)


def encoded(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def receipt_samples(folder: Path) -> dict[str, str]:
    """Make one valid submission and one with a visible mark outside the allowed fields."""
    native = ASSETS / samples.SAMPLES["native"]
    issued, good, changed = (folder / name for name in ("issued.pdf", "pass.pdf", "fail.pdf"))
    rules = policy.create_from_fields(native, None)
    policy.embed(native, issued, rules)
    reference = folder / "policy.json"
    rules.save_json(reference)
    fill.fill(str(issued), str(good), {"p1-f01": "한가람"})
    with overlay.open_copy(str(good), str(changed)) as doc:
        doc[0].draw_line((251, 119), (348, 119), color=(0.6, 0.14, 0.18), width=2)
        overlay.save_incremental(doc)
    return {"seal": encoded(ASSETS / samples.SEAL), "reference": encoded(reference),
            "pass": encoded(good), "fail": encoded(changed)}


def capture(runner: Path, folder: Path, settings: dict[str, str]) -> None:
    folder.mkdir()
    (folder / "steps.js").write_text("const settings = " + json.dumps(settings) + ";\n" + STEPS)
    source = str(ASSETS / settings["reviewSample"]) if "reviewSample" in settings else None
    session = ui.Session(source, allow_ocr=False)
    handler = ui.make_handler(session, TOKEN, PORT)
    url = f"http://127.0.0.1:{PORT}/?t={TOKEN}"
    try:
        with subprocess.Popen([runner, folder, url], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              text=True, encoding="utf-8") as browser:
            try:
                for line in browser.stdout:
                    request = json.loads(line)
                    if "result" in request:
                        if request["result"] != "ok":
                            raise RuntimeError(request["result"])
                        break
                    parts = urlsplit(request["url"])
                    path = parts.path + ("?" + parts.query if parts.query else "")
                    status, headers, data = _dispatch(handler, request["method"], path,
                        body=base64.b64decode(request["body"]), headers=request["headers"])
                    reply = {"status": status, "headers": headers, "data": base64.b64encode(data).decode("ascii")}
                    browser.stdin.write(json.dumps(reply) + "\n")
                    browser.stdin.flush()
                if browser.wait() != 0:
                    raise RuntimeError("WebKit capture failed")
            finally:
                if browser.poll() is None:
                    browser.kill()
    finally:
        session.close()


def save_png(image: Image.Image, path: Path) -> None:
    """Keep full colour where it fits. Preserve UI edges when quantizing scan texture."""
    image = image.convert("RGB")
    image.save(path, optimize=True)
    for colors in (256, 128, 64):
        if path.stat().st_size <= 300_000:
            return
        image.quantize(colors, dither=Image.Dither.NONE).save(path, optimize=True)
    if path.stat().st_size > 300_000:
        raise ValueError(f"PNG exceeds 300 KB: {path.name}")


def export_capture(folder: Path, output: Path, theme: str) -> None:
    for name in ("start", "fill", "seal", "design", "pass", "fail"):
        with Image.open(folder / f"{name}.png") as image:
            if name == "seal":
                image = image.crop((241, 458, 879, 752))
            save_png(image, output / f"{name}-{theme}.png")
    # Two slider positions, each cropped to the same part of the comparison dialog.
    pair = Image.new("RGB", (1292, 482), "#a59986")
    for i, name in enumerate(("before", "after")):
        with Image.open(folder / f"{name}.png") as image:
            pair.paste(image.crop((240, 48, 880, 530)), (i * 652, 0))
    save_png(pair, output / f"compare-{theme}.png")
    if theme == "light":
        shots = {"start": START_SHOT, "opened": START_SHOT, "seal-start": SEAL_SHOT, "seal": SEAL_SHOT,
                 "stamped": STAMPED_SHOT, "before": COMPARE_SHOT, "wipe": COMPARE_SHOT, "after": COMPARE_SHOT}
        frames = []
        for name, _ in TIMELINE:
            with Image.open(folder / f"{name}.png") as image:
                frame = image.convert("RGB").crop(shots.get(name, ENTRY_SHOT))
                frame = frame.resize((896, 560), Image.Resampling.LANCZOS)
                # The small red impression occupies fewer pixels than the paper grain.
                frames.append(frame.quantize(colors=192, method=Image.Quantize.FASTOCTREE,
                                             dither=Image.Dither.NONE))
        path = output / "walkthrough.gif"
        frames[0].save(path, save_all=True, append_images=frames[1:], loop=0, disposal=1,
                       duration=[ms for _, ms in TIMELINE], optimize=True)
        if path.stat().st_size > 3_000_000:
            raise ValueError(f"GIF exceeds 3 MB: {path}")


def cli_examples(folder: Path, output: Path) -> None:
    """Use the actual fields preview and show the same two rows from real batch outputs."""
    src = ASSETS / samples.SAMPLES["native"]
    cli = [sys.executable, "-IB", "-m", "pdf_patch.cli"]
    preview = folder / "fields.png"
    subprocess.run([*cli, "fields", src, "--preview", preview, "-o", folder / "fields.json"], check=True)
    with Image.open(preview) as image:
        save_png(image.crop((60, 200, 834, 490)), output / "field-ids.png")
    sheet = folder / "rows.csv"
    with sheet.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["성명", "생년월일", "주소"])
        writer.writerows([["한가람", "1998. 4. 12.", "서울시 가람로 12"],
                          ["김바다", "1996. 8. 20.", "부산시 바다로 20"]])
    batch_dir = folder / "batch"
    subprocess.run([*cli, "batch", src, sheet, "-o", batch_dir], check=True)
    pages = []
    for name in ("한가람", "김바다"):
        with pymupdf.open(batch_dir / f"{name}.pdf") as doc:
            pix = doc[0].get_pixmap(matrix=pymupdf.Matrix(1.45, 1.45), clip=(53, 149, 543, 320))
            pages.append(Image.frombytes("RGB", (pix.width, pix.height), pix.samples))
    width, height = pages[0].size
    strip = Image.new("RGB", (width * 2 + 12, height), "#dedbd5")
    for i, page in enumerate(pages):
        strip.paste(page, (i * (width + 12), 0))
    save_png(strip, output / "batch.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-only", action="store_true")
    args = parser.parse_args()
    if sys.platform != "darwin":
        raise SystemExit("Regeneration uses macOS WebKit and the Xcode Command Line Tools.")
    with tempfile.TemporaryDirectory(prefix="pdf-patch-readme-") as temp:
        folder = Path(temp)
        source, runner = folder / "capture.m", folder / "capture"
        source.write_text(WEBKIT)
        subprocess.run(["xcrun", "clang", "-fobjc-arc", "-Wno-deprecated-declarations", "-framework",
                        "Cocoa", "-framework", "WebKit", source, "-o", runner], check=True)
        media = folder / "images"
        media.mkdir()
        if not args.review_only:
            fixtures = receipt_samples(folder)
            cli_examples(folder, media)
        for language in ("ko", "en"):
            output = media / language
            output.mkdir()
            for theme in ("light", "dark"):
                frames = folder / f"{language}-{theme}"
                print(f"Capture {language} / {theme}", flush=True)
                settings = {"language": language, "theme": theme}
                if not args.review_only:
                    capture(runner, frames, {**settings, **fixtures})
                    export_capture(frames, output, theme)
                review = folder / f"review-{language}-{theme}"
                capture(runner, review, {**settings, "reviewSample": samples.SAMPLES["review"]})
                for name in ("review", "review-order", "review-table"):
                    with Image.open(review / f"{name}.png") as image:
                        save_png(image, output / f"{name}-{theme}.png")
        shutil.copytree(media, ROOT / "docs/images", dirs_exist_ok=True)


if __name__ == "__main__":
    main()
