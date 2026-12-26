#ifdef __APPLE__

#import <Cocoa/Cocoa.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include "plugin_gui.hpp"

namespace {
constexpr CGFloat kWinW = 680.0;
constexpr CGFloat kWinH = 390.0;
}  // namespace

@interface PhaseMatchCanvasView : NSView {
@public
    phase_match::PluginUiBridge* bridge;
}
@end

@implementation PhaseMatchCanvasView

- (BOOL)isFlipped {
    return YES;
}

- (void)drawRect:(NSRect)dirtyRect {
    (void)dirtyRect;
    CGContextRef ctx = [[NSGraphicsContext currentContext] CGContext];
    if (!ctx) return;

    CGRect b = self.bounds;
    CGContextSetRGBFillColor(ctx, 0.043, 0.055, 0.078, 1.0);
    CGContextFillRect(ctx, b);

    auto p = bridge ? bridge->get_params_snapshot() : phase_match::PluginParams{};
    auto t = bridge ? bridge->get_telemetry_snapshot() : phase_match::LiveTelemetry{};

    CGFloat pad = 10.0;
    CGFloat w1 = (b.size.width - pad * 3.0) * 0.52;
    CGFloat w2 = b.size.width - pad * 3.0 - w1;
    CGRect r1 = CGRectMake(pad, pad, w1, b.size.height - pad * 2.0);
    CGRect r2 = CGRectMake(pad * 2.0 + w1, pad, w2, b.size.height - pad * 2.0);

    NSDictionary* hdrAttrs = @{
        NSFontAttributeName: [NSFont monospacedSystemFontOfSize:10.0 weight:NSFontWeightMedium],
        NSForegroundColorAttributeName: [NSColor colorWithRed:0.54 green:0.65 blue:0.79 alpha:1.0]
    };
    NSDictionary* axisAttrs = @{
        NSFontAttributeName: [NSFont monospacedSystemFontOfSize:8.5 weight:NSFontWeightRegular],
        NSForegroundColorAttributeName: [NSColor colorWithRed:0.42 green:0.51 blue:0.63 alpha:1.0]
    };

    auto drawCard = [&](CGRect r, NSString* title) {
        CGContextSetRGBFillColor(ctx, 0.068, 0.086, 0.120, 1.0);
        CGContextFillRect(ctx, r);
        CGContextSetRGBStrokeColor(ctx, 0.15, 0.20, 0.29, 1.0);
        CGContextSetLineWidth(ctx, 1.0);
        CGContextStrokeRect(ctx, r);
        [title drawAtPoint:NSMakePoint(r.origin.x + 8, r.origin.y + 6) withAttributes:hdrAttrs];
    };

    drawCard(r1, t.ara_active ? @"DELAY TRAJECTORY (ARA2)" : @"DELAY TRAJECTORY (ms)");
    drawCard(r2, @"COMB-NOTCH SPECTRUM (dB)");

    // --- Plot 1: Delay Trajectory (ms vs time) ---
    CGFloat p1Top = r1.origin.y + 24.0;
    CGFloat p1H = r1.size.height - 36.0;
    CGFloat p1L = r1.origin.x + 8.0;
    CGFloat p1W = r1.size.width - 16.0;
    CGFloat p1Mid = p1Top + p1H * 0.5;

    double ySpan = (p.mode >= 0.5) ? std::min(p.max_delay_ms, 4.0) : p.max_delay_ms;
    double maxAbs = 0.25;
    for (float v : t.traj_ms) maxAbs = std::max(maxAbs, static_cast<double>(std::abs(v)));
    ySpan = std::max(1.0, std::min(ySpan, std::max(maxAbs * 1.35, (p.mode >= 0.5) ? 1.5 : 8.0)));

    // Grid & zero line
    CGContextSetRGBStrokeColor(ctx, 0.13, 0.17, 0.24, 0.85);
    CGContextSetLineWidth(ctx, 0.75);
    for (int g = 0; g <= 4; ++g) {
        CGFloat yg = p1Top + p1H * (g / 4.0);
        CGContextMoveToPoint(ctx, p1L, yg);
        CGContextAddLineToPoint(ctx, p1L + p1W, yg);
    }
    CGContextStrokePath(ctx);

    CGContextSetRGBStrokeColor(ctx, 0.25, 0.34, 0.46, 0.9);
    CGContextSetLineWidth(ctx, 1.0);
    CGContextMoveToPoint(ctx, p1L, p1Mid);
    CGContextAddLineToPoint(ctx, p1L + p1W, p1Mid);
    CGContextStrokePath(ctx);

    char lblBuf[32];
    std::snprintf(lblBuf, sizeof(lblBuf), "+%.1fms", ySpan);
    [[NSString stringWithUTF8String:lblBuf] drawAtPoint:NSMakePoint(p1L + p1W - 44, p1Top + 1) withAttributes:axisAttrs];
    std::snprintf(lblBuf, sizeof(lblBuf), "-%.1fms", ySpan);
    [[NSString stringWithUTF8String:lblBuf] drawAtPoint:NSMakePoint(p1L + p1W - 44, p1Top + p1H - 12) withAttributes:axisAttrs];

    // Translucent cyan area fill under delay spline
    CGContextSaveGState(ctx);
    CGContextBeginPath(ctx);
    CGContextMoveToPoint(ctx, p1L, p1Mid);
    for (size_t i = 0; i < phase_match::kUiTrajPoints; ++i) {
        size_t idx = (t.traj_write_idx + i) % phase_match::kUiTrajPoints;
        double d = std::max(-ySpan, std::min(ySpan, static_cast<double>(t.traj_ms[idx])));
        CGFloat px = p1L + (static_cast<CGFloat>(i) / (phase_match::kUiTrajPoints - 1)) * p1W;
        CGFloat py = p1Mid - static_cast<CGFloat>(d / ySpan) * (p1H * 0.46);
        CGContextAddLineToPoint(ctx, px, py);
    }
    CGContextAddLineToPoint(ctx, p1L + p1W, p1Mid);
    CGContextClosePath(ctx);
    CGContextSetRGBFillColor(ctx, 0.0, 0.85, 1.0, 0.14);
    CGContextFillPath(ctx);
    CGContextRestoreGState(ctx);

    // Glowing cyan delay trajectory stroke
    CGContextSetRGBStrokeColor(ctx, 0.0, 0.88, 1.0, 0.98);
    CGContextSetLineWidth(ctx, 2.0);
    for (size_t i = 0; i < phase_match::kUiTrajPoints; ++i) {
        size_t idx = (t.traj_write_idx + i) % phase_match::kUiTrajPoints;
        double d = std::max(-ySpan, std::min(ySpan, static_cast<double>(t.traj_ms[idx])));
        CGFloat px = p1L + (static_cast<CGFloat>(i) / (phase_match::kUiTrajPoints - 1)) * p1W;
        CGFloat py = p1Mid - static_cast<CGFloat>(d / ySpan) * (p1H * 0.46);
        if (i == 0) CGContextMoveToPoint(ctx, px, py);
        else CGContextAddLineToPoint(ctx, px, py);
    }
    CGContextStrokePath(ctx);

    // Polarity pill inside Plot 1 top-right
    CGRect polBox = CGRectMake(r1.origin.x + r1.size.width - 54, r1.origin.y + 4, 46, 16);
    if (t.polarity < 0) CGContextSetRGBFillColor(ctx, 0.95, 0.35, 0.42, 0.28);
    else CGContextSetRGBFillColor(ctx, 0.0, 0.82, 0.96, 0.22);
    CGContextFillRect(ctx, polBox);
    NSString* polTxt = (t.polarity < 0) ? @"POL -1" : @"POL +1";
    NSDictionary* polAttrs = @{
        NSFontAttributeName: [NSFont monospacedSystemFontOfSize:9.5 weight:NSFontWeightBold],
        NSForegroundColorAttributeName: (t.polarity < 0)
            ? [NSColor colorWithRed:1.0 green:0.46 blue:0.52 alpha:1.0]
            : [NSColor colorWithRed:0.15 green:0.92 blue:1.0 alpha:1.0]
    };
    [polTxt drawAtPoint:NSMakePoint(polBox.origin.x + 5, polBox.origin.y + 2) withAttributes:polAttrs];

    // --- Plot 2: Comb-Notch Spectrum (Before coral dashed vs After cyan wall) ---
    CGFloat p2Top = r2.origin.y + 24.0;
    CGFloat p2H = r2.size.height - 36.0;
    CGFloat p2L = r2.origin.x + 8.0;
    CGFloat p2W = r2.size.width - 16.0;

    auto dbToY = [&](double db) -> CGFloat {
        double c = std::max(-12.0, std::min(3.5, db));
        double u = (3.5 - c) / 15.5;
        return p2Top + static_cast<CGFloat>(u) * p2H;
    };

    // Grid lines at +3, 0, -6, -12 dB
    CGContextSetRGBStrokeColor(ctx, 0.13, 0.17, 0.24, 0.85);
    CGContextSetLineWidth(ctx, 0.75);
    const double dbMarks[4] = {3.0, 0.0, -6.0, -12.0};
    for (double dm : dbMarks) {
        CGFloat ym = dbToY(dm);
        CGContextMoveToPoint(ctx, p2L, ym);
        CGContextAddLineToPoint(ctx, p2L + p2W, ym);
    }
    CGContextStrokePath(ctx);

    // +3 dB ideal constructive line
    CGContextSetRGBStrokeColor(ctx, 0.0, 0.85, 1.0, 0.28);
    CGContextSetLineWidth(ctx, 1.0);
    CGContextMoveToPoint(ctx, p2L, dbToY(3.0));
    CGContextAddLineToPoint(ctx, p2L + p2W, dbToY(3.0));
    CGContextStrokePath(ctx);

    [@"+3" drawAtPoint:NSMakePoint(p2L + 2, dbToY(3.0) - 9) withAttributes:axisAttrs];
    [@"0dB" drawAtPoint:NSMakePoint(p2L + 2, dbToY(0.0) - 9) withAttributes:axisAttrs];
    [@"-6" drawAtPoint:NSMakePoint(p2L + 2, dbToY(-6.0) - 9) withAttributes:axisAttrs];

    // Legend tags
    NSDictionary* legBef = @{
        NSFontAttributeName: [NSFont monospacedSystemFontOfSize:9.0 weight:NSFontWeightMedium],
        NSForegroundColorAttributeName: [NSColor colorWithRed:1.0 green:0.48 blue:0.40 alpha:0.9]
    };
    NSDictionary* legAft = @{
        NSFontAttributeName: [NSFont monospacedSystemFontOfSize:9.0 weight:NSFontWeightBold],
        NSForegroundColorAttributeName: [NSColor colorWithRed:0.05 green:0.90 blue:1.0 alpha:1.0]
    };
    [@"RAW" drawAtPoint:NSMakePoint(r2.origin.x + r2.size.width - 78, r2.origin.y + 6) withAttributes:legBef];
    [@"LOCKED" drawAtPoint:NSMakePoint(r2.origin.x + r2.size.width - 48, r2.origin.y + 6) withAttributes:legAft];

    // Before (unaligned comb teeth) dashed coral line
    CGContextSaveGState(ctx);
    CGFloat dash[2] = {4.0, 3.0};
    CGContextSetLineDash(ctx, 0, dash, 2);
    CGContextSetRGBStrokeColor(ctx, 1.0, 0.45, 0.38, 0.85);
    CGContextSetLineWidth(ctx, 1.5);
    for (size_t b = 0; b < phase_match::kUiSpecBands; ++b) {
        CGFloat px = p2L + (static_cast<CGFloat>(b) / (phase_match::kUiSpecBands - 1)) * p2W;
        CGFloat py = dbToY(t.spec_before_db[b]);
        if (b == 0) CGContextMoveToPoint(ctx, px, py);
        else CGContextAddLineToPoint(ctx, px, py);
    }
    CGContextStrokePath(ctx);
    CGContextRestoreGState(ctx);

    // After (phase-locked wall) translucent fill + crisp cyan stroke
    CGFloat y0 = dbToY(0.0);
    CGContextSaveGState(ctx);
    CGContextBeginPath(ctx);
    CGContextMoveToPoint(ctx, p2L, y0);
    for (size_t b = 0; b < phase_match::kUiSpecBands; ++b) {
        CGFloat px = p2L + (static_cast<CGFloat>(b) / (phase_match::kUiSpecBands - 1)) * p2W;
        CGFloat py = dbToY(t.spec_after_db[b]);
        CGContextAddLineToPoint(ctx, px, py);
    }
    CGContextAddLineToPoint(ctx, p2L + p2W, y0);
    CGContextClosePath(ctx);
    CGContextSetRGBFillColor(ctx, 0.0, 0.88, 1.0, 0.16);
    CGContextFillPath(ctx);
    CGContextRestoreGState(ctx);

    CGContextSetRGBStrokeColor(ctx, 0.0, 0.90, 1.0, 1.0);
    CGContextSetLineWidth(ctx, 2.0);
    for (size_t b = 0; b < phase_match::kUiSpecBands; ++b) {
        CGFloat px = p2L + (static_cast<CGFloat>(b) / (phase_match::kUiSpecBands - 1)) * p2W;
        CGFloat py = dbToY(t.spec_after_db[b]);
        if (b == 0) CGContextMoveToPoint(ctx, px, py);
        else CGContextAddLineToPoint(ctx, px, py);
    }
    CGContextStrokePath(ctx);
}

@end

@interface PhaseMatchMainView : NSView {
@public
    phase_match::PluginUiBridge* bridge;
    PhaseMatchCanvasView* canvas;
    NSTextField* metricsLabel;
    NSTextField* statusLabel;
    NSButton* btnMode;
    NSButton* btnMonitor;
    NSButton* btnBypass;
    NSButton* btnDynPhase;
    NSButton* btnPolarity;
    NSButton* btnFreeze;
    NSButton* btnLoadRef;
    NSSlider* slMaxDelay;
    NSSlider* slPhaseStr;
    NSTextField* lblMaxDelay;
    NSTextField* lblPhaseStr;
    NSTimer* timer;
}
- (void)refreshFromBridge;
- (void)stopTimer;
@end

@implementation PhaseMatchMainView

- (BOOL)isFlipped {
    return YES;
}

- (instancetype)initWithFrame:(NSRect)frame bridge:(phase_match::PluginUiBridge*)br {
    self = [super initWithFrame:frame];
    if (!self) return nil;
    bridge = br;
    self.wantsLayer = YES;
    self.layer.backgroundColor = [NSColor colorWithRed:0.035 green:0.043 blue:0.060 alpha:1.0].CGColor;

    NSTextField* title = [NSTextField labelWithString:@"PHASE-MATCH"];
    title.frame = NSMakeRect(14, 10, 118, 22);
    title.font = [NSFont monospacedSystemFontOfSize:13.0 weight:NSFontWeightBold];
    title.textColor = [NSColor colorWithRed:0.0 green:0.88 blue:1.0 alpha:1.0];
    [self addSubview:title];

    metricsLabel = [NSTextField labelWithString:@"DELAY +0.00ms | COH 0.00 | GAIN +0.0 -> +0.0 dB"];
    metricsLabel.frame = NSMakeRect(132, 12, 330, 20);
    metricsLabel.font = [NSFont monospacedSystemFontOfSize:10.5 weight:NSFontWeightMedium];
    metricsLabel.textColor = [NSColor colorWithRed:0.86 green:0.92 blue:0.98 alpha:1.0];
    [self addSubview:metricsLabel];

    auto makeBtn = [&](NSString* lbl, NSRect f, SEL act) -> NSButton* {
        NSButton* b = [NSButton buttonWithTitle:lbl target:self action:act];
        b.frame = f;
        b.bezelStyle = NSBezelStyleRounded;
        b.font = [NSFont systemFontOfSize:11.0 weight:NSFontWeightSemibold];
        [self addSubview:b];
        return b;
    };

    btnMode = makeBtn(@"Boom+Lav SC", NSMakeRect(466, 8, 96, 24), @selector(onToggleMode:));
    btnMonitor = makeBtn(@"Sum/Mono", NSMakeRect(564, 8, 76, 24), @selector(onToggleMonitor:));
    btnBypass = makeBtn(@"Byp", NSMakeRect(642, 8, 30, 24), @selector(onToggleBypass:));

    // Dual FabFilter-caliber live plot canvas
    canvas = [[PhaseMatchCanvasView alloc] initWithFrame:NSMakeRect(6, 40, kWinW - 12, 224)];
    canvas->bridge = bridge;
    [self addSubview:canvas];

    // Row 1 controls: Max Delay slider + Phase Strength slider + Dynamic Phase toggle
    NSTextField* n1 = [NSTextField labelWithString:@"Max Delay"];
    n1.frame = NSMakeRect(16, 274, 90, 16);
    n1.font = [NSFont systemFontOfSize:11.0 weight:NSFontWeightMedium];
    n1.textColor = [NSColor colorWithRed:0.65 green:0.74 blue:0.86 alpha:1.0];
    [self addSubview:n1];

    lblMaxDelay = [NSTextField labelWithString:@"25.0 ms"];
    lblMaxDelay.frame = NSMakeRect(136, 274, 70, 16);
    lblMaxDelay.alignment = NSTextAlignmentRight;
    lblMaxDelay.font = [NSFont monospacedSystemFontOfSize:11.0 weight:NSFontWeightMedium];
    lblMaxDelay.textColor = [NSColor colorWithRed:0.93 green:0.96 blue:1.0 alpha:1.0];
    [self addSubview:lblMaxDelay];

    slMaxDelay = [NSSlider sliderWithValue:25.0 minValue:1.0 maxValue:30.0 target:self action:@selector(onSlider:)];
    slMaxDelay.frame = NSMakeRect(16, 294, 192, 20);
    slMaxDelay.tag = phase_match::kParamMaxDelayMs;
    [self addSubview:slMaxDelay];

    NSTextField* n2 = [NSTextField labelWithString:@"Spectral Phase"];
    n2.frame = NSMakeRect(228, 274, 100, 16);
    n2.font = [NSFont systemFontOfSize:11.0 weight:NSFontWeightMedium];
    n2.textColor = [NSColor colorWithRed:0.65 green:0.74 blue:0.86 alpha:1.0];
    [self addSubview:n2];

    lblPhaseStr = [NSTextField labelWithString:@"100%"];
    lblPhaseStr.frame = NSMakeRect(348, 274, 70, 16);
    lblPhaseStr.alignment = NSTextAlignmentRight;
    lblPhaseStr.font = [NSFont monospacedSystemFontOfSize:11.0 weight:NSFontWeightMedium];
    lblPhaseStr.textColor = [NSColor colorWithRed:0.93 green:0.96 blue:1.0 alpha:1.0];
    [self addSubview:lblPhaseStr];

    slPhaseStr = [NSSlider sliderWithValue:1.0 minValue:0.0 maxValue:1.0 target:self action:@selector(onSlider:)];
    slPhaseStr.frame = NSMakeRect(228, 294, 192, 20);
    slPhaseStr.tag = phase_match::kParamPhaseStrength;
    [self addSubview:slPhaseStr];

    btnDynPhase = makeBtn(@"Dyn Phase: ON", NSMakeRect(436, 286, 114, 26), @selector(onToggleDynPhase:));
    btnPolarity = makeBtn(@"Pol: Auto", NSMakeRect(554, 286, 112, 26), @selector(onCyclePolarity:));

    // Bottom status bar + Freeze & ARA Ref WAV
    statusLabel = [NSTextField labelWithString:@"Ready"];
    statusLabel.frame = NSMakeRect(16, 354, 468, 20);
    statusLabel.font = [NSFont monospacedSystemFontOfSize:10.5 weight:NSFontWeightRegular];
    statusLabel.textColor = [NSColor colorWithRed:0.55 green:0.65 blue:0.79 alpha:1.0];
    [self addSubview:statusLabel];

    btnFreeze = makeBtn(@"Freeze", NSMakeRect(496, 350, 74, 24), @selector(onToggleFreeze:));
    btnLoadRef = makeBtn(@"ARA Ref WAV", NSMakeRect(574, 350, 92, 24), @selector(onLoadRef:));

    [self refreshFromBridge];
    timer = [NSTimer scheduledTimerWithTimeInterval:0.06 target:self selector:@selector(refreshFromBridge)
                                           userInfo:nil repeats:YES];
    return self;
}

- (void)stopTimer {
    if (timer) {
        [timer invalidate];
        timer = nil;
    }
    bridge = nullptr;
    if (canvas) canvas->bridge = nullptr;
}

- (void)dealloc {
    [self stopTimer];
}

- (void)onSlider:(NSSlider*)sender {
    if (!bridge) return;
    bridge->ui_set_param(static_cast<uint32_t>(sender.tag), sender.doubleValue);
    [self refreshFromBridge];
}

- (void)onToggleMode:(id)sender {
    (void)sender;
    if (!bridge) return;
    auto p = bridge->get_params_snapshot();
    bridge->ui_set_param(phase_match::kParamMode, p.mode >= 0.5 ? 0.0 : 1.0);
    [self refreshFromBridge];
}

- (void)onToggleMonitor:(id)sender {
    (void)sender;
    if (!bridge) return;
    auto p = bridge->get_params_snapshot();
    bridge->ui_set_param(phase_match::kParamMonitor, p.monitor >= 0.5 ? 0.0 : 1.0);
    [self refreshFromBridge];
}

- (void)onToggleBypass:(id)sender {
    (void)sender;
    if (!bridge) return;
    auto p = bridge->get_params_snapshot();
    bridge->ui_set_param(phase_match::kParamBypass, p.bypass >= 0.5 ? 0.0 : 1.0);
    [self refreshFromBridge];
}

- (void)onToggleDynPhase:(id)sender {
    (void)sender;
    if (!bridge) return;
    auto p = bridge->get_params_snapshot();
    bridge->ui_set_param(phase_match::kParamDynamicPhase, p.dynamic_phase >= 0.5 ? 0.0 : 1.0);
    [self refreshFromBridge];
}

- (void)onCyclePolarity:(id)sender {
    (void)sender;
    if (!bridge) return;
    auto p = bridge->get_params_snapshot();
    int cur = static_cast<int>(std::llround(p.polarity_mode));
    bridge->ui_set_param(phase_match::kParamPolarityMode, static_cast<double>((cur + 1) % 3));
    [self refreshFromBridge];
}

- (void)onToggleFreeze:(id)sender {
    (void)sender;
    if (!bridge) return;
    auto p = bridge->get_params_snapshot();
    bridge->ui_set_param(phase_match::kParamFreeze, p.freeze >= 0.5 ? 0.0 : 1.0);
    [self refreshFromBridge];
}

- (void)onLoadRef:(id)sender {
    (void)sender;
    if (!bridge) return;
    NSOpenPanel* panel = [NSOpenPanel openPanel];
    panel.canChooseFiles = YES;
    panel.canChooseDirectories = NO;
    panel.allowsMultipleSelection = NO;
    if ([panel runModal] == NSModalResponseOK && panel.URL) {
        const char* utf8 = panel.URL.path.UTF8String;
        if (utf8 && *utf8 != '\0') {
            bridge->ui_load_ara_ref_wav(std::string(utf8));
            [self refreshFromBridge];
        }
    }
}

- (void)refreshFromBridge {
    if (!bridge) return;
    auto p = bridge->get_params_snapshot();
    auto t = bridge->get_telemetry_snapshot();

    slMaxDelay.doubleValue = p.max_delay_ms;
    slPhaseStr.doubleValue = p.phase_strength;
    char buf[96];
    std::snprintf(buf, sizeof(buf), "%.1f ms", p.max_delay_ms);
    lblMaxDelay.stringValue = [NSString stringWithUTF8String:buf];
    std::snprintf(buf, sizeof(buf), "%.0f%%", p.phase_strength * 100.0);
    lblPhaseStr.stringValue = [NSString stringWithUTF8String:buf];

    btnMode.title = (p.mode >= 0.5) ? @"Stereo Azimuth" : @"Boom+Lav SC";
    btnMonitor.title = (p.monitor >= 0.5) ? @"Sum: ON" : @"Sum/Mono";
    btnBypass.title = (p.bypass >= 0.5) ? @"OFF" : @"Byp";
    btnDynPhase.title = (p.dynamic_phase >= 0.5) ? @"Dyn Phase: ON" : @"Global Phase";
    int pm = static_cast<int>(std::llround(p.polarity_mode));
    btnPolarity.title = (pm == 1) ? @"Pol: Lock +1" : ((pm == 2) ? @"Pol: Lock -1" : @"Pol: Auto");
    btnFreeze.title = (p.freeze >= 0.5) ? @"Frozen" : @"Freeze";

    std::snprintf(buf, sizeof(buf), "DELAY %+.2fms | COH %.2f | GAIN %+.1f->%+.1fdB | PHI %.0fdeg",
                  t.delay_ms, t.coherence, t.sum_gain_before_db, t.sum_gain_after_db, t.dynamic_phase_drift_deg);
    metricsLabel.stringValue = [NSString stringWithUTF8String:buf];
    statusLabel.stringValue = [NSString stringWithUTF8String:bridge->ui_status_text().c_str()];
    [canvas setNeedsDisplay:YES];
}

@end

namespace phase_match {

struct NativeGuiHandle {
    PhaseMatchMainView* view = nil;
};

NativeGuiHandle* create_native_gui(PluginUiBridge* bridge) {
    auto* h = new NativeGuiHandle();
    h->view = [[PhaseMatchMainView alloc] initWithFrame:NSMakeRect(0, 0, kWinW, kWinH) bridge:bridge];
    return h;
}

void destroy_native_gui(NativeGuiHandle* h) {
    if (!h) return;
    if (h->view) {
        [h->view stopTimer];
        [h->view removeFromSuperview];
        h->view = nil;
    }
    delete h;
}

bool native_gui_set_parent(NativeGuiHandle* h, const clap_window_t* window) {
    if (!h || !h->view || !window || !window->cocoa) return false;
    NSView* parent = (__bridge NSView*)window->cocoa;
    [parent addSubview:h->view];
    return true;
}

bool native_gui_show(NativeGuiHandle* h) {
    if (!h || !h->view) return false;
    h->view.hidden = NO;
    return true;
}

bool native_gui_hide(NativeGuiHandle* h) {
    if (!h || !h->view) return false;
    h->view.hidden = YES;
    return true;
}

bool native_gui_get_size(NativeGuiHandle*, uint32_t* width, uint32_t* height) {
    if (width) *width = static_cast<uint32_t>(kWinW);
    if (height) *height = static_cast<uint32_t>(kWinH);
    return true;
}

}  // namespace phase_match

#endif  // __APPLE__
