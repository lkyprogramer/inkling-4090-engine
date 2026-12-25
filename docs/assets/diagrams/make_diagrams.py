#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Synthetic Minds LTD
"""Generate static SVG architecture and benchmark diagrams for inkling-4090-engine docs.
Pure Python standard library only.
Usage: python3 -IB docs/assets/diagrams/make_diagrams.py [output_dir]
"""
import math
import os
import sys

out = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
os.makedirs(out, exist_ok=True)

INK, INK2, GRID, SURF = '#191919', '#5f6773', '#e5e8ec', '#ffffff'
BLUE, ORANGE, AQUA, YELLOW, SLATE, PURPLE, GREEN = (
    '#257de0', '#f47230', '#00b894', '#f2a600', '#5c6c7d', '#6c5ce7', '#009e73'
)
FONT = "system-ui,-apple-system,'Segoe UI',Roboto,Helvetica,Arial,sans-serif"


def esc(s):
    return str(s).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')


def T(x, y, s, size=13, fill=INK, anchor='start', weight=400, mono=False):
    ff = ' font-family="ui-monospace,SFMono-Regular,Menlo,Consolas,monospace"' if mono else ''
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" '
        f'text-anchor="{anchor}" font-weight="{weight}"{ff}>{esc(s)}</text>'
    )


def L(x1, y1, x2, y2, c=GRID, w=1, dash=''):
    da = f' stroke-dasharray="{dash}"' if dash else ''
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{c}" stroke-width="{w}"{da}/>'


def R(x, y, w, h, fill, rx=0, stroke='', sw=1):
    st = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ''
    rc = f' rx="{rx}"' if rx else ''
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(0.0, w):.1f}" height="{max(0.0, h):.1f}" fill="{fill}"{rc}{st}/>'


def dot(x, y, c, r=4.5):
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{c}" stroke="{SURF}" stroke-width="1.8"/>'


def arrow_h(x1, x2, y, c=SLATE, w=1.8, dash=''):
    d = 1 if x2 >= x1 else -1
    tip = f'<polygon points="{x2:.1f},{y:.1f} {x2-7*d:.1f},{y-4:.1f} {x2-7*d:.1f},{y+4:.1f}" fill="{c}"/>'
    return L(x1, y, x2 - 5 * d, y, c, w, dash) + tip


def arrow_v(x, y1, y2, c=SLATE, w=1.8):
    d = 1 if y2 >= y1 else -1
    tip = f'<polygon points="{x:.1f},{y2:.1f} {x-4:.1f},{y2-7*d:.1f} {x+4:.1f},{y2-7*d:.1f}" fill="{c}"/>'
    return L(x, y1, x, y2 - 5 * d, c, w) + tip


def hbar(x0, x1, y, h, c):
    r = min(4.0, abs(x1 - x0) / 2.0, h / 2.0)
    if abs(x1 - x0) < 1.0:
        return R(min(x0, x1), y, max(1.0, abs(x1 - x0)), h, c)
    return f'<path d="M{x0:.1f},{y:.1f}H{x1-r:.1f}q{r},0 {r},{r}V{y+h-r:.1f}q0,{r} -{r},{r}H{x0:.1f}Z" fill="{c}"/>'


def save(name, w, h, title, desc, body):
    s = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'role="img" font-family="{FONT}">'
        f'<title>{esc(title)}</title><desc>{esc(desc)}</desc>'
        f'<rect width="{w}" height="{h}" fill="{SURF}"/>'
        + ''.join(body)
        + '</svg>\n'
    )
    open(os.path.join(out, name), 'w', encoding='utf-8').write(s)


# ===========================================================================
# Diagram 1: Dual-Pool Memory Budget & CUDA VMM 2 MiB BlockPool Architecture
# ===========================================================================
W, H, l, r = 900, 388, 208, 58
XV = lambda mib: l + mib / 24564.0 * (W - l - r)
g = [
    T(18, 26, 'Qwen4-35B-A3B Dual-Pool Memory Architecture on a Single 24 GiB RTX 4090', 16, weight=600),
    T(18, 46, 'PCIe Gen3 x16 (~8.1 GB/s) requires all per-token weights in VRAM; 62.46 GiB no-swap host coordinates page cache & pinned L2 park', 11.8, INK2),
    T(18, 76, 'A. Device VRAM Evolution (24,564 MiB ceiling, 206,848-token active capacity)', 12.5, INK, weight=600),
]
for mib in (0, 5000, 10000, 15000, 20000, 24564):
    stroke = ORANGE if mib == 24564 else ('#bdbdbd' if mib == 0 else GRID)
    g += [
        L(XV(mib), 86, XV(mib), 224, stroke, 1.3 if mib == 24564 else 1, '4,3' if mib == 24564 else ''),
        T(XV(mib), 238, '24,564 MiB' if mib == 24564 else f'{mib:,}', 11, ORANGE if mib == 24564 else INK2, 'middle', 600 if mib == 24564 else 400),
    ]

vram_rows = [
    ('R0 Reference (NVFP4+BF16)', 'Short prefill peak 23,894 MiB', [
        (22671, SLATE, 'Trunk weights 22.14 GiB (22,671 MiB)'),
        (1223, YELLOW, ''),
        (670, '#edf2f7', ''),
    ]),
    ('First Deploy (H-S, IQ3_S+Q8)', '200K + DFlash2, 4,610 MiB free', [
        (16434, BLUE, 'IQ3_S experts + Q8 dense & draft (16,434)'),
        (2494, AQUA, '2,494'),
        (1026, YELLOW, ''),
        (4610, '#e6f7f2', '4,610 free'),
    ]),
    ('Preset qwen4-rtx4090@1', 'CUDA VMM 2 MiB BlockPool', [
        (17669, BLUE, '6-bit dense & draft + IQ3_S experts + workspace (~17,669)'),
        (232, PURPLE, ''),
        (5120, AQUA, 'VMM KV Pool 5,120'),
        (1543, '#e6f7f2', '1,543'),
    ]),
]
for idx, (title, sub, segs) in enumerate(vram_rows):
    y = 94 + idx * 43
    g += [T(l - 10, y + 13, title, 12, INK, 'end', 600), T(l - 10, y + 27, sub, 10.5, INK2, 'end')]
    cur = 0
    for val, col, txt in segs:
        x0, x1 = XV(cur), XV(cur + val)
        g.append(R(x0, y + 2, max(1.0, x1 - x0 - 1.2), 26, col, 2, '#c8d0d8' if col.startswith('#e') else '', 0.8))
        if txt:
            tc = INK if col.startswith('#e') else SURF
            g.append(T((x0 + x1) / 2, y + 19, txt, 10.6, tc, 'middle', 600 if tc == SURF else 500))
        cur += val

g.append(T(18, 268, 'B. Host Physical RAM Layout (62.46 GiB, no swap — page cache vs page-locked pool guardrail)', 12.5, INK, weight=600))
XH = lambda gib: l + gib / 62.46 * (W - l - r)
for gib in (0, 20, 40, 62.46):
    stroke = ORANGE if gib > 60 else ('#bdbdbd' if gib == 0 else GRID)
    g += [
        L(XH(gib), 278, XH(gib), 322, stroke, 1.3 if gib > 60 else 1, '4,3' if gib > 60 else ''),
        T(XH(gib), 336, '62.46 GiB' if gib > 60 else f'{gib:.0f} GiB', 11, ORANGE if gib > 60 else INK2, 'middle', 600 if gib > 60 else 400),
    ]
host_segs = [
    (20.02, BLUE, 'PLE + embeddings (20.0 GiB)'),
    (18.0, SLATE, 'Shard page cache (15–22 GiB)'),
    (14.5, AQUA, 'Checkpoints + L2 pool'),
    (9.94, '#edf2f7', 'OS margin'),
]
y = 286
g += [T(l - 10, y + 13, 'Host RAM Budget', 12, INK, 'end', 600), T(l - 10, y + 27, '256 MiB lazy pinned chunks', 10.5, INK2, 'end')]
cur = 0.0
for val, col, txt in host_segs:
    x0, x1 = XH(cur), XH(cur + val)
    g.append(R(x0, y + 2, max(1.0, x1 - x0 - 1.5), 26, col, 2, '#c8d0d8' if col.startswith('#e') else '', 0.8))
    tc = INK if col.startswith('#e') else SURF
    g.append(T((x0 + x1) / 2, y + 19, txt, 10.5, tc, 'middle', 600 if tc == SURF else 500))
    cur += val
g += [
    T(18, 358, 'H-S 2,494 MiB = single-session state; Yellow = tmax 4,096 workspace (1,026 MiB); Purple = 4-slot CUDA graphs (232 MiB).', 10.8, INK2),
    T(18, 374, 'Host guardrail: MemAvailable >= floor + host_table_bytes prevents pinned L2 chunks from evicting the 20 GiB PLE page cache (71 vs 706 ms/req).', 10.8, ORANGE, weight=600),
]
save('qwen4_dual_pool_vmm.svg', W, H, 'Qwen4 Dual-Pool Memory Budget and CUDA VMM BlockPool', '24,564 MiB VRAM three-stage budget and 62.46 GiB no-swap host layout', g)


# ===========================================================================
# Diagram 2: 204,800-Token Cold Prefill Trajectory & Verify Row-Width Scaling
# ===========================================================================
W, H = 900, 372
g = [
    T(18, 26, 'sm_89 Kernel Trajectory: 204.8K Cold Prefill (Left) & Verify Row-Width Scaling (Right)', 16, weight=600),
    T(18, 46, 'Left: 204,800-token cold prefill 127.3 s -> 54.7 s -> 17.5 s CLI (16.19 s HTTP); Right: 200K single-verify cost vs total rows T', 11.8, INK2),
]
ll, lr, lt, lb = 52, 460, 88, 304
p_pre = [('M2a 128', 127.3), ('tmax 512', 89.0), ('IQ3_S 1K', 57.9)]
p_gate = [('Base', 54.7), ('P2b', 31.3), ('P4', 26.2), ('P6b', 23.06), ('P7', 20.06), ('P8', 18.48), ('P12', 17.49)]
p_all = p_pre + p_gate
XP = lambda i: ll + 20 + i * (lr - ll - 40) / (len(p_all) - 1)
YP = lambda s: lt + (140.0 - s) / 140.0 * (lb - lt)
div_p = (XP(2) + XP(3)) / 2
g += [
    T(ll - 6, 72, 'A. 204,800-Token Cold Prefill Latency (seconds)', 12.5, INK, weight=600),
    R(ll, lt, div_p - ll, lb - lt, '#f7f9fb'),
    L(div_p, lt, div_p, lb, '#c8c8c8', 1, '4,3'),
]
for v in (0, 40, 80, 120):
    g += [L(ll, YP(v), lr, YP(v), '#bdbdbd' if v == 0 else GRID), T(ll - 8, YP(v) + 4, str(v), 10.8, INK2, 'end')]
g.append('<polyline fill="none" stroke="%s" stroke-width="1.9" stroke-dasharray="4,3" points="%s"/>' % (
    SLATE, ' '.join(f'{XP(i):.1f},{YP(v):.1f}' for i, (_, v) in enumerate(p_all[:4]))))
g.append('<polyline fill="none" stroke="%s" stroke-width="2.3" stroke-linejoin="round" points="%s"/>' % (
    BLUE, ' '.join(f'{XP(i+3):.1f},{YP(v):.1f}' for i, (_, v) in enumerate(p_gate))))
for i, (nm, v) in enumerate(p_all):
    g.append(dot(XP(i), YP(v), SLATE if i < 3 else BLUE, 4.2))
    dy_lbl = 31 if i == 1 else 17
    g.append(T(XP(i), lb + dy_lbl, nm, 10.2, SLATE if i < 3 else INK2, 'middle'))
for idx, dx, dy, anc, col in [
    (0, 8, 4, 'start', SLATE), (1, 8, -4, 'start', SLATE), (2, -6, -9, 'end', SLATE),
    (3, 6, -8, 'start', INK), (4, 0, -10, 'middle', INK), (5, 0, -10, 'middle', INK),
    (7, 0, -10, 'middle', INK), (9, 0, -10, 'middle', BLUE),
]:
    g.append(T(XP(idx) + dx, YP(p_all[idx][1]) + dy, f'{p_all[idx][1]:.1f}', 11, col, anc, 600))
g += [
    T(XP(4) - 6, YP(31.3) + 21, '-42.8% (8 rewrites)', 10, BLUE, 'middle'),
    T(XP(7) + 4, YP(20.06) - 24, 'ncu: -68% redundant reads', 10, BLUE, 'middle'),
    T(lr - 4, lt + 16, 'HTTP cold TTFT: 16.19 s (12.6K tok/s)', 10.5, INK2, 'end'),
]

rl, rr = 524, 868
XW = lambda i: rl + 22 + i * (rr - rl - 44) / 4.0
YW = lambda ms: lt + (25.0 - ms) / 25.0 * (lb - lt)
g.append(T(rl - 8, 72, 'B. 200K Single-Verify Latency vs Row Width T (ms)', 12.5, INK, weight=600))
for ms in (0, 5, 10, 15, 20, 25):
    g += [L(rl, YW(ms), rr, YW(ms), '#bdbdbd' if ms == 0 else GRID), T(rl - 8, YW(ms) + 4, str(ms), 10.8, INK2, 'end')]
for idx, lbl in enumerate(['T=1', 'T=4', 'T=8 (1 sess)', 'T=8 (4 sess)', 'T=9–16']):
    g.append(T(XW(idx), lb + 17, lbl, 10.6, ORANGE if idx == 4 else INK2, 'middle', 600 if idx == 4 else 400))

base_w = [(0, 6.12), (1, 9.62), (2, 13.57)]
g.append('<polyline fill="none" stroke="%s" stroke-width="1.8" stroke-dasharray="4,3" points="%s"/>' % (
    SLATE, ' '.join(f'{XW(i):.1f},{YW(v):.1f}' for i, v in base_w)))
for i, v in base_w:
    g += [dot(XW(i), YW(v), SLATE, 3.8), T(XW(i), YW(v) - 8, f'{v:.2f}', 10.8, SLATE, 'middle')]
g.append(T(XW(1) - 10, YW(13.2), 'Pre-TC (+1.06 ms/row)', 10.2, SLATE, 'middle'))

opt_w = [(0, 4.85), (2, 8.10), (3, 8.52)]
g.append('<polyline fill="none" stroke="%s" stroke-width="2.3" points="%s"/>' % (
    BLUE, ' '.join(f'{XW(i):.1f},{YW(v):.1f}' for i, v in opt_w)))
g.append(L(XW(3), YW(8.52), XW(4), YW(22.75), ORANGE, 2.0, '4,3'))
for i, v in opt_w:
    g += [dot(XW(i), YW(v), BLUE, 4.4), T(XW(i), YW(v) + 16, f'{v:.2f}', 11, BLUE, 'middle', 600)]
g += [
    dot(XW(4), YW(22.75), ORANGE, 5.0),
    T(XW(4), YW(22.75) - 10, '22.3–23.2 ms', 11, ORANGE, 'end', 600),
    T(XW(3) + 26, YW(18.0), '~2.7x cliff > 8 rows', 10.2, ORANGE, 'end', 600),
    T(XW(3) + 26, YW(15.8), '(MERGE capped at 8)', 10.0, ORANGE, 'end'),
    T((XW(2) + XW(3)) / 2, YW(8.10) + 31, '4-session merge costs only +5.2%', 10.4, BLUE, 'middle'),
    T(18, 356, 'Early R0 without multi-row weight sharing took 29.7 ms at T=8; tensor-core Q6 + HC mix + cp.async pipelining cut T=8 to ~8.1 ms.', 10.8, INK2),
]
save('qwen4_prefill_and_verify.svg', W, H, 'Qwen4 204.8K Cold Prefill Trajectory and 200K Verify Row Scaling', 'Prefill drops from 127.3s to 17.5s; 200K verify scales gently up to 8 rows (8.10-8.52 ms) before jumping to 22.3-23.2 ms above 8 rows', g)


# ===========================================================================
# Diagram 3: Zero-Snapshot Lazy Recurrent Commit & Multi-Session Merged Verify
# ===========================================================================
W, H = 900, 336
g = [
    T(18, 26, 'Zero-Snapshot Lazy Recurrent Commit & Base-Offset Merged Verify (ASTRAL_Q4_LAZY + MERGE=8)', 16, weight=600),
    T(18, 46, 'Eliminates ~104 MiB pre-verify snapshots & rollback passes while sharing one captured CUDA graph across up to 4 VMM StateSlots', 11.8, INK2),
    R(18, 68, 254, 224, '#f7f9fc', 6, '#cfd7e3', 1.2),
    T(30, 90, '1. Per-Launch Row Table (tab)', 12.5, INK, weight=600),
    T(30, 108, 'Up to 8 rows across 1–4 StateSlots:', 11, INK2),
    R(30, 120, 230, 34, '#e7f1fd', 4, BLUE, 1),
    T(40, 135, 'Rows 0..3: Main Session (Slot A)', 11, BLUE, weight=600),
    T(40, 148, 'base_A + Unmade(nth-1, k0..k0+k)', 10, INK2, mono=True),
    R(30, 162, 230, 34, '#e6f7f2', 4, AQUA, 1),
    T(40, 177, 'Rows 4..5: Subagent 1 (Slot B)', 11, GREEN, weight=600),
    T(40, 190, 'base_B + Unmade(nth-1, k0..k0+k)', 10, INK2, mono=True),
    R(30, 204, 230, 34, '#e6f7f2', 4, AQUA, 1),
    T(40, 219, 'Rows 6..7: Subagent 2 (Slot C)', 11, GREEN, weight=600),
    T(40, 232, 'base_C + Unmade(nth-1, k0..k0+k)', 10, INK2, mono=True),
    T(30, 260, 'Graph addresses never change:', 10.8, INK, weight=600),
    T(30, 276, 'ptr = tab[seg].base + buf_offset', 10.5, SLATE, mono=True),
    arrow_h(272, 308, 180, BLUE, 2.0),
    R(308, 68, 314, 224, '#ffffff', 6, BLUE, 1.6),
    T(322, 90, '2. Single Captured Verify Graph (<= 8 rows)', 12.5, BLUE, weight=600),
    R(322, 104, 286, 52, '#fff5ed', 4, ORANGE, 1),
    T(332, 122, 'Step A: Apply Accepted Rows of Round n-1', 11.2, ORANGE, weight=600),
    T(332, 139, 'Reads LazyRec[last^1] -> commits exact kept prefix', 10.4, INK2),
    T(332, 151, "into each slot's GDN (30x) & PLE conv state", 10.4, INK2),
    arrow_v(465, 156, 172, SLATE, 1.6),
    R(322, 172, 286, 66, '#eef5ff', 4, BLUE, 1),
    T(332, 190, 'Step B: Evaluate Current Anchor + Drafts', 11.2, BLUE, weight=600),
    T(332, 206, 'Shared weights read once for all <= 8 rows;', 10.4, INK2),
    T(332, 220, 'GDN & PLE states are NOT overwritten in place;', 10.4, INK2),
    T(332, 233, 'prepared rows written to LazyRec[last]', 10.4, INK2),
    T(322, 260, 'Fused launches (IDX + GDN + ATTN_FUSE):', 10.5, INK, weight=600),
    T(322, 276, '7.512 -> 7.366 ms/round (-1.94%, bit-identical)', 10.6, GREEN, weight=600),
    arrow_h(622, 658, 180, BLUE, 2.0),
    R(658, 68, 224, 224, '#f7f9fc', 6, '#cfd7e3', 1.2),
    T(670, 90, '3. O(1) Commit & Draft', 12.5, INK, weight=600),
    R(670, 106, 200, 52, '#e6f7f2', 4, AQUA, 1),
    T(680, 124, 'GPU Accept / Residual Sample', 11, GREEN, weight=600),
    T(680, 140, 'Records Unmade { nth, k0, k }', 10.3, INK2, mono=True),
    T(680, 152, '0 bytes copied on rejection!', 10.4, GREEN, weight=600),
    R(670, 168, 200, 56, '#f1eeff', 4, PURPLE, 1),
    T(680, 186, '6-bit Tensor-Core DFlash2', 11, PURPLE, weight=600),
    T(680, 202, '64K vocab head + parallel ctx', 10.3, INK2),
    T(680, 216, '1.05 -> 0.70 ms per proposal', 10.4, PURPLE, weight=600),
    T(670, 248, 'Main session speed (1/2/3 bg):', 10.8, INK, weight=600),
    T(670, 264, 'Turn-by-turn: 0.65 / 0.64 / 0.63', 10.5, INK2),
    T(670, 280, 'Merged verify: 0.91 / 0.81 / 0.82', 10.8, BLUE, weight=600),
    T(18, 318, 'Bit-exact invariant: non-verify readers call Session::settle() first; Lazy produces identical bits to snapshot + CommitMode::StateOnly.', 10.8, INK2),
]
save('qwen4_lazy_merged_verify.svg', W, H, 'Zero-Snapshot Lazy Recurrent Commit and Multi-Conversation Merged Verify', 'LazyRec ring defers GDN and PLE state updates until acceptance is known, while base-offset indirection merges up to 4 conversations into 1 verify graph', g)


# ===========================================================================
# Diagram 4: 200K Coding Agent First-Token & Switch Latency Ladder (Log Scale)
# ===========================================================================
rows = [
    ('Cold 204.8K HTTP request (full prefill)', 16190.0, SLATE, '12.6K tok/s, no reusable prefix'),
    ('Subagent re-entry without host tier (recomputed)', 1595.0, SLATE, 'VRAM park evicted -> cold recompute'),
    ('200K deep history edit (8,192-tok grid checkpoint)', 1138.0, BLUE, 'vs 19,149 ms without checkpoints (-94%)'),
    ('Subagent re-entry from L2 pinned host arena', 135.0, BLUE, 'Lazy D2H demotion + async H2D restore'),
    ('200K user-question edit (end-256 + split)', 108.0, AQUA, 'Intra-tail split >= 64K (was 292 ms)'),
    ('200K last-turn rewrite (prompt-end checkpoint)', 89.0, AQUA, 'vs 663 ms with 8K grid alone'),
    ('New session hitting PREFIX_FIRST tool anchor', 78.0, AQUA, 'Before cwd turn; misses 111 -> 8 / 360'),
    ('200K tool-result append (long-text tok cache)', 53.0, GREEN, 'vs 379 ms uncached tokenization (-86%)'),
    ('Active conversation switch in VMM BlockPool', 0.75, PURPLE, 'Zero-copy slot swap (was 15–46 ms copy)'),
]
W, H, l, r, t = 920, 360, 308, 282, 74
lmin, lmax = math.log10(0.4), math.log10(25000.0)
XL = lambda ms: l + (math.log10(ms) - lmin) / (lmax - lmin) * (W - l - r)
g = [
    T(18, 26, '200K Coding Agent First-Token & Context-Switch Latency Ladder (Log Scale)', 16, weight=600),
    T(18, 46, 'Milliseconds (log10 axis); multi-anchor GDN checkpoints, tokenizer cache, L2 host arena & CUDA VMM zero-copy slot pool', 11.8, INK2),
]
for tick, lbl in [(1, '1 ms'), (10, '10 ms'), (100, '100 ms'), (1000, '1,000 ms'), (10000, '10,000 ms')]:
    g += [
        L(XL(tick), t - 6, XL(tick), H - 30, '#bdbdbd' if tick == 100 else GRID),
        T(XL(tick), H - 12, lbl, 11, INK2, 'middle'),
    ]
for i, (name, ms, col, note) in enumerate(rows):
    y = t + i * 28
    val_s = '0.6–0.9 ms' if ms < 1.0 else f'{int(round(ms)):,} ms'
    g += [
        T(l - 10, y + 15, name, 11.8, INK, 'end'),
        hbar(l, XL(ms), y + 2, 18, col),
        T(XL(ms) + 7, y + 15, val_s, 11.5, col if ms < 1.0 else INK, 'start', 600),
        T(W - r + 60, y + 15, note, 10.8, INK2, 'start'),
    ]
save('qwen4_agent_latency_ladder.svg', W, H, '200K Coding Agent First-Token and Session-Switch Latency Ladder', 'Spans four orders of magnitude from 16,190 ms cold 204.8K prefill down to 53 ms tool append and 0.6-0.9 ms VMM slot switching', g)

print(sorted(f for f in os.listdir(out) if f.endswith('.svg')))
