// Census + SGM stereo, integer-exact. The constants W, H, SW, SH, DD, P1, P2,
// TEX_T, OFF_A, LR, MAXC and NANB are prepended by the host (lib.rs).
//
// Exactness rules: every cost, path cost, aggregate and comparison is an
// integer. The only float arithmetic on the GPU is the bilinear remap and
// `dbest + off`; each of its operations goes through `rn()`, which XORs the
// bits with a runtime zero so the compiler can neither fuse a multiply into
// an add (FMA) nor reassociate: every op is the single IEEE-rounded op the
// CPU does. The sub-pixel division is a host-built table (exact CPU values).

struct Uni {
    zero: u32,
    nbatch: u32,
    _p0: u32,
    _p1: u32,
};

fn rn(x: f32, z: u32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ z);
}

// ---- 1. 2x2 box + bilinear remap -------------------------------------------
// gid.x: rectified pixel, gid.y: eye, gid.z: pair in batch.
@group(0) @binding(0) var<uniform> u_rect: Uni;
@group(0) @binding(1) var<storage, read> luma: array<u32>;
@group(0) @binding(2) var<storage, read> remap_idx: array<u32>;
@group(0) @binding(3) var<storage, read> remap_w: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> rect: array<u32>;

fn luma_at(base: u32, i: u32) -> u32 {
    let j = base + i;
    return (luma[j >> 2u] >> ((j & 3u) * 8u)) & 0xffu;
}

fn half_at(base: u32, i: u32) -> u32 {
    let hw = SW / 2u;
    let xh = i % hw;
    let yh = i / hw;
    let r0 = 2u * yh * SW + 2u * xh;
    let s = luma_at(base, r0) + luma_at(base, r0 + 1u) + luma_at(base, r0 + SW) + luma_at(base, r0 + SW + 1u);
    return (s + 2u) >> 2u;
}

@compute @workgroup_size(64)
fn rectify(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= W * H) { return; }
    let eye = gid.y;
    let b = gid.z;
    let z = u_rect.zero;
    let o = (b * 2u + eye) * W * H + i;
    let idx = remap_idx[eye * W * H + i];
    if (idx == 0xffffffffu) {
        rect[o] = 0u;
        return;
    }
    let wt = remap_w[eye * W * H + i]; // fx, 1-fx, fy, 1-fy
    let base = (b * 2u + eye) * SW * SH;
    let hw = SW / 2u;
    let s00 = f32(half_at(base, idx));
    let s01 = f32(half_at(base, idx + 1u));
    let s10 = f32(half_at(base, idx + hw));
    let s11 = f32(half_at(base, idx + hw + 1u));
    let a = rn(rn(s00 * wt.y, z) + rn(s01 * wt.x, z), z);
    let bb = rn(rn(s10 * wt.y, z) + rn(s11 * wt.x, z), z);
    let v = rn(rn(rn(a * wt.w, z) + rn(bb * wt.z, z), z) + 0.5, z);
    rect[o] = min(u32(v), 255u);
}

// ---- 2. census (both eyes) + texture gate (left) ---------------------------
@group(0) @binding(0) var<storage, read> c_rect: array<u32>;
@group(0) @binding(1) var<storage, read_write> census: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read_write> tex_ok: array<u32>;

fn img(base: u32, x: i32, y: i32) -> u32 {
    let xx = u32(clamp(x, 0, i32(W) - 1));
    let yy = u32(clamp(y, 0, i32(H) - 1));
    return c_rect[base + yy * W + xx];
}

@compute @workgroup_size(64)
fn census_tex(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= W * H) { return; }
    let eye = gid.y;
    let b = gid.z;
    let base = (b * 2u + eye) * W * H;
    let x = i32(i % W);
    let y = i32(i / W);
    let c = c_rect[base + i];
    var lo = 0u;
    var hi = 0u;
    for (var dy = -2; dy <= 2; dy++) {
        for (var dx = -3; dx <= 3; dx++) {
            let bit = select(0u, 1u, img(base, x + dx, y + dy) < c);
            hi = (hi << 1u) | (lo >> 31u);
            lo = (lo << 1u) | bit;
        }
    }
    census[base + i] = vec2<u32>(lo, hi);
    if (eye == 0u) {
        var acc = 0u;
        for (var yy = max(y - 2, 0); yy <= min(y + 2, i32(H) - 1); yy++) {
            for (var xx = max(x - 3, 1); xx <= min(x + 3, i32(W) - 2); xx++) {
                let p = c_rect[base + u32(yy) * W + u32(xx + 1)];
                let m = c_rect[base + u32(yy) * W + u32(xx - 1)];
                acc += select(m - p, p - m, p >= m);
            }
        }
        tex_ok[b * W * H + i] = select(0u, 1u, acc >= TEX_T);
    }
}

// ---- 3. SGM: one workgroup per path line, one thread per disparity ---------
// lines[k] = (start x, start y, dx, dy). One dispatch per direction: its
// lines are disjoint, so the read-add-write into agg needs no atomics.
@group(0) @binding(0) var<storage, read> s_census: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> lines: array<vec4<i32>>;
@group(0) @binding(2) var<storage, read_write> agg_rw: array<u32>;

var<workgroup> line_wg: vec4<i32>;
var<workgroup> prev: array<array<u32, DD>, 2>;
var<workgroup> wmin: array<atomic<u32>, 3>;

const BIG: u32 = 0x7fffffffu;

@compute @workgroup_size(DD)
fn sgm(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) d: u32) {
    let b = wid.y;
    if (d == 0u) {
        line_wg = lines[wid.x];
        atomicStore(&wmin[0], BIG);
        atomicStore(&wmin[1], BIG);
        atomicStore(&wmin[2], BIG);
    }
    let ln = workgroupUniformLoad(&line_wg);
    var x = ln.x;
    var y = ln.y;
    let base_l = (b * 2u) * W * H;
    let base_r = (b * 2u + 1u) * W * H;
    var k = 0u;
    var minp = 0u;
    loop {
        if (x < 0 || x >= i32(W) || y < 0 || y >= i32(H)) { break; }
        let row = u32(y) * W;
        var c = MAXC;
        if (d <= u32(x)) {
            let cl = s_census[base_l + row + u32(x)];
            let cr = s_census[base_r + row + u32(x) - d];
            c = countOneBits(cl.x ^ cr.x) + countOneBits(cl.y ^ cr.y);
        }
        var l = c;
        if (k > 0u) {
            let pv = &prev[k % 2u];
            var best = (*pv)[d];
            if (d > 0u) { best = min(best, (*pv)[d - 1u] + P1); }
            if (d + 1u < DD) { best = min(best, (*pv)[d + 1u] + P1); }
            best = min(best, minp + P2);
            l = c + best - minp;
        }
        let ai = ((b * W * H) + row + u32(x)) * DD + d;
        agg_rw[ai] = agg_rw[ai] + l;
        prev[(k + 1u) % 2u][d] = l;
        atomicMin(&wmin[(k + 1u) % 3u], l);
        if (d == 0u) { atomicStore(&wmin[(k + 2u) % 3u], BIG); }
        workgroupBarrier();
        minp = atomicLoad(&wmin[(k + 1u) % 3u]);
        x += ln.z;
        y += ln.w;
        k += 1u;
    }
}

// ---- 4. winner, LR check, sub-pixel, masks ---------------------------------
@group(0) @binding(0) var<uniform> u_wta: Uni;
@group(0) @binding(1) var<storage, read> agg: array<u32>;
@group(0) @binding(2) var<storage, read> w_tex: array<u32>;
@group(0) @binding(3) var<storage, read> inside: array<u32>; // left then right
@group(0) @binding(4) var<storage, read> offtab: array<f32>;
@group(0) @binding(5) var<storage, read_write> disp0: array<u32>;
// Per pixel, for the uniqueness confidence the host finishes: the raw census
// cost at the winner (bits 8..16) and the best raw cost outside winner ± 1
// (bits 0..8); 0xffffffff where the winner stage rejected the pixel.
@group(0) @binding(6) var<storage, read_write> rawc: array<u32>;
@group(0) @binding(7) var<storage, read> w_census: array<vec2<u32>>;

fn raw_cost(b: u32, i: u32, x: u32, d: u32) -> u32 {
    if (d > x) { return MAXC; }
    let cl = w_census[(b * 2u) * W * H + i];
    let cr = w_census[(b * 2u + 1u) * W * H + i - d];
    return countOneBits(cl.x ^ cr.x) + countOneBits(cl.y ^ cr.y);
}

@compute @workgroup_size(64)
fn wta(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= W * H) { return; }
    let b = gid.z;
    let z = u_wta.zero;
    let x = i % W;
    let row = i - x;
    let pb = b * W * H;
    let o = pb + i;
    var best = 0xffffffffu;
    for (var d = 0u; d < DD; d++) {
        best = min(best, (agg[(pb + i) * DD + d] << 8u) | d);
    }
    let dbest = best & 0xffu;
    let cmin = best >> 8u;
    if (dbest == 0u || dbest + 1u >= DD || dbest > x) {
        disp0[o] = NANB;
        rawc[o] = 0xffffffffu;
        return;
    }
    if (LR) {
        let xr = x - dbest;
        var rb = 0xffffffffu;
        for (var d = 0u; d < DD; d++) {
            if (xr + d < W) {
                rb = min(rb, (agg[(pb + row + xr + d) * DD + d] << 8u) | d);
            }
        }
        let dr = i32(rb & 0xffu);
        if (abs(dr - i32(dbest)) > 1) {
            disp0[o] = NANB;
            rawc[o] = 0xffffffffu;
            return;
        }
    }
    let c0 = i32(agg[(pb + i) * DD + dbest - 1u]);
    let c2 = i32(agg[(pb + i) * DD + dbest + 1u]);
    let num = c0 - c2;
    let den = max(c0, c2) - i32(cmin);
    let off = offtab[u32(num + i32(OFF_A)) * (OFF_A + 1u) + u32(den)];
    let disp = rn(f32(dbest) + off, z);
    // Masks: texture, left inside, the matched right pixel inside.
    let f = floor(disp);
    let rd = select(f, f + 1.0, rn(disp - f, z) >= 0.5);
    let xr2 = i32(x) - i32(rd);
    let ok = w_tex[o] != 0u && inside[i] != 0u && xr2 >= 0 && inside[W * H + row + u32(xr2)] != 0u;
    disp0[o] = select(NANB, bitcast<u32>(disp), ok);
    var second = 255u;
    for (var d = 0u; d < DD; d++) {
        if (d + 1u < dbest || d > dbest + 1u) { second = min(second, raw_cost(b, i, x, d)); }
    }
    let best_raw = raw_cost(b, i, x, dbest);
    rawc[o] = select(0xffffffffu, second | (best_raw << 8u), ok);
}

// ---- 5. 3x3 median, NaN as absent ------------------------------------------
@group(0) @binding(0) var<storage, read> m_in: array<u32>;
@group(0) @binding(1) var<storage, read_write> m_out: array<u32>;

@compute @workgroup_size(64)
fn median(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= W * H) { return; }
    let b = gid.z;
    let pb = b * W * H;
    let x = i % W;
    let y = i / W;
    if (x == 0u || y == 0u || x + 1u >= W || y + 1u >= H) {
        m_out[pb + i] = m_in[pb + i];
        return;
    }
    var win: array<f32, 9>;
    var n = 0u;
    for (var dy = 0u; dy < 3u; dy++) {
        for (var dx = 0u; dx < 3u; dx++) {
            let v = m_in[pb + (y + dy - 1u) * W + x + dx - 1u];
            if (v != NANB) {
                let fv = bitcast<f32>(v);
                var j = n;
                loop {
                    if (j == 0u) { break; }
                    if (!(fv < win[j - 1u])) { break; }
                    win[j] = win[j - 1u];
                    j -= 1u;
                }
                win[j] = fv;
                n += 1u;
            }
        }
    }
    if (n >= 5u) {
        m_out[pb + i] = bitcast<u32>(win[n / 2u]);
    } else {
        m_out[pb + i] = NANB;
    }
}
