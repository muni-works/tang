//! Census + semi-global stereo matching on the GPU (wgpu/WGSL), built to
//! reproduce a CPU reference matcher **bit for bit** (ipse's
//! `ipse_sense::stereo::disparity::Matcher`), only faster and batched.
//!
//! Pipeline per pair of full-resolution luma planes (`src_w × src_h`):
//!
//! 1. 2×2 box down + bilinear remap through a per-pixel rectification table
//!    (the table's source coordinates are in full-resolution eye pixels).
//! 2. 7×5 census on both rectified images; the left image's horizontal
//!    texture over the census window gates matching.
//! 3. Hamming cost, SGM over 4 or 8 directions (penalties `p1`, `p2`), all
//!    in integers: one workgroup per path line, one thread per disparity.
//! 4. Winner-take-all, left-right check from the same volume, equiangular
//!    sub-pixel, inside/texture masks; 3×3 median with NaN as absent.
//! 5. `depth = fb / d` on the host (one IEEE division per pixel).
//!
//! Exactness: everything that can be an integer is one. The float remap
//! does each op through an opaque round (no FMA contraction, no
//! reassociation); the sub-pixel division is a host-built table of the
//! exact CPU values; the median only compares. See `shaders.wgsl`.
//!
//! The crate knows nothing of any calibration format: the caller passes the
//! rectification table as plain `[x, y]` source coordinates per rectified
//! pixel.

use wgpu::util::DeviceExt;

/// Census window: 7 × 5 (half-widths).
const CW: usize = 3;
const CH: usize = 2;
const MAXC: u32 = ((2 * CW + 1) * (2 * CH + 1)) as u32;
const NANB: u32 = 0x7fc0_0000;
const WG: u32 = 64;

/// Everything the matcher needs, as plain data.
#[derive(Debug, Clone)]
pub struct StereoParams {
    /// Full-resolution eye size (each luma plane is `src_w × src_h` bytes).
    pub src_w: usize,
    pub src_h: usize,
    /// Matching (rectified, half) resolution.
    pub w: usize,
    pub h: usize,
    /// Per rectified pixel (row-major, `w × h`): the source point in the
    /// **full-resolution** eye, `[x, y]` (as from a rect map built at the
    /// downscale factor 2).
    pub map_l: Vec<[f32; 2]>,
    pub map_r: Vec<[f32; 2]>,
    /// 4 or 8 SGM directions.
    pub paths: usize,
    /// Disparities searched: 32, 48 or 64.
    pub dmax: usize,
    pub lr_check: bool,
    pub median: bool,
    /// SGM penalties (Hamming units).
    pub p1: u32,
    pub p2: u32,
    /// Texture gate: mean |∂I/∂x| over the census window must reach this.
    pub texture_min: f32,
    /// `f·B` (rectified focal at matching scale × baseline), as `f32`.
    pub fb: f32,
}

/// One pair's result at matching resolution.
#[derive(Debug, Clone)]
pub struct StereoOut {
    /// Sub-pixel disparity, NaN where invalid.
    pub disp: Vec<f32>,
    /// Depth along the rectified left z (metres), NaN where invalid.
    pub depth: Vec<f32>,
    /// `0..=1` uniqueness confidence (the CPU's `Disparity::conf`), 0 where invalid.
    pub conf: Vec<f32>,
    /// The rectified left image (`w × h`).
    pub rect_left: Vec<u8>,
}

struct Kernel {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
}

/// Buffers sized for a batch of `cap` pairs.
struct Batch {
    cap: usize,
    luma: wgpu::Buffer,
    rect: wgpu::Buffer,
    _census: wgpu::Buffer,
    _tex: wgpu::Buffer,
    agg: wgpu::Buffer,
    disp0: wgpu::Buffer,
    rawc: wgpu::Buffer,
    disp1: wgpu::Buffer,
    staging: wgpu::Buffer,
    bg_rect: wgpu::BindGroup,
    bg_census: wgpu::BindGroup,
    bg_sgm: Vec<wgpu::BindGroup>,
    bg_wta: wgpu::BindGroup,
    bg_median: wgpu::BindGroup,
}

/// A resident GPU matcher: tables, pipelines and buffers allocated once.
pub struct GpuMatcher {
    pub params: StereoParams,
    /// Adapter name and backend, e.g. `"Apple M4 Max (Metal)"`.
    pub adapter: String,
    device: wgpu::Device,
    queue: wgpu::Queue,
    uni: wgpu::Buffer,
    remap_idx: wgpu::Buffer,
    remap_w: wgpu::Buffer,
    inside: wgpu::Buffer,
    offtab: wgpu::Buffer,
    /// Per direction: its path lines and their count.
    lines: Vec<(wgpu::Buffer, u32)>,
    k_rect: Kernel,
    k_census: Kernel,
    k_sgm: Kernel,
    k_wta: Kernel,
    k_median: Kernel,
    batch: Option<Batch>,
}

/// Does each rectified pixel's census window sample only source points
/// inside the `sw × sh` eye (with a pixel of margin)? Same as the CPU's.
pub fn inside_mask(map: &[[f32; 2]], w: usize, h: usize, sw: f32, sh: f32) -> Vec<bool> {
    let ok: Vec<bool> = map.iter().map(|m| m[0] >= 1.0 && m[1] >= 1.0 && m[0] <= sw - 2.0 && m[1] <= sh - 2.0).collect();
    let (cw, ch) = (CW + 1, CH + 1);
    let mut out = vec![false; w * h];
    for y in ch..h.saturating_sub(ch) {
        for x in cw..w.saturating_sub(cw) {
            out[y * w + x] = (y - ch..=y + ch).all(|yy| (x - cw..=x + cw).all(|xx| ok[yy * w + xx]));
        }
    }
    out
}

/// The remap as tables: the top-left half-image index (or `u32::MAX` when the
/// CPU writes 0) and the weights `(fx, 1 − fx, fy, 1 − fy)`, computed with
/// the CPU's exact f32 expressions.
fn remap_tables(map: &[[f32; 2]], sw: usize, sh: usize) -> (Vec<u32>, Vec<[f32; 4]>) {
    let mut idx = Vec::with_capacity(map.len());
    let mut wt = Vec::with_capacity(map.len());
    for m in map {
        let x = (m[0] + 0.5) * 0.5 - 0.5;
        let y = (m[1] + 0.5) * 0.5 - 0.5;
        if !(x >= 0.0 && y >= 0.0 && x < (sw - 1) as f32 && y < (sh - 1) as f32) {
            idx.push(u32::MAX);
            wt.push([0.0; 4]);
            continue;
        }
        let (x0, y0) = (x as usize, y as usize);
        let (fx, fy) = (x - x0 as f32, y - y0 as f32);
        idx.push((y0 * sw + x0) as u32);
        wt.push([fx, 1.0 - fx, fy, 1.0 - fy]);
    }
    (idx, wt)
}

/// SGM path lines: every pixel whose predecessor along `(dx, dy)` is outside
/// the image starts one; the CPU's sweeps start a path fresh exactly there.
fn path_lines(w: usize, h: usize, paths: usize) -> Vec<Vec<[i32; 4]>> {
    let dirs: &[(i32, i32)] = if paths >= 8 {
        &[(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)]
    } else {
        &[(1, 0), (-1, 0), (0, 1), (0, -1)]
    };
    let mut out = Vec::new();
    for &(dx, dy) in dirs {
        let mut dir = Vec::new();
        for y in 0..h as i32 {
            for x in 0..w as i32 {
                let (px, py) = (x - dx, y - dy);
                if px < 0 || py < 0 || px >= w as i32 || py >= h as i32 {
                    dir.push([x, y, dx, dy]);
                }
            }
        }
        out.push(dir);
    }
    out
}

impl GpuMatcher {
    /// Build the matcher on the default high-performance adapter.
    pub fn new(params: StereoParams) -> Result<Self, String> {
        let p = &params;
        if ![32, 48, 64].contains(&p.dmax) {
            return Err(format!("dmax {} not in {{32, 48, 64}}", p.dmax));
        }
        if p.paths != 4 && p.paths != 8 {
            return Err(format!("paths {} not 4 or 8", p.paths));
        }
        if p.map_l.len() != p.w * p.h || p.map_r.len() != p.w * p.h {
            return Err("rect maps must be w × h".into());
        }
        if p.src_w % 2 != 0 || p.src_h % 2 != 0 || (p.src_w * p.src_h) % 4 != 0 {
            return Err("source size must be even".into());
        }
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .map_err(|e| format!("no GPU adapter: {e}"))?;
        let al = adapter.limits();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("tang-stereo"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits {
                max_buffer_size: al.max_buffer_size,
                max_storage_buffer_binding_size: al.max_storage_buffer_binding_size,
                max_compute_workgroups_per_dimension: al.max_compute_workgroups_per_dimension,
                ..wgpu::Limits::default()
            },
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .map_err(|e| format!("device: {e}"))?;
        let info = adapter.get_info();
        let adapter_name = format!("{} ({:?})", info.name, info.backend);

        let (w, h) = (p.w, p.h);
        let (hw, hh) = (p.src_w / 2, p.src_h / 2);
        // Remap tables, both eyes.
        let (il, wl) = remap_tables(&p.map_l, hw, hh);
        let (ir, wr) = remap_tables(&p.map_r, hw, hh);
        let idx: Vec<u32> = il.into_iter().chain(ir).collect();
        let wts: Vec<[f32; 4]> = wl.into_iter().chain(wr).collect();
        let ins: Vec<u32> = inside_mask(&p.map_l, w, h, p.src_w as f32, p.src_h as f32)
            .into_iter()
            .chain(inside_mask(&p.map_r, w, h, p.src_w as f32, p.src_h as f32))
            .map(|b| b as u32)
            .collect();
        // Texture gate as an integer threshold on the window sum: the CPU
        // compares `sum as f32 · norm < texture_min`, monotone in the sum.
        let norm = 1.0 / (2.0 * ((2 * CW + 1) * (2 * CH + 1)) as f32);
        let mut tex_t = 0u32;
        while (tex_t as f32) * norm < p.texture_min {
            tex_t += 1;
        }
        // Equiangular offsets for every (c0 − c2, max(c0, c2) − c1). A path
        // cost never exceeds MAXC + p2, so the aggregate never exceeds
        // paths · (MAXC + p2).
        let a = p.paths as u32 * (MAXC + p.p2);
        let mut off = Vec::with_capacity(((2 * a + 1) * (a + 1)) as usize);
        for num in -(a as i32)..=a as i32 {
            for den in 0..=a {
                let (n, dn) = (num as f32, den as f32);
                off.push(if dn > 0.0 { (0.5 * n / dn).clamp(-0.5, 0.5) } else { 0.0 });
            }
        }
        let lines = path_lines(w, h, p.paths);

        let storage = |label: &str, data: &[u8]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: data,
                usage: wgpu::BufferUsages::STORAGE,
            })
        };
        let uni = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("uni"),
            contents: bytemuck::cast_slice(&[0u32; 4]),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let remap_idx = storage("remap_idx", bytemuck::cast_slice(&idx));
        let remap_w = storage("remap_w", bytemuck::cast_slice(&wts));
        let inside = storage("inside", bytemuck::cast_slice(&ins));
        let offtab = storage("offtab", bytemuck::cast_slice(&off));
        let lines_buf: Vec<(wgpu::Buffer, u32)> = lines.iter().map(|l| (storage("lines", bytemuck::cast_slice(l)), l.len() as u32)).collect();

        let header = format!(
            "const W: u32 = {w}u;\nconst H: u32 = {h}u;\nconst SW: u32 = {}u;\nconst SH: u32 = {}u;\n\
             const DD: u32 = {}u;\nconst P1: u32 = {}u;\nconst P2: u32 = {}u;\nconst TEX_T: u32 = {tex_t}u;\n\
             const OFF_A: u32 = {a}u;\nconst LR: bool = {};\nconst MAXC: u32 = {MAXC}u;\nconst NANB: u32 = {NANB}u;\n",
            p.src_w, p.src_h, p.dmax, p.p1, p.p2, p.lr_check
        );
        let src = include_str!("shaders.wgsl");
        let mut parts = src.split("// ---- ");
        let common = parts.next().unwrap();
        let sections: Vec<String> = parts.map(|s| format!("{header}{common}// ---- {s}")).collect();
        let kernel = |code: &str, entry: &str| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(entry),
                source: wgpu::ShaderSource::Wgsl(code.into()),
            });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            });
            let layout = pipeline.get_bind_group_layout(0);
            Kernel { pipeline, layout }
        };
        let k_rect = kernel(&sections[0], "rectify");
        let k_census = kernel(&sections[1], "census_tex");
        let k_sgm = kernel(&sections[2], "sgm");
        let k_wta = kernel(&sections[3], "wta");
        let k_median = kernel(&sections[4], "median");

        Ok(Self {
            params,
            adapter: adapter_name,
            device,
            queue,
            uni,
            remap_idx,
            remap_w,
            inside,
            offtab,
            lines: lines_buf,
            k_rect,
            k_census,
            k_sgm,
            k_wta,
            k_median,
            batch: None,
        })
    }

    fn ensure_batch(&mut self, n: usize) {
        if self.batch.as_ref().is_some_and(|b| b.cap >= n) {
            return;
        }
        let p = &self.params;
        let wh = (p.w * p.h) as u64;
        let dev = &self.device;
        let buf = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            dev.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false })
        };
        use wgpu::BufferUsages as U;
        let n64 = n as u64;
        let luma = buf("luma", n64 * 2 * (p.src_w * p.src_h) as u64, U::STORAGE | U::COPY_DST);
        let rect = buf("rect", n64 * 2 * wh * 4, U::STORAGE | U::COPY_SRC);
        let census = buf("census", n64 * 2 * wh * 8, U::STORAGE);
        let tex = buf("tex", n64 * wh * 4, U::STORAGE);
        let agg = buf("agg", n64 * wh * p.dmax as u64 * 4, U::STORAGE | U::COPY_DST);
        let disp0 = buf("disp0", n64 * wh * 4, U::STORAGE | U::COPY_SRC);
        let disp1 = buf("disp1", n64 * wh * 4, U::STORAGE | U::COPY_SRC);
        let rawc = buf("rawc", n64 * wh * 4, U::STORAGE | U::COPY_SRC);
        let staging = buf("staging", n64 * wh * 4 * 3, U::MAP_READ | U::COPY_DST);
        let bg = |k: &Kernel, bufs: &[&wgpu::Buffer]| {
            let entries: Vec<wgpu::BindGroupEntry> = bufs
                .iter()
                .enumerate()
                .map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() })
                .collect();
            dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &k.layout, entries: &entries })
        };
        let bg_rect = bg(&self.k_rect, &[&self.uni, &luma, &self.remap_idx, &self.remap_w, &rect]);
        let bg_census = bg(&self.k_census, &[&rect, &census, &tex]);
        let bg_sgm = self.lines.iter().map(|(l, _)| bg(&self.k_sgm, &[&census, l, &agg])).collect();
        let bg_wta = bg(&self.k_wta, &[&self.uni, &agg, &tex, &self.inside, &self.offtab, &disp0, &rawc, &census]);
        let bg_median = bg(&self.k_median, &[&disp0, &disp1]);
        self.batch = Some(Batch {
            cap: n,
            luma,
            rect,
            _census: census,
            _tex: tex,
            agg,
            disp0,
            rawc,
            disp1,
            staging,
            bg_rect,
            bg_census,
            bg_sgm,
            bg_wta,
            bg_median,
        });
    }

    /// Match one pair of full-resolution luma planes.
    pub fn run(&mut self, left: &[u8], right: &[u8]) -> StereoOut {
        self.run_batch(&[(left, right)]).pop().unwrap()
    }

    /// Match `pairs.len()` pairs in one submission.
    pub fn run_batch(&mut self, pairs: &[(&[u8], &[u8])]) -> Vec<StereoOut> {
        let n = pairs.len();
        if n == 0 {
            return Vec::new();
        }
        self.ensure_batch(n);
        let p = &self.params;
        let b = self.batch.as_ref().unwrap();
        let (w, h) = (p.w, p.h);
        let wh = w * h;
        let src = p.src_w * p.src_h;
        for (k, (l, r)) in pairs.iter().enumerate() {
            assert_eq!(l.len(), src);
            assert_eq!(r.len(), src);
            self.queue.write_buffer(&b.luma, (2 * k * src) as u64, l);
            self.queue.write_buffer(&b.luma, ((2 * k + 1) * src) as u64, r);
        }
        self.queue.write_buffer(&self.uni, 0, bytemuck::cast_slice(&[0u32, n as u32, 0, 0]));

        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.clear_buffer(&b.agg, 0, Some((n * wh * p.dmax * 4) as u64));
        let px_groups = (wh as u32).div_ceil(WG);
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.k_rect.pipeline);
            pass.set_bind_group(0, &b.bg_rect, &[]);
            pass.dispatch_workgroups(px_groups, 2, n as u32);
            pass.set_pipeline(&self.k_census.pipeline);
            pass.set_bind_group(0, &b.bg_census, &[]);
            pass.dispatch_workgroups(px_groups, 2, n as u32);
            pass.set_pipeline(&self.k_sgm.pipeline);
            for (bgd, (_, count)) in b.bg_sgm.iter().zip(&self.lines) {
                pass.set_bind_group(0, bgd, &[]);
                pass.dispatch_workgroups(*count, n as u32, 1);
            }
            pass.set_pipeline(&self.k_wta.pipeline);
            pass.set_bind_group(0, &b.bg_wta, &[]);
            pass.dispatch_workgroups(px_groups, 1, n as u32);
            if p.median {
                pass.set_pipeline(&self.k_median.pipeline);
                pass.set_bind_group(0, &b.bg_median, &[]);
                pass.dispatch_workgroups(px_groups, 1, n as u32);
            }
        }
        let disp_buf = if p.median { &b.disp1 } else { &b.disp0 };
        let bytes = (n * wh * 4) as u64;
        enc.copy_buffer_to_buffer(disp_buf, 0, &b.staging, 0, bytes);
        for k in 0..n {
            enc.copy_buffer_to_buffer(&b.rect, (2 * k * wh * 4) as u64, &b.staging, bytes + (k * wh * 4) as u64, (wh * 4) as u64);
        }
        enc.copy_buffer_to_buffer(&b.rawc, 0, &b.staging, 2 * bytes, bytes);
        self.queue.submit(Some(enc.finish()));
        let slice = b.staging.slice(..3 * bytes);
        slice.map_async(wgpu::MapMode::Read, |r| r.expect("map staging"));
        self.device.poll(wgpu::PollType::Wait).expect("poll");
        let out = {
            let data = slice.get_mapped_range();
            let words: &[u32] = bytemuck::cast_slice(&data);
            let fb = p.fb;
            (0..n)
                .map(|k| {
                    let mut disp = Vec::with_capacity(wh);
                    let mut depth = Vec::with_capacity(wh);
                    let mut conf = Vec::with_capacity(wh);
                    let raws = &words[2 * n * wh + k * wh..2 * n * wh + (k + 1) * wh];
                    for (&bits, &raw) in words[k * wh..(k + 1) * wh].iter().zip(raws) {
                        let d = f32::from_bits(bits);
                        if d.is_finite() && d > 0.0 {
                            disp.push(d);
                            depth.push(fb / d);
                            // The CPU's expression on its own f32 values. A pixel the
                            // median revived was rejected by the winner: conf 0.
                            conf.push(if raw == u32::MAX {
                                0.0
                            } else {
                                let (second_raw, best_raw) = ((raw & 0xff) as f32, (raw >> 8) as f32);
                                if second_raw <= 0.0 || second_raw >= 255.0 { 0.0 } else { ((second_raw - best_raw) / second_raw).max(0.0) }
                            });
                        } else {
                            disp.push(f32::NAN);
                            depth.push(f32::NAN);
                            conf.push(0.0);
                        }
                    }
                    let r = &words[n * wh + k * wh..n * wh + (k + 1) * wh];
                    StereoOut { disp, depth, conf, rect_left: r.iter().map(|&v| v as u8).collect() }
                })
                .collect()
        };
        b.staging.unmap();
        out
    }
}
