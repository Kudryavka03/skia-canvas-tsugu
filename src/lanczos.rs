use std::cell::RefCell;
use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::{Arc, Mutex, OnceLock};
use skia_safe::{
  AlphaType, Canvas as SkCanvas, ColorSpace, ColorType, FilterMode, Image as SkImage,
  ImageInfo, Matrix, MipmapMode, Paint, Rect, SamplingOptions,
  image::{images, CachingHint},
};

const MAX_DIMENSION: f32 = 4096.0;
const KERNEL_CACHE_CAP: usize = 256;
const IMAGE_CACHE_MAX_ENTRIES: usize = 1024;
const IMAGE_CACHE_MAX_BYTES: usize = 32 * 1024 * 1024; // 32 MB hard cap
const IMAGE_CACHE_SINGLE_MAX_BYTES: usize = 2 * 1024 * 1024; // skip caching single >2MB rasters
const SCRATCH_SHRINK_THRESHOLD: usize = 2 * 1024 * 1024; // i16 elements (~4 MB)

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResampleKernel {
  KeysCubic085,
  Lanczos2,
  Lanczos3,
}

/// Active default resampling kernel across all native `imageSmoothingQuality = "lanczos"`
/// and `Image.prototype.resample()` calls. Lanczos-2 and Lanczos-3 are retained here.
pub const ACTIVE_RESAMPLE_KERNEL: ResampleKernel = ResampleKernel::KeysCubic085;

impl ResampleKernel {
  #[inline]
  pub const fn support_radius(self) -> f64 {
    match self {
      Self::KeysCubic085 | Self::Lanczos2 => 2.0,
      Self::Lanczos3 => 3.0,
    }
  }

  #[inline]
  pub fn eval(self, x: f64) -> f64 {
    match self {
      Self::KeysCubic085 => keys_cubic_085(x),
      Self::Lanczos2 => lanczos2(x),
      Self::Lanczos3 => lanczos3(x),
    }
  }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct AxisKernelKey {
  kernel: ResampleKernel,
  src_start_q4: i32,
  src_span_q4: i32,
  src_limit: i32,
  phase_q6: i32,
  phys_span_q6: u32,
  out_len: u16,
}

struct AxisKernelQ14 {
  offsets: Vec<u32>,
  counts: Vec<u16>,
  indices: Vec<i32>,
  weights: Vec<i16>,
  coverages_q14: Vec<i32>,
  all_unit_coverage: bool,
  max_taps: usize,
  // Packed contiguous horizontal tables (bit-exact with sparse indices/weights)
  dense_starts: Vec<u32>,
  dense_offsets: Vec<u32>,
  dense_counts: Vec<u16>,
  dense_weights: Vec<i16>,
  // Fixed-window branchless tables (6 or 8 taps; 0 if disabled)
  fast_w_width: u8,
  fast_starts: Vec<u32>,
  fast_w8: Vec<[i16; 8]>,
  #[cfg(target_arch = "x86_64")]
  fast_wpairs: Vec<[i32; 4]>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct ResampledImageKey {
  src_unique_id: u32,
  sx_q4: i32,
  sy_q4: i32,
  sw_q4: i32,
  sh_q4: i32,
  out_w: u16,
  out_h: u16,
  phase_x_q6: i16,
  phase_y_q6: i16,
  span_w_q6: u32,
  span_h_q6: u32,
}

struct KernelCache {
  hot: HashMap<AxisKernelKey, Arc<AxisKernelQ14>, ahash::RandomState>,
  cold: HashMap<AxisKernelKey, Arc<AxisKernelQ14>, ahash::RandomState>,
}

impl KernelCache {
  fn new() -> Self {
    Self {
      hot: HashMap::default(),
      cold: HashMap::default(),
    }
  }

  fn get(&mut self, key: &AxisKernelKey) -> Option<Arc<AxisKernelQ14>> {
    if let Some(v) = self.hot.get(key) {
      return Some(Arc::clone(v));
    }
    let v = self.cold.remove(key)?;
    self.put(*key, Arc::clone(&v));
    Some(v)
  }

  fn put(&mut self, key: AxisKernelKey, val: Arc<AxisKernelQ14>) {
    if self.hot.len() >= KERNEL_CACHE_CAP {
      self.cold = std::mem::take(&mut self.hot);
    }
    self.hot.insert(key, val);
  }
}

struct CachedImageEntry {
  image: SkImage,
  bytes: usize,
  last_used: u64,
}

struct ImageCache {
  entries: HashMap<ResampledImageKey, CachedImageEntry, ahash::RandomState>,
  total_bytes: usize,
  clock: u64,
}

impl ImageCache {
  fn new() -> Self {
    Self {
      entries: HashMap::default(),
      total_bytes: 0,
      clock: 0,
    }
  }

  fn get(&mut self, key: &ResampledImageKey) -> Option<SkImage> {
    let entry = self.entries.get_mut(key)?;
    self.clock = self.clock.wrapping_add(1);
    entry.last_used = self.clock;
    Some(entry.image.clone())
  }

  fn put(&mut self, key: ResampledImageKey, image: SkImage, bytes: usize) {
    if bytes == 0 || bytes > IMAGE_CACHE_SINGLE_MAX_BYTES {
      return;
    }
    if let Some(prev) = self.entries.remove(&key) {
      self.total_bytes = self.total_bytes.saturating_sub(prev.bytes);
    }
    while (self.total_bytes + bytes > IMAGE_CACHE_MAX_BYTES
      || self.entries.len() >= IMAGE_CACHE_MAX_ENTRIES)
      && !self.entries.is_empty()
    {
      let oldest_key = self
        .entries
        .iter()
        .min_by_key(|(_, v)| v.last_used)
        .map(|(k, _)| *k);
      if let Some(k) = oldest_key {
        if let Some(removed) = self.entries.remove(&k) {
          self.total_bytes = self.total_bytes.saturating_sub(removed.bytes);
        }
      } else {
        break;
      }
    }
    self.clock = self.clock.wrapping_add(1);
    self.total_bytes += bytes;
    self.entries.insert(
      key,
      CachedImageEntry {
        image,
        bytes,
        last_used: self.clock,
      },
    );
  }
}

struct ResampleScratch {
  ring: Vec<i16>,
  cached_row: Vec<i32>,
  acc_tail: Vec<i32>,
}

impl ResampleScratch {
  fn new() -> Self {
    Self {
      ring: Vec::new(),
      cached_row: Vec::new(),
      acc_tail: Vec::new(),
    }
  }

  #[inline]
  fn prepare(&mut self, ring_len: usize, ring_rows: usize) {
    if self.ring.len() < ring_len {
      self.ring.resize(ring_len, 0);
    }
    self.cached_row.clear();
    self.cached_row.resize(ring_rows, -1);
  }

  #[allow(dead_code)]
  #[inline]
  fn ensure_acc_tail(&mut self, row_stride: usize) -> &mut [i32] {
    if self.acc_tail.len() < row_stride {
      self.acc_tail.resize(row_stride, 0);
    }
    &mut self.acc_tail[..row_stride]
  }

  #[inline]
  fn maybe_shrink(&mut self) {
    if self.ring.capacity() > SCRATCH_SHRINK_THRESHOLD {
      self.ring.clear();
      self.ring.shrink_to(64 * 1024);
    }
    if self.acc_tail.capacity() > 64 * 1024 {
      self.acc_tail.clear();
      self.acc_tail.shrink_to(0);
    }
  }
}

static KERNEL_CACHE: OnceLock<Mutex<KernelCache>> = OnceLock::new();
static IMAGE_CACHE: OnceLock<Mutex<ImageCache>> = OnceLock::new();

thread_local! {
  static RESAMPLE_SCRATCH: RefCell<ResampleScratch> = RefCell::new(ResampleScratch::new());
}

#[inline]
fn with_scratch<R>(ring_len: usize, ring_rows: usize, f: impl FnOnce(&mut ResampleScratch) -> R) -> R {
  RESAMPLE_SCRATCH.with(|cell| {
    let mut scratch = cell.borrow_mut();
    scratch.prepare(ring_len, ring_rows);
    let result = f(&mut scratch);
    scratch.maybe_shrink();
    result
  })
}

#[inline]
fn keys_cubic_085(x: f64) -> f64 {
  let ax = x.abs();
  if ax < 1.0 {
    1.15 * ax * ax * ax - 2.15 * ax * ax + 1.0
  } else if ax < 2.0 {
    -0.85 * ax * ax * ax + 4.25 * ax * ax - 6.80 * ax + 3.40
  } else {
    0.0
  }
}

#[inline]
fn lanczos2(x: f64) -> f64 {
  let ax = x.abs();
  if ax < 1e-7 {
    return 1.0;
  }
  if ax >= 2.0 {
    return 0.0;
  }
  let pix = PI * ax;
  let pix2 = pix * 0.5;
  (pix.sin() * pix2.sin()) / (pix * pix2)
}

#[inline]
fn lanczos3(x: f64) -> f64 {
  let ax = x.abs();
  if ax < 1e-7 {
    return 1.0;
  }
  if ax >= 3.0 {
    return 0.0;
  }
  let pix = PI * ax;
  let pix3 = pix / 3.0;
  (pix.sin() * pix3.sin()) / (pix * pix3)
}

#[inline]
fn build_axis_kernel_q14(
  src_start: f32,
  src_span: f32,
  src_limit: i32,
  phys0: f32,
  phys1: f32,
  int_start: i32,
  out_len: usize,
) -> Arc<AxisKernelQ14> {
  build_axis_kernel_q14_with(
    ACTIVE_RESAMPLE_KERNEL,
    src_start,
    src_span,
    src_limit,
    phys0,
    phys1,
    int_start,
    out_len,
  )
}

fn build_axis_kernel_q14_with(
  kernel: ResampleKernel,
  src_start: f32,
  src_span: f32,
  src_limit: i32,
  phys0: f32,
  phys1: f32,
  int_start: i32,
  out_len: usize,
) -> Arc<AxisKernelQ14> {
  let key = AxisKernelKey {
    kernel,
    src_start_q4: (src_start * 16.0).round() as i32,
    src_span_q4: (src_span * 16.0).round() as i32,
    src_limit,
    phase_q6: ((phys0 - int_start as f32) * 64.0).round() as i32,
    phys_span_q6: ((phys1 - phys0).max(0.0) * 64.0).round() as u32,
    out_len: out_len as u16,
  };

  let cache_mutex = KERNEL_CACHE.get_or_init(|| Mutex::new(KernelCache::new()));
  if let Ok(mut guard) = cache_mutex.lock()
    && let Some(hit) = guard.get(&key)
  {
    return hit;
  }

  let phys_span = (phys1 - phys0).max(1e-6) as f64;
  let src_span_f = (src_span as f64).max(1e-6);
  let src_start_f = src_start as f64;
  let scale = phys_span / src_span_f;
  let filter_scale = scale.min(1.0);
  let support = kernel.support_radius() / filter_scale;
  let min_idx = (src_start.floor() as i32).max(0);
  let max_idx = (((src_start + src_span).ceil() as i32) - 1)
    .max(min_idx)
    .min(src_limit - 1);
  let max_taps_est = (support * 2.0).ceil() as usize + 4;

  let mut offsets = Vec::with_capacity(out_len);
  let mut counts = Vec::with_capacity(out_len);
  let mut coverages_q14 = Vec::with_capacity(out_len);
  let mut indices = Vec::with_capacity(out_len * max_taps_est);
  let mut weights = Vec::with_capacity(out_len * max_taps_est);
  let mut tap_floats = Vec::with_capacity(max_taps_est);
  let mut tap_idx = Vec::with_capacity(max_taps_est);

  let mut dense_starts = Vec::with_capacity(out_len);
  let mut dense_offsets = Vec::with_capacity(out_len);
  let mut dense_counts = Vec::with_capacity(out_len);
  let mut dense_weights = Vec::with_capacity(out_len * max_taps_est);

  let mut actual_max_taps = 1usize;
  let mut max_dense_span = 0usize;
  let mut all_unit_coverage = true;

  for o in 0..out_len {
    let p0 = (int_start + o as i32) as f32;
    let p1 = p0 + 1.0;
    let c0 = p0.max(phys0);
    let c1 = p1.min(phys1);
    let coverage = (c1 - c0).clamp(0.0, 1.0);
    let cov_q14 = (coverage * 16384.0).round() as i32;
    coverages_q14.push(cov_q14);
    if cov_q14 != 16384 {
      all_unit_coverage = false;
    }

    let cursor = indices.len() as u32;
    offsets.push(cursor);
    dense_offsets.push(dense_weights.len() as u32);

    if cov_q14 <= 0 {
      counts.push(0);
      dense_starts.push(0);
      dense_counts.push(0);
      continue;
    }

    let sample_phys = ((c0 + c1) * 0.5) as f64;
    let center_src = src_start_f + ((sample_phys - phys0 as f64) / phys_span) * src_span_f;
    let tap_start = (center_src - support - 0.5).floor() as i32;
    let tap_end = (center_src + support - 0.5).ceil() as i32;

    tap_floats.clear();
    tap_idx.clear();
    let mut sum_w = 0.0f64;

    for i in tap_start..=tap_end {
      let w = kernel.eval(((i as f64 + 0.5) - center_src) * filter_scale);
      if w.abs() < 1e-7 {
        continue;
      }
      let clamped = i.clamp(min_idx, max_idx);
      if let Some(&last) = tap_idx.last()
        && last == clamped
      {
        if let Some(last_w) = tap_floats.last_mut() {
          *last_w += w;
        }
      } else {
        tap_idx.push(clamped);
        tap_floats.push(w);
      }
      sum_w += w;
    }

    if tap_idx.is_empty() || sum_w.abs() < 1e-7 {
      let fallback_idx = (center_src.floor() as i32).clamp(min_idx, max_idx);
      indices.push(fallback_idx);
      weights.push(16384);
      counts.push(1);
      dense_starts.push(fallback_idx as u32);
      dense_counts.push(1);
      dense_weights.push(16384);
      if max_dense_span < 1 {
        max_dense_span = 1;
      }
      continue;
    }

    let count = tap_idx.len();
    let inv_sum = 16384.0 / sum_w;
    let mut q_sum = 0i32;
    let base = weights.len();
    for k in 0..count {
      let qw = (tap_floats[k] * inv_sum).round().clamp(-32767.0, 32767.0) as i16;
      indices.push(tap_idx[k]);
      weights.push(qw);
      q_sum += qw as i32;
    }
    let diff = (16384 - q_sum) as i16;
    weights[base + (count >> 1)] = weights[base + (count >> 1)].saturating_add(diff);
    counts.push(count as u16);
    if count > actual_max_taps {
      actual_max_taps = count;
    }

    // Build contiguous dense representation directly from normalized sparse taps
    let first_idx = tap_idx[0] as usize;
    let last_idx = tap_idx[count - 1] as usize;
    let span = last_idx - first_idx + 1;
    let d_base = dense_weights.len();
    dense_weights.resize(d_base + span, 0i16);
    for k in 0..count {
      let rel = (tap_idx[k] as usize) - first_idx;
      dense_weights[d_base + rel] = weights[base + k];
    }
    dense_starts.push(first_idx as u32);
    dense_counts.push(span as u16);
    if span > max_dense_span {
      max_dense_span = span;
    }
  }

  // Build fixed-window branchless tables when span fits in 6 or 8 contiguous source pixels
  let src_limit_usize = src_limit.max(0) as usize;
  let fast_w_width: u8 = if max_dense_span > 0 && max_dense_span <= 6 && src_limit_usize >= 6 {
    6
  } else if max_dense_span > 0 && max_dense_span <= 8 && src_limit_usize >= 8 {
    8
  } else {
    0
  };

  let (fast_starts, fast_w8) = if fast_w_width > 0 {
    let fw = fast_w_width as usize;
    let mut fs = Vec::with_capacity(out_len);
    let mut fw8 = Vec::with_capacity(out_len);
    for o in 0..out_len {
      let span = dense_counts[o] as usize;
      if span == 0 {
        fs.push(0);
        fw8.push([0i16; 8]);
        continue;
      }
      let orig_start = dense_starts[o] as usize;
      let aligned_start = if orig_start + fw > src_limit_usize {
        src_limit_usize - fw
      } else {
        orig_start
      };
      let pad = orig_start - aligned_start;
      let d_off = dense_offsets[o] as usize;
      let mut slot = [0i16; 8];
      for k in 0..span {
        slot[pad + k] = dense_weights[d_off + k];
      }
      fs.push(aligned_start as u32);
      fw8.push(slot);
    }
    (fs, fw8)
  } else {
    (Vec::new(), Vec::new())
  };

  #[cfg(target_arch = "x86_64")]
  let fast_wpairs = if fast_w_width > 0 {
    let mut wp = Vec::with_capacity(out_len);
    for slot in &fast_w8 {
      wp.push([
        (((slot[1] as u16) as u32) << 16 | ((slot[0] as u16) as u32)) as i32,
        (((slot[3] as u16) as u32) << 16 | ((slot[2] as u16) as u32)) as i32,
        (((slot[5] as u16) as u32) << 16 | ((slot[4] as u16) as u32)) as i32,
        (((slot[7] as u16) as u32) << 16 | ((slot[6] as u16) as u32)) as i32,
      ]);
    }
    wp
  } else {
    Vec::new()
  };

  let built = Arc::new(AxisKernelQ14 {
    offsets,
    counts,
    indices,
    weights,
    coverages_q14,
    all_unit_coverage,
    max_taps: actual_max_taps,
    dense_starts,
    dense_offsets,
    dense_counts,
    dense_weights,
    fast_w_width,
    fast_starts,
    fast_w8,
    #[cfg(target_arch = "x86_64")]
    fast_wpairs,
  });

  if let Ok(mut guard) = cache_mutex.lock() {
    guard.put(key, Arc::clone(&built));
  }
  built
}

//
// Portable Scalar Reference Kernel (Premultiplied Q14 -> Q4 ring -> Q18 -> u8 Premul)
//

fn resample_premul_scalar(
  src_bytes: &[u8],
  src_row_bytes: usize,
  src_w: usize,
  src_h: usize,
  x_kernel: &AxisKernelQ14,
  y_kernel: &AxisKernelQ14,
  out_w: usize,
  out_h: usize,
  out_bytes: &mut [u8],
) {
  let mut ring_rows = 1usize;
  while ring_rows <= y_kernel.max_taps + 2 {
    ring_rows <<= 1;
  }
  let ring_mask = ring_rows - 1;
  let row_stride = out_w * 4;
  let mut ring = vec![0i16; ring_rows * row_stride];
  let mut cached_row = vec![-1i32; ring_rows];
  let mut acc = vec![0i32; row_stride];

  for oy in 0..out_h {
    let sy_count = y_kernel.counts[oy] as usize;
    let cov_y = y_kernel.coverages_q14[oy];
    let out_row = &mut out_bytes[oy * row_stride..(oy + 1) * row_stride];
    if sy_count == 0 || cov_y <= 0 {
      out_row.fill(0);
      continue;
    }

    let sy_start = y_kernel.offsets[oy] as usize;
    acc.fill(1 << 17);

    for ky in 0..sy_count {
      let src_y = y_kernel.indices[sy_start + ky].clamp(0, src_h as i32 - 1) as usize;
      let slot = src_y & ring_mask;
      let ring_base = slot * row_stride;
      if cached_row[slot] != src_y as i32 {
        cached_row[slot] = src_y as i32;
        let s_row = &src_bytes[src_y * src_row_bytes..src_y * src_row_bytes + src_w * 4];
        let r_row = &mut ring[ring_base..ring_base + row_stride];
        hpass_row_scalar(s_row, x_kernel, out_w, r_row);
      }

      let wy = y_kernel.weights[sy_start + ky] as i32;
      let r_row = &ring[ring_base..ring_base + row_stride];
      for i in 0..row_stride {
        acc[i] += (r_row[i] as i32) * wy;
      }
    }

    finalize_row_scalar(&acc, x_kernel, cov_y, out_w, out_row);
  }
}

#[inline]
fn hpass_row_scalar(s_row: &[u8], x_kernel: &AxisKernelQ14, out_w: usize, r_row: &mut [i16]) {
  for ox in 0..out_w {
    let sx_count = x_kernel.counts[ox] as usize;
    let d = ox * 4;
    if sx_count == 0 {
      r_row[d..d + 4].fill(0);
      continue;
    }
    let sx_start = x_kernel.offsets[ox] as usize;
    let mut c0 = 512i32;
    let mut c1 = 512i32;
    let mut c2 = 512i32;
    let mut c3 = 512i32;
    for kx in 0..sx_count {
      let p = (x_kernel.indices[sx_start + kx] as usize) * 4;
      let w = x_kernel.weights[sx_start + kx] as i32;
      c0 += (s_row[p] as i32) * w;
      c1 += (s_row[p + 1] as i32) * w;
      c2 += (s_row[p + 2] as i32) * w;
      c3 += (s_row[p + 3] as i32) * w;
    }
    r_row[d] = (c0 >> 10) as i16;
    r_row[d + 1] = (c1 >> 10) as i16;
    r_row[d + 2] = (c2 >> 10) as i16;
    r_row[d + 3] = (c3 >> 10) as i16;
  }
}

#[inline]
fn finalize_row_scalar(
  acc: &[i32],
  x_kernel: &AxisKernelQ14,
  cov_y: i32,
  out_w: usize,
  out_row: &mut [u8],
) {
  if x_kernel.all_unit_coverage && cov_y == 16384 {
    for ox in 0..out_w {
      let d = ox * 4;
      let a = (acc[d + 3] >> 18).clamp(0, 255);
      out_row[d] = (acc[d] >> 18).clamp(0, a) as u8;
      out_row[d + 1] = (acc[d + 1] >> 18).clamp(0, a) as u8;
      out_row[d + 2] = (acc[d + 2] >> 18).clamp(0, a) as u8;
      out_row[d + 3] = a as u8;
    }
  } else {
    for ox in 0..out_w {
      let d = ox * 4;
      let cov_x = x_kernel.coverages_q14[ox];
      if cov_x <= 0 {
        out_row[d..d + 4].fill(0);
        continue;
      }
      let cov_q14 = (cov_y * cov_x + 8192) >> 14;
      let raw0 = acc[d] >> 18;
      let raw1 = acc[d + 1] >> 18;
      let raw2 = acc[d + 2] >> 18;
      let raw3 = acc[d + 3] >> 18;
      let a = ((raw3 * cov_q14 + 8192) >> 14).clamp(0, 255);
      out_row[d] = ((raw0 * cov_q14 + 8192) >> 14).clamp(0, a) as u8;
      out_row[d + 1] = ((raw1 * cov_q14 + 8192) >> 14).clamp(0, a) as u8;
      out_row[d + 2] = ((raw2 * cov_q14 + 8192) >> 14).clamp(0, a) as u8;
      out_row[d + 3] = a as u8;
    }
  }
}

//
// x86_64 AVX2 / SSE4.1 SIMD Implementation
//

#[cfg(target_arch = "x86_64")]
mod x86_simd {
  use super::{AxisKernelQ14, ResampleScratch, finalize_row_scalar, with_scratch};
  use std::arch::x86_64::*;

  #[inline]
  #[target_feature(enable = "avx2")]
  unsafe fn hpass_px_avx2_6(src: *const u8, wp: &[i32; 4], bias: __m128i) -> __m128i {
    unsafe {
      // Load 4 contiguous RGBA pixels (16 bytes) -> 2x128-bit lanes [px0,px1 | px2,px3]
      let p03 = _mm_loadu_si128(src as *const __m128i);
      let px16 = _mm256_cvtepu8_epi16(p03);
      let hi = _mm256_srli_si256::<8>(px16);
      let interleaved0 = _mm256_unpacklo_epi16(px16, hi);
      let w01 = _mm256_set_m128i(_mm_set1_epi32(wp[1]), _mm_set1_epi32(wp[0]));
      let prod0 = _mm256_madd_epi16(interleaved0, w01);

      // Load remaining 2 contiguous RGBA pixels (8 bytes) -> [px4, px5]
      let p45 = _mm_loadl_epi64(src.add(16) as *const __m128i);
      let px45 = _mm_cvtepu8_epi16(p45);
      let interleaved1 = _mm_unpacklo_epi16(px45, _mm_srli_si128::<8>(px45));
      let prod1 = _mm_madd_epi16(interleaved1, _mm_set1_epi32(wp[2]));

      let lo = _mm256_castsi256_si128(prod0);
      let lane_hi = _mm256_extracti128_si256::<1>(prod0);
      let sum = _mm_add_epi32(_mm_add_epi32(bias, lo), _mm_add_epi32(lane_hi, prod1));
      _mm_srai_epi32::<10>(sum)
    }
  }

  #[target_feature(enable = "avx2")]
  unsafe fn hpass_row_avx2_6taps(
    s_row: &[u8],
    x_kernel: &AxisKernelQ14,
    out_w: usize,
    r_row: &mut [i16],
  ) {
    let s_ptr = s_row.as_ptr();
    let r_ptr = r_row.as_mut_ptr();
    let starts = &x_kernel.fast_starts;
    let wpairs = &x_kernel.fast_wpairs;
    let bias = _mm_set1_epi32(512);

    let mut ox = 0usize;
    while ox + 2 <= out_w {
      unsafe {
        let a0 = hpass_px_avx2_6(s_ptr.add((starts[ox] as usize) * 4), &wpairs[ox], bias);
        let a1 = hpass_px_avx2_6(s_ptr.add((starts[ox + 1] as usize) * 4), &wpairs[ox + 1], bias);
        let packed = _mm_packs_epi32(a0, a1);
        _mm_storeu_si128(r_ptr.add(ox * 4) as *mut __m128i, packed);
      }
      ox += 2;
    }
    if ox < out_w {
      unsafe {
        let a0 = hpass_px_avx2_6(s_ptr.add((starts[ox] as usize) * 4), &wpairs[ox], bias);
        let packed = _mm_packs_epi32(a0, a0);
        _mm_storel_epi64(r_ptr.add(ox * 4) as *mut __m128i, packed);
      }
    }
  }

  #[inline]
  #[target_feature(enable = "avx2")]
  unsafe fn hpass_px_avx2_8(src: *const u8, wp: &[i32; 4], bias: __m128i) -> __m128i {
    unsafe {
      let p03 = _mm_loadu_si128(src as *const __m128i);
      let px16_0 = _mm256_cvtepu8_epi16(p03);
      let hi0 = _mm256_srli_si256::<8>(px16_0);
      let inter0 = _mm256_unpacklo_epi16(px16_0, hi0);
      let w01 = _mm256_set_m128i(_mm_set1_epi32(wp[1]), _mm_set1_epi32(wp[0]));
      let acc0 = _mm256_madd_epi16(inter0, w01);

      let p47 = _mm_loadu_si128(src.add(16) as *const __m128i);
      let px16_1 = _mm256_cvtepu8_epi16(p47);
      let hi1 = _mm256_srli_si256::<8>(px16_1);
      let inter1 = _mm256_unpacklo_epi16(px16_1, hi1);
      let w23 = _mm256_set_m128i(_mm_set1_epi32(wp[3]), _mm_set1_epi32(wp[2]));
      let acc = _mm256_add_epi32(acc0, _mm256_madd_epi16(inter1, w23));

      let lo = _mm256_castsi256_si128(acc);
      let lane_hi = _mm256_extracti128_si256::<1>(acc);
      let sum = _mm_add_epi32(bias, _mm_add_epi32(lo, lane_hi));
      _mm_srai_epi32::<10>(sum)
    }
  }

  #[target_feature(enable = "avx2")]
  unsafe fn hpass_row_avx2_8taps(
    s_row: &[u8],
    x_kernel: &AxisKernelQ14,
    out_w: usize,
    r_row: &mut [i16],
  ) {
    let s_ptr = s_row.as_ptr();
    let r_ptr = r_row.as_mut_ptr();
    let starts = &x_kernel.fast_starts;
    let wpairs = &x_kernel.fast_wpairs;
    let bias = _mm_set1_epi32(512);

    let mut ox = 0usize;
    while ox + 2 <= out_w {
      unsafe {
        let a0 = hpass_px_avx2_8(s_ptr.add((starts[ox] as usize) * 4), &wpairs[ox], bias);
        let a1 = hpass_px_avx2_8(s_ptr.add((starts[ox + 1] as usize) * 4), &wpairs[ox + 1], bias);
        let packed = _mm_packs_epi32(a0, a1);
        _mm_storeu_si128(r_ptr.add(ox * 4) as *mut __m128i, packed);
      }
      ox += 2;
    }
    if ox < out_w {
      unsafe {
        let a0 = hpass_px_avx2_8(s_ptr.add((starts[ox] as usize) * 4), &wpairs[ox], bias);
        let packed = _mm_packs_epi32(a0, a0);
        _mm_storel_epi64(r_ptr.add(ox * 4) as *mut __m128i, packed);
      }
    }
  }

  #[target_feature(enable = "avx2")]
  unsafe fn hpass_row_avx2_dense(
    s_row: &[u8],
    x_kernel: &AxisKernelQ14,
    out_w: usize,
    r_row: &mut [i16],
  ) {
    let s_ptr = s_row.as_ptr();
    let r_ptr = r_row.as_mut_ptr();
    let d_starts = &x_kernel.dense_starts;
    let d_offsets = &x_kernel.dense_offsets;
    let d_counts = &x_kernel.dense_counts;
    let d_weights = &x_kernel.dense_weights;
    let bias = _mm_set1_epi32(512);

    for ox in 0..out_w {
      let span = d_counts[ox] as usize;
      let d = ox * 4;
      if span == 0 {
        unsafe {
          std::ptr::write_unaligned(r_ptr.add(d) as *mut u64, 0u64);
        }
        continue;
      }
      let start = d_starts[ox] as usize;
      let off = d_offsets[ox] as usize;
      unsafe {
        let mut p = s_ptr.add(start * 4);
        let mut k = 0usize;
        let mut acc256 = _mm256_setzero_si256();
        while k + 4 <= span {
          let px4 = _mm_loadu_si128(p as *const __m128i);
          let px16 = _mm256_cvtepu8_epi16(px4);
          let hi = _mm256_srli_si256::<8>(px16);
          let inter = _mm256_unpacklo_epi16(px16, hi);
          let w0 = d_weights[off + k] as u16 as u32;
          let w1 = d_weights[off + k + 1] as u16 as u32;
          let w2 = d_weights[off + k + 2] as u16 as u32;
          let w3 = d_weights[off + k + 3] as u16 as u32;
          let wp0 = _mm_set1_epi32(((w1 << 16) | w0) as i32);
          let wp1 = _mm_set1_epi32(((w3 << 16) | w2) as i32);
          let wp = _mm256_set_m128i(wp1, wp0);
          acc256 = _mm256_add_epi32(acc256, _mm256_madd_epi16(inter, wp));
          p = p.add(16);
          k += 4;
        }
        let mut acc = _mm_add_epi32(
          bias,
          _mm_add_epi32(
            _mm256_castsi256_si128(acc256),
            _mm256_extracti128_si256::<1>(acc256),
          ),
        );
        if k + 2 <= span {
          let px2 = _mm_loadl_epi64(p as *const __m128i);
          let px16 = _mm_cvtepu8_epi16(px2);
          let inter = _mm_unpacklo_epi16(px16, _mm_srli_si128::<8>(px16));
          let w0 = d_weights[off + k] as u16 as u32;
          let w1 = d_weights[off + k + 1] as u16 as u32;
          let wp = _mm_set1_epi32(((w1 << 16) | w0) as i32);
          acc = _mm_add_epi32(acc, _mm_madd_epi16(inter, wp));
          p = p.add(8);
          k += 2;
        }
        if k < span {
          let p0 = std::ptr::read_unaligned(p as *const i32);
          let px16 = _mm_cvtepu8_epi16(_mm_cvtsi32_si128(p0));
          let inter = _mm_unpacklo_epi16(px16, _mm_setzero_si128());
          let wp = _mm_set1_epi32(d_weights[off + k] as u16 as i32);
          acc = _mm_add_epi32(acc, _mm_madd_epi16(inter, wp));
        }
        let shifted = _mm_srai_epi32::<10>(acc);
        let packed = _mm_packs_epi32(shifted, shifted);
        _mm_storel_epi64(r_ptr.add(d) as *mut __m128i, packed);
      }
    }
  }

  #[target_feature(enable = "sse4.1")]
  pub(super) unsafe fn hpass_row_sse41(
    s_row: &[u8],
    x_kernel: &AxisKernelQ14,
    out_w: usize,
    r_row: &mut [i16],
  ) {
    let s_ptr = s_row.as_ptr();
    let r_ptr = r_row.as_mut_ptr();
    let d_starts = &x_kernel.dense_starts;
    let d_offsets = &x_kernel.dense_offsets;
    let d_counts = &x_kernel.dense_counts;
    let d_weights = &x_kernel.dense_weights;

    for ox in 0..out_w {
      let span = d_counts[ox] as usize;
      let d = ox * 4;
      if span == 0 {
        unsafe {
          std::ptr::write_unaligned(r_ptr.add(d) as *mut u64, 0u64);
        }
        continue;
      }
      let start = d_starts[ox] as usize;
      let off = d_offsets[ox] as usize;
      unsafe {
        let mut p = s_ptr.add(start * 4);
        let mut acc = _mm_set1_epi32(512);
        let mut k = 0usize;
        while k + 2 <= span {
          let px2 = _mm_loadl_epi64(p as *const __m128i);
          let px16 = _mm_cvtepu8_epi16(px2);
          let interleaved = _mm_unpacklo_epi16(px16, _mm_srli_si128::<8>(px16));
          let w0 = d_weights[off + k] as u16 as u32;
          let w1 = d_weights[off + k + 1] as u16 as u32;
          let w_pair = _mm_set1_epi32(((w1 << 16) | w0) as i32);
          acc = _mm_add_epi32(acc, _mm_madd_epi16(interleaved, w_pair));
          p = p.add(8);
          k += 2;
        }
        if k < span {
          let p0 = std::ptr::read_unaligned(p as *const i32);
          let px16 = _mm_cvtepu8_epi16(_mm_cvtsi32_si128(p0));
          let interleaved = _mm_unpacklo_epi16(px16, _mm_setzero_si128());
          let w0 = d_weights[off + k] as u16 as i32;
          let w_pair = _mm_set1_epi32(w0);
          acc = _mm_add_epi32(acc, _mm_madd_epi16(interleaved, w_pair));
        }

        let shifted = _mm_srai_epi32::<10>(acc);
        let packed = _mm_packs_epi32(shifted, shifted);
        _mm_storel_epi64(r_ptr.add(d) as *mut __m128i, packed);
      }
    }
  }

  #[target_feature(enable = "avx2")]
  pub(super) unsafe fn resample_premul_avx2(
    src_bytes: &[u8],
    src_row_bytes: usize,
    src_w: usize,
    src_h: usize,
    x_kernel: &AxisKernelQ14,
    y_kernel: &AxisKernelQ14,
    out_w: usize,
    out_h: usize,
    out_bytes: &mut [u8],
    is_opaque: bool,
  ) {
    let mut ring_rows = 1usize;
    while ring_rows <= y_kernel.max_taps + 2 {
      ring_rows <<= 1;
    }
    let ring_mask = ring_rows - 1;
    let row_stride = out_w * 4;
    // Pad each ring row to 32 i16s so 256-bit paired loads stay safely in-bounds
    let padded_stride = (row_stride + 31) & !31;
    let ring_len = ring_rows * padded_stride;
    let fast_w = x_kernel.fast_w_width;

    let alpha_shuf = _mm_setr_epi8(3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15);
    let opaque_mask = _mm_set1_epi32(0xff00_0000u32 as i32);
    let bias256 = _mm256_set1_epi32(1 << 17);

    with_scratch(ring_len, ring_rows, |scratch| {
      let ResampleScratch { ring, cached_row, acc_tail } = scratch;
      let ring = &mut ring[..ring_len];
      let cached_row = &mut cached_row[..ring_rows];
      let mut row_ptrs_stack: [*const i16; 32] = [std::ptr::null(); 32];
      let mut row_ws_stack: [i16; 32] = [0; 32];
      let mut w_pairs_stack: [__m256i; 16] = [_mm256_setzero_si256(); 16];
      let mut row_ptrs_heap: Vec<*const i16> = Vec::new();
      let mut row_ws_heap: Vec<i16> = Vec::new();

      for oy in 0..out_h {
        let sy_count = y_kernel.counts[oy] as usize;
        let cov_y = y_kernel.coverages_q14[oy];
        let out_row = &mut out_bytes[oy * row_stride..(oy + 1) * row_stride];
        if sy_count == 0 || cov_y <= 0 {
          out_row.fill(0);
          continue;
        }

        let sy_start = y_kernel.offsets[oy] as usize;
        let use_stack = sy_count <= 32;
        if !use_stack {
          row_ptrs_heap.clear();
          row_ws_heap.clear();
          row_ptrs_heap.reserve(sy_count);
          row_ws_heap.reserve(sy_count);
        }

        for ky in 0..sy_count {
          let src_y = y_kernel.indices[sy_start + ky].clamp(0, src_h as i32 - 1) as usize;
          let slot = src_y & ring_mask;
          let ring_base = slot * padded_stride;
          if cached_row[slot] != src_y as i32 {
            cached_row[slot] = src_y as i32;
            let s_row = &src_bytes[src_y * src_row_bytes..src_y * src_row_bytes + src_w * 4];
            let r_row = &mut ring[ring_base..ring_base + row_stride];
            unsafe {
              match fast_w {
                6 => hpass_row_avx2_6taps(s_row, x_kernel, out_w, r_row),
                8 => hpass_row_avx2_8taps(s_row, x_kernel, out_w, r_row),
                _ => hpass_row_avx2_dense(s_row, x_kernel, out_w, r_row),
              }
            }
          }
          let wy = y_kernel.weights[sy_start + ky];
          let ptr = unsafe { ring.as_ptr().add(ring_base) };
          if use_stack {
            row_ptrs_stack[ky] = ptr;
            row_ws_stack[ky] = wy;
          } else {
            row_ptrs_heap.push(ptr);
            row_ws_heap.push(wy);
          }
        }

        let row_ptrs = if use_stack { &row_ptrs_stack[..sy_count] } else { &row_ptrs_heap[..sy_count] };
        let row_ws = if use_stack { &row_ws_stack[..sy_count] } else { &row_ws_heap[..sy_count] };

        if x_kernel.all_unit_coverage && cov_y == 16384 {
          let pair_count = sy_count / 2;
          let has_odd = (sy_count & 1) != 0;
          if use_stack {
            for pk in 0..pair_count {
              let w0 = row_ws[pk * 2] as u16 as u32;
              let w1 = row_ws[pk * 2 + 1] as u16 as u32;
              w_pairs_stack[pk] = _mm256_set1_epi32(((w1 << 16) | w0) as i32);
            }
          }

          let out_ptr = out_row.as_mut_ptr();
          let mut c = 0usize;

          // 8 pixels (32 channels) per iteration on hoisted stack pointers
          if use_stack {
            let simd8_end = (out_w / 8) * 32;
            let odd_w = if has_odd {
              _mm256_set1_epi32(row_ws[sy_count - 1] as u16 as i32)
            } else {
              _mm256_setzero_si256()
            };
            while c < simd8_end {
              unsafe {
                let mut acc0_lo = bias256;
                let mut acc0_hi = bias256;
                let mut acc1_lo = bias256;
                let mut acc1_hi = bias256;
                for pk in 0..pair_count {
                  let wp = w_pairs_stack[pk];
                  let p0 = row_ptrs[pk * 2].add(c);
                  let p1 = row_ptrs[pk * 2 + 1].add(c);

                  let a0 = _mm256_loadu_si256(p0 as *const __m256i);
                  let a1 = _mm256_loadu_si256(p1 as *const __m256i);
                  acc0_lo = _mm256_add_epi32(acc0_lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(a0, a1), wp));
                  acc0_hi = _mm256_add_epi32(acc0_hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(a0, a1), wp));

                  let b0 = _mm256_loadu_si256(p0.add(16) as *const __m256i);
                  let b1 = _mm256_loadu_si256(p1.add(16) as *const __m256i);
                  acc1_lo = _mm256_add_epi32(acc1_lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(b0, b1), wp));
                  acc1_hi = _mm256_add_epi32(acc1_hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(b0, b1), wp));
                }
                if has_odd {
                  let zero = _mm256_setzero_si256();
                  let p_last = row_ptrs[sy_count - 1].add(c);
                  let a0 = _mm256_loadu_si256(p_last as *const __m256i);
                  acc0_lo = _mm256_add_epi32(acc0_lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(a0, zero), odd_w));
                  acc0_hi = _mm256_add_epi32(acc0_hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(a0, zero), odd_w));
                  let b0 = _mm256_loadu_si256(p_last.add(16) as *const __m256i);
                  acc1_lo = _mm256_add_epi32(acc1_lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(b0, zero), odd_w));
                  acc1_hi = _mm256_add_epi32(acc1_hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(b0, zero), odd_w));
                }

                let p0_16 = _mm256_packs_epi32(_mm256_srai_epi32::<18>(acc0_lo), _mm256_srai_epi32::<18>(acc0_hi));
                let u8_0 = _mm_packus_epi16(_mm256_castsi256_si128(p0_16), _mm256_extracti128_si256::<1>(p0_16));
                let p1_16 = _mm256_packs_epi32(_mm256_srai_epi32::<18>(acc1_lo), _mm256_srai_epi32::<18>(acc1_hi));
                let u8_1 = _mm_packus_epi16(_mm256_castsi256_si128(p1_16), _mm256_extracti128_si256::<1>(p1_16));

                let (out0, out1) = if is_opaque {
                  (_mm_or_si128(u8_0, opaque_mask), _mm_or_si128(u8_1, opaque_mask))
                } else {
                  (
                    _mm_min_epu8(u8_0, _mm_shuffle_epi8(u8_0, alpha_shuf)),
                    _mm_min_epu8(u8_1, _mm_shuffle_epi8(u8_1, alpha_shuf)),
                  )
                };
                _mm_storeu_si128(out_ptr.add(c) as *mut __m128i, out0);
                _mm_storeu_si128(out_ptr.add(c + 16) as *mut __m128i, out1);
              }
              c += 32;
            }
          }

          // 4 pixels (16 channels) remainder
          let simd4_end = (out_w / 4) * 16;
          while c < simd4_end {
            unsafe {
              let mut acc_lo = bias256;
              let mut acc_hi = bias256;
              for pk in 0..pair_count {
                let wp = if use_stack {
                  w_pairs_stack[pk]
                } else {
                  let w0 = row_ws[pk * 2] as u16 as u32;
                  let w1 = row_ws[pk * 2 + 1] as u16 as u32;
                  _mm256_set1_epi32(((w1 << 16) | w0) as i32)
                };
                let r0 = _mm256_loadu_si256(row_ptrs[pk * 2].add(c) as *const __m256i);
                let r1 = _mm256_loadu_si256(row_ptrs[pk * 2 + 1].add(c) as *const __m256i);
                acc_lo = _mm256_add_epi32(acc_lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(r0, r1), wp));
                acc_hi = _mm256_add_epi32(acc_hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(r0, r1), wp));
              }
              if has_odd {
                let zero = _mm256_setzero_si256();
                let wp = _mm256_set1_epi32(row_ws[sy_count - 1] as u16 as i32);
                let r0 = _mm256_loadu_si256(row_ptrs[sy_count - 1].add(c) as *const __m256i);
                acc_lo = _mm256_add_epi32(acc_lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(r0, zero), wp));
                acc_hi = _mm256_add_epi32(acc_hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(r0, zero), wp));
              }
              let packed16 = _mm256_packs_epi32(_mm256_srai_epi32::<18>(acc_lo), _mm256_srai_epi32::<18>(acc_hi));
              let u8_16 = _mm_packus_epi16(
                _mm256_castsi256_si128(packed16),
                _mm256_extracti128_si256::<1>(packed16),
              );
              let out0 = if is_opaque {
                _mm_or_si128(u8_16, opaque_mask)
              } else {
                _mm_min_epu8(u8_16, _mm_shuffle_epi8(u8_16, alpha_shuf))
              };
              _mm_storeu_si128(out_ptr.add(c) as *mut __m128i, out0);
            }
            c += 16;
          }

          // Scalar tail (< 4 pixels) using hoisted pointers
          for ox in (simd4_end / 4)..out_w {
            let d = ox * 4;
            let mut c0 = 1i32 << 17;
            let mut c1 = 1i32 << 17;
            let mut c2 = 1i32 << 17;
            let mut c3 = 1i32 << 17;
            for ky in 0..sy_count {
              let wy = row_ws[ky] as i32;
              unsafe {
                let p = row_ptrs[ky].add(d);
                c0 += (*p as i32) * wy;
                c1 += (*p.add(1) as i32) * wy;
                c2 += (*p.add(2) as i32) * wy;
                c3 += (*p.add(3) as i32) * wy;
              }
            }
            if is_opaque {
              out_row[d] = (c0 >> 18).clamp(0, 255) as u8;
              out_row[d + 1] = (c1 >> 18).clamp(0, 255) as u8;
              out_row[d + 2] = (c2 >> 18).clamp(0, 255) as u8;
              out_row[d + 3] = 255;
            } else {
              let a = (c3 >> 18).clamp(0, 255);
              out_row[d] = (c0 >> 18).clamp(0, a) as u8;
              out_row[d + 1] = (c1 >> 18).clamp(0, a) as u8;
              out_row[d + 2] = (c2 >> 18).clamp(0, a) as u8;
              out_row[d + 3] = a as u8;
            }
          }
        } else {
          if acc_tail.len() < row_stride {
            acc_tail.resize(row_stride, 0);
          }
          let acc_slice = &mut acc_tail[..row_stride];
          acc_slice.fill(1 << 17);
          for ky in 0..sy_count {
            let wy = row_ws[ky] as i32;
            let p = row_ptrs[ky];
            for i in 0..row_stride {
              acc_slice[i] += unsafe { *p.add(i) as i32 } * wy;
            }
          }
          finalize_row_scalar(acc_slice, x_kernel, cov_y, out_w, out_row);
        }
      }
    });
  }

  #[target_feature(enable = "sse4.1")]
  pub(super) unsafe fn resample_premul_sse41(
    src_bytes: &[u8],
    src_row_bytes: usize,
    src_w: usize,
    src_h: usize,
    x_kernel: &AxisKernelQ14,
    y_kernel: &AxisKernelQ14,
    out_w: usize,
    out_h: usize,
    out_bytes: &mut [u8],
    is_opaque: bool,
  ) {
    let mut ring_rows = 1usize;
    while ring_rows <= y_kernel.max_taps + 2 {
      ring_rows <<= 1;
    }
    let ring_mask = ring_rows - 1;
    let row_stride = out_w * 4;
    let padded_stride = (row_stride + 7) & !7;
    let ring_len = ring_rows * padded_stride;
    let alpha_shuf = _mm_setr_epi8(3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15);
    let opaque_mask = _mm_set1_epi32(0xff00_0000u32 as i32);

    with_scratch(ring_len, ring_rows, |scratch| {
      let ResampleScratch { ring, cached_row, acc_tail } = scratch;
      let ring = &mut ring[..ring_len];
      let cached_row = &mut cached_row[..ring_rows];
      let mut row_ptrs_vec: Vec<*const i16> = Vec::with_capacity(y_kernel.max_taps);
      let mut row_ws_vec: Vec<i16> = Vec::with_capacity(y_kernel.max_taps);

      for oy in 0..out_h {
        let sy_count = y_kernel.counts[oy] as usize;
        let cov_y = y_kernel.coverages_q14[oy];
        let out_row = &mut out_bytes[oy * row_stride..(oy + 1) * row_stride];
        if sy_count == 0 || cov_y <= 0 {
          out_row.fill(0);
          continue;
        }
        let sy_start = y_kernel.offsets[oy] as usize;
        row_ptrs_vec.clear();
        row_ws_vec.clear();
        for ky in 0..sy_count {
          let src_y = y_kernel.indices[sy_start + ky].clamp(0, src_h as i32 - 1) as usize;
          let slot = src_y & ring_mask;
          let ring_base = slot * padded_stride;
          if cached_row[slot] != src_y as i32 {
            cached_row[slot] = src_y as i32;
            let s_row = &src_bytes[src_y * src_row_bytes..src_y * src_row_bytes + src_w * 4];
            let r_row = &mut ring[ring_base..ring_base + row_stride];
            unsafe {
              hpass_row_sse41(s_row, x_kernel, out_w, r_row);
            }
          }
          row_ptrs_vec.push(unsafe { ring.as_ptr().add(ring_base) });
          row_ws_vec.push(y_kernel.weights[sy_start + ky]);
        }

        if x_kernel.all_unit_coverage && cov_y == 16384 {
          let simd_end = (out_w / 2) * 8;
          let mut c = 0usize;
          while c < simd_end {
            unsafe {
              let mut acc_lo = _mm_set1_epi32(1 << 17);
              let mut acc_hi = _mm_set1_epi32(1 << 17);
              let mut ky = 0usize;
              while ky + 2 <= sy_count {
                let r0 = _mm_loadu_si128(row_ptrs_vec[ky].add(c) as *const __m128i);
                let r1 = _mm_loadu_si128(row_ptrs_vec[ky + 1].add(c) as *const __m128i);
                let lo = _mm_unpacklo_epi16(r0, r1);
                let hi = _mm_unpackhi_epi16(r0, r1);
                let w0 = row_ws_vec[ky] as u16 as u32;
                let w1 = row_ws_vec[ky + 1] as u16 as u32;
                let w_pair = _mm_set1_epi32(((w1 << 16) | w0) as i32);
                acc_lo = _mm_add_epi32(acc_lo, _mm_madd_epi16(lo, w_pair));
                acc_hi = _mm_add_epi32(acc_hi, _mm_madd_epi16(hi, w_pair));
                ky += 2;
              }
              if ky < sy_count {
                let r0 = _mm_loadu_si128(row_ptrs_vec[ky].add(c) as *const __m128i);
                let zero = _mm_setzero_si128();
                let w_pair = _mm_set1_epi32(row_ws_vec[ky] as u16 as i32);
                acc_lo = _mm_add_epi32(acc_lo, _mm_madd_epi16(_mm_unpacklo_epi16(r0, zero), w_pair));
                acc_hi = _mm_add_epi32(acc_hi, _mm_madd_epi16(_mm_unpackhi_epi16(r0, zero), w_pair));
              }
              let packed16 = _mm_packs_epi32(_mm_srai_epi32::<18>(acc_lo), _mm_srai_epi32::<18>(acc_hi));
              let u8_8 = _mm_packus_epi16(packed16, packed16);
              let out0 = if is_opaque {
                _mm_or_si128(u8_8, opaque_mask)
              } else {
                _mm_min_epu8(u8_8, _mm_shuffle_epi8(u8_8, alpha_shuf))
              };
              _mm_storel_epi64(out_row.as_mut_ptr().add(c) as *mut __m128i, out0);
            }
            c += 8;
          }
          for ox in (simd_end / 4)..out_w {
            let d = ox * 4;
            let mut c0 = 1i32 << 17;
            let mut c1 = 1i32 << 17;
            let mut c2 = 1i32 << 17;
            let mut c3 = 1i32 << 17;
            for ky in 0..sy_count {
              let wy = row_ws_vec[ky] as i32;
              unsafe {
                let p = row_ptrs_vec[ky].add(d);
                c0 += (*p as i32) * wy;
                c1 += (*p.add(1) as i32) * wy;
                c2 += (*p.add(2) as i32) * wy;
                c3 += (*p.add(3) as i32) * wy;
              }
            }
            if is_opaque {
              out_row[d] = (c0 >> 18).clamp(0, 255) as u8;
              out_row[d + 1] = (c1 >> 18).clamp(0, 255) as u8;
              out_row[d + 2] = (c2 >> 18).clamp(0, 255) as u8;
              out_row[d + 3] = 255;
            } else {
              let a = (c3 >> 18).clamp(0, 255);
              out_row[d] = (c0 >> 18).clamp(0, a) as u8;
              out_row[d + 1] = (c1 >> 18).clamp(0, a) as u8;
              out_row[d + 2] = (c2 >> 18).clamp(0, a) as u8;
              out_row[d + 3] = a as u8;
            }
          }
        } else {
          if acc_tail.len() < row_stride {
            acc_tail.resize(row_stride, 0);
          }
          let acc_slice = &mut acc_tail[..row_stride];
          acc_slice.fill(1 << 17);
          for ky in 0..sy_count {
            let wy = row_ws_vec[ky] as i32;
            let p = row_ptrs_vec[ky];
            for i in 0..row_stride {
              acc_slice[i] += unsafe { *p.add(i) as i32 } * wy;
            }
          }
          finalize_row_scalar(acc_slice, x_kernel, cov_y, out_w, out_row);
        }
      }
    });
  }
}

//
// aarch64 ARM NEON SIMD Implementation (Neoverse-V2 / Apple Silicon / ARMv8-A baseline)
//

#[cfg(target_arch = "aarch64")]
mod arm_neon {
  use super::{AxisKernelQ14, ResampleScratch, finalize_row_scalar, with_scratch};
  use std::arch::aarch64::*;

  #[inline]
  unsafe fn hpass_px_neon_6(src: *const u8, w_ptr: *const i16, bias: int32x4_t) -> int16x4_t {
    unsafe {
      let w_vec = vld1q_s16(w_ptr);
      let p03 = vld1q_u8(src);
      let p45 = vld1_u8(src.add(16));
      let lo16 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(p03)));
      let hi16 = vreinterpretq_s16_u16(vmovl_high_u8(p03));
      let t16 = vreinterpretq_s16_u16(vmovl_u8(p45));

      let mut acc0 = vmlal_laneq_s16::<0>(bias, vget_low_s16(lo16), w_vec);
      let mut acc1 = vmlal_high_laneq_s16::<1>(vdupq_n_s32(0), lo16, w_vec);
      acc0 = vmlal_laneq_s16::<2>(acc0, vget_low_s16(hi16), w_vec);
      acc1 = vmlal_high_laneq_s16::<3>(acc1, hi16, w_vec);
      acc0 = vmlal_laneq_s16::<4>(acc0, vget_low_s16(t16), w_vec);
      acc1 = vmlal_high_laneq_s16::<5>(acc1, t16, w_vec);
      vshrn_n_s32(vaddq_s32(acc0, acc1), 10)
    }
  }

  unsafe fn hpass_row_neon_6taps(
    s_row: &[u8],
    x_kernel: &AxisKernelQ14,
    out_w: usize,
    r_row: &mut [i16],
  ) {
    let s_ptr = s_row.as_ptr();
    let r_ptr = r_row.as_mut_ptr();
    let starts = &x_kernel.fast_starts;
    let w8 = &x_kernel.fast_w8;
    let bias = unsafe { vdupq_n_s32(512) };

    let mut ox = 0usize;
    while ox + 2 <= out_w {
      unsafe {
        let sh0 = hpass_px_neon_6(s_ptr.add((starts[ox] as usize) * 4), w8[ox].as_ptr(), bias);
        let sh1 = hpass_px_neon_6(s_ptr.add((starts[ox + 1] as usize) * 4), w8[ox + 1].as_ptr(), bias);
        vst1q_s16(r_ptr.add(ox * 4), vcombine_s16(sh0, sh1));
      }
      ox += 2;
    }
    if ox < out_w {
      unsafe {
        let sh0 = hpass_px_neon_6(s_ptr.add((starts[ox] as usize) * 4), w8[ox].as_ptr(), bias);
        vst1_s16(r_ptr.add(ox * 4), sh0);
      }
    }
  }

  #[inline]
  unsafe fn hpass_px_neon_8(src: *const u8, w_ptr: *const i16, bias: int32x4_t) -> int16x4_t {
    unsafe {
      let w_vec = vld1q_s16(w_ptr);
      let p03 = vld1q_u8(src);
      let p47 = vld1q_u8(src.add(16));
      let lo0 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(p03)));
      let hi0 = vreinterpretq_s16_u16(vmovl_high_u8(p03));
      let lo1 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(p47)));
      let hi1 = vreinterpretq_s16_u16(vmovl_high_u8(p47));

      let mut acc0 = vmlal_laneq_s16::<0>(bias, vget_low_s16(lo0), w_vec);
      let mut acc1 = vmlal_high_laneq_s16::<1>(vdupq_n_s32(0), lo0, w_vec);
      acc0 = vmlal_laneq_s16::<2>(acc0, vget_low_s16(hi0), w_vec);
      acc1 = vmlal_high_laneq_s16::<3>(acc1, hi0, w_vec);
      acc0 = vmlal_laneq_s16::<4>(acc0, vget_low_s16(lo1), w_vec);
      acc1 = vmlal_high_laneq_s16::<5>(acc1, lo1, w_vec);
      acc0 = vmlal_laneq_s16::<6>(acc0, vget_low_s16(hi1), w_vec);
      acc1 = vmlal_high_laneq_s16::<7>(acc1, hi1, w_vec);
      vshrn_n_s32(vaddq_s32(acc0, acc1), 10)
    }
  }

  unsafe fn hpass_row_neon_8taps(
    s_row: &[u8],
    x_kernel: &AxisKernelQ14,
    out_w: usize,
    r_row: &mut [i16],
  ) {
    let s_ptr = s_row.as_ptr();
    let r_ptr = r_row.as_mut_ptr();
    let starts = &x_kernel.fast_starts;
    let w8 = &x_kernel.fast_w8;
    let bias = unsafe { vdupq_n_s32(512) };

    let mut ox = 0usize;
    while ox + 2 <= out_w {
      unsafe {
        let sh0 = hpass_px_neon_8(s_ptr.add((starts[ox] as usize) * 4), w8[ox].as_ptr(), bias);
        let sh1 = hpass_px_neon_8(s_ptr.add((starts[ox + 1] as usize) * 4), w8[ox + 1].as_ptr(), bias);
        vst1q_s16(r_ptr.add(ox * 4), vcombine_s16(sh0, sh1));
      }
      ox += 2;
    }
    if ox < out_w {
      unsafe {
        let sh0 = hpass_px_neon_8(s_ptr.add((starts[ox] as usize) * 4), w8[ox].as_ptr(), bias);
        vst1_s16(r_ptr.add(ox * 4), sh0);
      }
    }
  }

  unsafe fn hpass_row_neon_dense(
    s_row: &[u8],
    x_kernel: &AxisKernelQ14,
    out_w: usize,
    r_row: &mut [i16],
  ) {
    let s_ptr = s_row.as_ptr();
    let r_ptr = r_row.as_mut_ptr();
    let d_starts = &x_kernel.dense_starts;
    let d_offsets = &x_kernel.dense_offsets;
    let d_counts = &x_kernel.dense_counts;
    let d_weights = &x_kernel.dense_weights;

    for ox in 0..out_w {
      let span = d_counts[ox] as usize;
      let d = ox * 4;
      if span == 0 {
        unsafe {
          std::ptr::write_unaligned(r_ptr.add(d) as *mut u64, 0u64);
        }
        continue;
      }
      let start = d_starts[ox] as usize;
      let off = d_offsets[ox] as usize;
      unsafe {
        let mut p = s_ptr.add(start * 4);
        let mut w_ptr = d_weights.as_ptr().add(off);
        let mut acc0 = vdupq_n_s32(512);
        let mut acc1 = vdupq_n_s32(0);
        let mut k = 0usize;
        while k + 4 <= span {
          let p03 = vld1q_u8(p);
          let w4 = vld1_s16(w_ptr);
          let lo16 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(p03)));
          let hi16 = vreinterpretq_s16_u16(vmovl_high_u8(p03));
          acc0 = vmlal_lane_s16::<0>(acc0, vget_low_s16(lo16), w4);
          acc1 = vmlal_high_lane_s16::<1>(acc1, lo16, w4);
          acc0 = vmlal_lane_s16::<2>(acc0, vget_low_s16(hi16), w4);
          acc1 = vmlal_high_lane_s16::<3>(acc1, hi16, w4);
          p = p.add(16);
          w_ptr = w_ptr.add(4);
          k += 4;
        }
        while k + 2 <= span {
          let p01 = vld1_u8(p);
          let t16 = vreinterpretq_s16_u16(vmovl_u8(p01));
          acc0 = vmlal_n_s16(acc0, vget_low_s16(t16), *w_ptr);
          acc1 = vmlal_n_s16(acc1, vget_high_s16(t16), *w_ptr.add(1));
          p = p.add(8);
          w_ptr = w_ptr.add(2);
          k += 2;
        }
        if k < span {
          let p0 = std::ptr::read_unaligned(p as *const u32);
          let s16_0 = vreinterpret_s16_u16(vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(p0)))));
          acc0 = vmlal_n_s16(acc0, s16_0, *w_ptr);
        }
        let shifted = vshrn_n_s32(vaddq_s32(acc0, acc1), 10);
        vst1_s16(r_ptr.add(d), shifted);
      }
    }
  }

  #[inline]
  unsafe fn neon_vpass_4px_step_lane<const LANE: i32>(
    row_ptr: *const i16,
    c: usize,
    w_vec: int16x8_t,
    acc0: &mut int32x4_t,
    acc1: &mut int32x4_t,
    acc2: &mut int32x4_t,
    acc3: &mut int32x4_t,
  ) {
    unsafe {
      let r0 = vld1q_s16(row_ptr.add(c));
      let r1 = vld1q_s16(row_ptr.add(c + 8));
      *acc0 = vmlal_laneq_s16::<LANE>(*acc0, vget_low_s16(r0), w_vec);
      *acc1 = vmlal_high_laneq_s16::<LANE>(*acc1, r0, w_vec);
      *acc2 = vmlal_laneq_s16::<LANE>(*acc2, vget_low_s16(r1), w_vec);
      *acc3 = vmlal_high_laneq_s16::<LANE>(*acc3, r1, w_vec);
    }
  }

  pub(super) unsafe fn resample_premul_neon(
    src_bytes: &[u8],
    src_row_bytes: usize,
    src_w: usize,
    src_h: usize,
    x_kernel: &AxisKernelQ14,
    y_kernel: &AxisKernelQ14,
    out_w: usize,
    out_h: usize,
    out_bytes: &mut [u8],
    is_opaque: bool,
  ) {
    let mut ring_rows = 1usize;
    while ring_rows <= y_kernel.max_taps + 2 {
      ring_rows <<= 1;
    }
    let ring_mask = ring_rows - 1;
    let row_stride = out_w * 4;
    let padded_stride = (row_stride + 15) & !15;
    let ring_len = ring_rows * padded_stride;
    let fast_w = x_kernel.fast_w_width;

    let alpha_tbl_16 = unsafe {
      vld1q_u8([3u8, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15].as_ptr())
    };
    let alpha_tbl_8 = unsafe { vld1_u8([3u8, 3, 3, 3, 7, 7, 7, 7].as_ptr()) };
    let opaque_16 = unsafe { vreinterpretq_u8_u32(vdupq_n_u32(0xff00_0000)) };
    let opaque_8 = unsafe { vreinterpret_u8_u32(vdup_n_u32(0xff00_0000)) };
    let bias = unsafe { vdupq_n_s32(1 << 17) };

    with_scratch(ring_len, ring_rows, |scratch| {
      let ResampleScratch { ring, cached_row, acc_tail } = scratch;
      let ring = &mut ring[..ring_len];
      let cached_row = &mut cached_row[..ring_rows];
      let mut row_ptrs_stack: [*const i16; 32] = [std::ptr::null(); 32];
      let mut row_ws_stack: [i16; 32] = [0; 32];
      let mut row_ptrs_heap: Vec<*const i16> = Vec::new();
      let mut row_ws_heap: Vec<i16> = Vec::new();

      for oy in 0..out_h {
        let sy_count = y_kernel.counts[oy] as usize;
        let cov_y = y_kernel.coverages_q14[oy];
        let out_row = &mut out_bytes[oy * row_stride..(oy + 1) * row_stride];
        if sy_count == 0 || cov_y <= 0 {
          out_row.fill(0);
          continue;
        }

        let sy_start = y_kernel.offsets[oy] as usize;
        let use_stack = sy_count <= 32;
        if !use_stack {
          row_ptrs_heap.clear();
          row_ws_heap.clear();
          row_ptrs_heap.reserve(sy_count);
          row_ws_heap.reserve(sy_count);
        }

        for ky in 0..sy_count {
          let src_y = y_kernel.indices[sy_start + ky].clamp(0, src_h as i32 - 1) as usize;
          let slot = src_y & ring_mask;
          let ring_base = slot * padded_stride;
          if cached_row[slot] != src_y as i32 {
            cached_row[slot] = src_y as i32;
            let s_row = &src_bytes[src_y * src_row_bytes..src_y * src_row_bytes + src_w * 4];
            let r_row = &mut ring[ring_base..ring_base + row_stride];
            unsafe {
              match fast_w {
                6 => hpass_row_neon_6taps(s_row, x_kernel, out_w, r_row),
                8 => hpass_row_neon_8taps(s_row, x_kernel, out_w, r_row),
                _ => hpass_row_neon_dense(s_row, x_kernel, out_w, r_row),
              }
            }
          }
          let wy = y_kernel.weights[sy_start + ky];
          let ptr = unsafe { ring.as_ptr().add(ring_base) };
          if use_stack {
            row_ptrs_stack[ky] = ptr;
            row_ws_stack[ky] = wy;
          } else {
            row_ptrs_heap.push(ptr);
            row_ws_heap.push(wy);
          }
        }

        let row_ptrs = if use_stack { &row_ptrs_stack[..sy_count] } else { &row_ptrs_heap[..sy_count] };
        let row_ws = if use_stack { &row_ws_stack[..sy_count] } else { &row_ws_heap[..sy_count] };

        if x_kernel.all_unit_coverage && cov_y == 16384 {
          let out_ptr = out_row.as_mut_ptr();
          let simd4_end = (out_w / 4) * 16; // 4 pixels = 16 channels per NEON iteration
          let mut c = 0usize;

          if sy_count <= 8 {
            let mut w_pad = [0i16; 8];
            w_pad[..sy_count].copy_from_slice(row_ws);
            let w_vec = unsafe { vld1q_s16(w_pad.as_ptr()) };

            while c < simd4_end {
              unsafe {
                let mut acc0 = bias;
                let mut acc1 = bias;
                let mut acc2 = bias;
                let mut acc3 = bias;
                match sy_count {
                  4 => {
                    neon_vpass_4px_step_lane::<0>(row_ptrs[0], c, w_vec, &mut acc0, &mut acc1, &mut acc2, &mut acc3);
                    neon_vpass_4px_step_lane::<1>(row_ptrs[1], c, w_vec, &mut acc0, &mut acc1, &mut acc2, &mut acc3);
                    neon_vpass_4px_step_lane::<2>(row_ptrs[2], c, w_vec, &mut acc0, &mut acc1, &mut acc2, &mut acc3);
                    neon_vpass_4px_step_lane::<3>(row_ptrs[3], c, w_vec, &mut acc0, &mut acc1, &mut acc2, &mut acc3);
                  }
                  5 => {
                    neon_vpass_4px_step_lane::<0>(row_ptrs[0], c, w_vec, &mut acc0, &mut acc1, &mut acc2, &mut acc3);
                    neon_vpass_4px_step_lane::<1>(row_ptrs[1], c, w_vec, &mut acc0, &mut acc1, &mut acc2, &mut acc3);
                    neon_vpass_4px_step_lane::<2>(row_ptrs[2], c, w_vec, &mut acc0, &mut acc1, &mut acc2, &mut acc3);
                    neon_vpass_4px_step_lane::<3>(row_ptrs[3], c, w_vec, &mut acc0, &mut acc1, &mut acc2, &mut acc3);
                    neon_vpass_4px_step_lane::<4>(row_ptrs[4], c, w_vec, &mut acc0, &mut acc1, &mut acc2, &mut acc3);
                  }
                  6 => {
                    neon_vpass_4px_step_lane::<0>(row_ptrs[0], c, w_vec, &mut acc0, &mut acc1, &mut acc2, &mut acc3);
                    neon_vpass_4px_step_lane::<1>(row_ptrs[1], c, w_vec, &mut acc0, &mut acc1, &mut acc2, &mut acc3);
                    neon_vpass_4px_step_lane::<2>(row_ptrs[2], c, w_vec, &mut acc0, &mut acc1, &mut acc2, &mut acc3);
                    neon_vpass_4px_step_lane::<3>(row_ptrs[3], c, w_vec, &mut acc0, &mut acc1, &mut acc2, &mut acc3);
                    neon_vpass_4px_step_lane::<4>(row_ptrs[4], c, w_vec, &mut acc0, &mut acc1, &mut acc2, &mut acc3);
                    neon_vpass_4px_step_lane::<5>(row_ptrs[5], c, w_vec, &mut acc0, &mut acc1, &mut acc2, &mut acc3);
                  }
                  _ => {
                    for ky in 0..sy_count {
                      let wy = row_ws[ky];
                      let r0 = vld1q_s16(row_ptrs[ky].add(c));
                      let r1 = vld1q_s16(row_ptrs[ky].add(c + 8));
                      acc0 = vmlal_n_s16(acc0, vget_low_s16(r0), wy);
                      acc1 = vmlal_high_n_s16(acc1, r0, wy);
                      acc2 = vmlal_n_s16(acc2, vget_low_s16(r1), wy);
                      acc3 = vmlal_high_n_s16(acc3, r1, wy);
                    }
                  }
                }
                let p01 = vqmovn_high_s32(vqmovn_s32(vshrq_n_s32::<18>(acc0)), vshrq_n_s32::<18>(acc1));
                let p23 = vqmovn_high_s32(vqmovn_s32(vshrq_n_s32::<18>(acc2)), vshrq_n_s32::<18>(acc3));
                let u8_16 = vqmovun_high_s16(vqmovun_s16(p01), p23);
                let out_v = if is_opaque {
                  vorrq_u8(u8_16, opaque_16)
                } else {
                  vminq_u8(u8_16, vqtbl1q_u8(u8_16, alpha_tbl_16))
                };
                vst1q_u8(out_ptr.add(c), out_v);
              }
              c += 16;
            }
          } else {
            while c < simd4_end {
              unsafe {
                let mut acc0 = bias;
                let mut acc1 = bias;
                let mut acc2 = bias;
                let mut acc3 = bias;
                for ky in 0..sy_count {
                  let wy = row_ws[ky];
                  let r0 = vld1q_s16(row_ptrs[ky].add(c));
                  let r1 = vld1q_s16(row_ptrs[ky].add(c + 8));
                  acc0 = vmlal_n_s16(acc0, vget_low_s16(r0), wy);
                  acc1 = vmlal_high_n_s16(acc1, r0, wy);
                  acc2 = vmlal_n_s16(acc2, vget_low_s16(r1), wy);
                  acc3 = vmlal_high_n_s16(acc3, r1, wy);
                }
                let p01 = vqmovn_high_s32(vqmovn_s32(vshrq_n_s32::<18>(acc0)), vshrq_n_s32::<18>(acc1));
                let p23 = vqmovn_high_s32(vqmovn_s32(vshrq_n_s32::<18>(acc2)), vshrq_n_s32::<18>(acc3));
                let u8_16 = vqmovun_high_s16(vqmovun_s16(p01), p23);
                let out_v = if is_opaque {
                  vorrq_u8(u8_16, opaque_16)
                } else {
                  vminq_u8(u8_16, vqtbl1q_u8(u8_16, alpha_tbl_16))
                };
                vst1q_u8(out_ptr.add(c), out_v);
              }
              c += 16;
            }
          }

          // 2 pixels (8 channels) remainder
          let simd2_end = (out_w / 2) * 8;
          while c < simd2_end {
            unsafe {
              let mut acc_lo = bias;
              let mut acc_hi = bias;
              for ky in 0..sy_count {
                let wy = row_ws[ky];
                let r_vec = vld1q_s16(row_ptrs[ky].add(c));
                acc_lo = vmlal_n_s16(acc_lo, vget_low_s16(r_vec), wy);
                acc_hi = vmlal_high_n_s16(acc_hi, r_vec, wy);
              }
              let p01 = vqmovn_high_s32(vqmovn_s32(vshrq_n_s32::<18>(acc_lo)), vshrq_n_s32::<18>(acc_hi));
              let u8_8 = vqmovun_s16(p01);
              let out_v = if is_opaque {
                vorr_u8(u8_8, opaque_8)
              } else {
                let u8_16 = vcombine_u8(u8_8, u8_8);
                vmin_u8(u8_8, vqtbl1_u8(u8_16, alpha_tbl_8))
              };
              vst1_u8(out_ptr.add(c), out_v);
            }
            c += 8;
          }

          // Scalar tail (< 2 pixels) using hoisted pointers
          for ox in (simd2_end / 4)..out_w {
            let d = ox * 4;
            let mut c0 = 1i32 << 17;
            let mut c1 = 1i32 << 17;
            let mut c2 = 1i32 << 17;
            let mut c3 = 1i32 << 17;
            for ky in 0..sy_count {
              let wy = row_ws[ky] as i32;
              unsafe {
                let p = row_ptrs[ky].add(d);
                c0 += (*p as i32) * wy;
                c1 += (*p.add(1) as i32) * wy;
                c2 += (*p.add(2) as i32) * wy;
                c3 += (*p.add(3) as i32) * wy;
              }
            }
            if is_opaque {
              out_row[d] = (c0 >> 18).clamp(0, 255) as u8;
              out_row[d + 1] = (c1 >> 18).clamp(0, 255) as u8;
              out_row[d + 2] = (c2 >> 18).clamp(0, 255) as u8;
              out_row[d + 3] = 255;
            } else {
              let a = (c3 >> 18).clamp(0, 255);
              out_row[d] = (c0 >> 18).clamp(0, a) as u8;
              out_row[d + 1] = (c1 >> 18).clamp(0, a) as u8;
              out_row[d + 2] = (c2 >> 18).clamp(0, a) as u8;
              out_row[d + 3] = a as u8;
            }
          }
        } else {
          if acc_tail.len() < row_stride {
            acc_tail.resize(row_stride, 0);
          }
          let acc_slice = &mut acc_tail[..row_stride];
          acc_slice.fill(1 << 17);
          for ky in 0..sy_count {
            let wy = row_ws[ky] as i32;
            let p = row_ptrs[ky];
            for i in 0..row_stride {
              acc_slice[i] += unsafe { *p.add(i) as i32 } * wy;
            }
          }
          finalize_row_scalar(acc_slice, x_kernel, cov_y, out_w, out_row);
        }
      }
    });
  }
}

fn dispatch_resample_premul(
  src_bytes: &[u8],
  src_row_bytes: usize,
  src_w: usize,
  src_h: usize,
  x_kernel: &AxisKernelQ14,
  y_kernel: &AxisKernelQ14,
  out_w: usize,
  out_h: usize,
  out_bytes: &mut [u8],
  is_opaque: bool,
) {
  if src_w == 0 || src_h == 0 || out_w == 0 || out_h == 0 {
    return;
  }
  #[cfg(target_arch = "x86_64")]
  {
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("sse4.1") {
      unsafe {
        x86_simd::resample_premul_avx2(
          src_bytes,
          src_row_bytes,
          src_w,
          src_h,
          x_kernel,
          y_kernel,
          out_w,
          out_h,
          out_bytes,
          is_opaque,
        );
      }
      return;
    }
    if std::arch::is_x86_feature_detected!("sse4.1") {
      unsafe {
        x86_simd::resample_premul_sse41(
          src_bytes,
          src_row_bytes,
          src_w,
          src_h,
          x_kernel,
          y_kernel,
          out_w,
          out_h,
          out_bytes,
          is_opaque,
        );
      }
      return;
    }
  }
  #[cfg(target_arch = "aarch64")]
  {
    unsafe {
      arm_neon::resample_premul_neon(
        src_bytes,
        src_row_bytes,
        src_w,
        src_h,
        x_kernel,
        y_kernel,
        out_w,
        out_h,
        out_bytes,
        is_opaque,
      );
    }
    return;
  }
  #[allow(unreachable_code)]
  resample_premul_scalar(
    src_bytes,
    src_row_bytes,
    src_w,
    src_h,
    x_kernel,
    y_kernel,
    out_w,
    out_h,
    out_bytes,
  );
}

//
// SkImage Pixel Extraction & Public Entry Points
//

fn resample_with_sk_image(
  image: &SkImage,
  src_rect: &Rect,
  phys_x0: f32,
  phys_x1: f32,
  phys_y0: f32,
  phys_y1: f32,
  ix0: i32,
  iy0: i32,
  out_w: usize,
  out_h: usize,
) -> Option<SkImage> {
  let run = |src_bytes: &[u8],
             src_row_bytes: usize,
             src_w: usize,
             src_h: usize,
             color_type: ColorType,
             alpha_type: AlphaType,
             color_space: Option<ColorSpace>|
   -> Option<SkImage> {
    if src_w == 0 || src_h == 0 || src_row_bytes < src_w * 4 {
      return None;
    }
    if src_bytes.len() < (src_h - 1) * src_row_bytes + src_w * 4 {
      return None;
    }

    let x_kernel = build_axis_kernel_q14(
      src_rect.left,
      src_rect.width(),
      src_w as i32,
      phys_x0,
      phys_x1,
      ix0,
      out_w,
    );
    let y_kernel = build_axis_kernel_q14(
      src_rect.top,
      src_rect.height(),
      src_h as i32,
      phys_y0,
      phys_y1,
      iy0,
      out_h,
    );

    let is_opaque = alpha_type == AlphaType::Opaque
      && x_kernel.all_unit_coverage
      && y_kernel.all_unit_coverage;
    let out_alpha = if is_opaque {
      AlphaType::Opaque
    } else {
      AlphaType::Premul
    };

    let out_stride = out_w * 4;
    let total_bytes = out_h * out_stride;
    // Safe: dispatch_resample_premul unconditionally writes every byte of every row
    let mut out_buf: Vec<u8> = Vec::with_capacity(total_bytes);
    unsafe {
      out_buf.set_len(total_bytes);
    }
    dispatch_resample_premul(
      src_bytes,
      src_row_bytes,
      src_w,
      src_h,
      &x_kernel,
      &y_kernel,
      out_w,
      out_h,
      &mut out_buf,
      is_opaque,
    );

    let out_info = ImageInfo::new((out_w as i32, out_h as i32), color_type, out_alpha, color_space);
    images::raster_from_data(&out_info, skia_safe::Data::new_with_owner(out_buf), out_stride)
  };

  // Fast path 1: zero-copy direct Pixmap borrow when already N32 Premul/Opaque raster
  if let Some(pm) = image.peek_pixels()
    && matches!(pm.color_type(), ColorType::RGBA8888 | ColorType::BGRA8888)
    && matches!(pm.alpha_type(), AlphaType::Premul | AlphaType::Opaque)
    && let Some(bytes) = pm.bytes()
  {
    return run(
      bytes,
      pm.row_bytes(),
      pm.width() as usize,
      pm.height() as usize,
      pm.color_type(),
      pm.alpha_type(),
      image.color_space(),
    );
  }

  // Fast path 2: decode lazy SkImage into Skia's cached raster representation
  if let Some(raster) = image.make_raster_image(None, CachingHint::Allow)
    && let Some(pm) = raster.peek_pixels()
    && matches!(pm.color_type(), ColorType::RGBA8888 | ColorType::BGRA8888)
    && matches!(pm.alpha_type(), AlphaType::Premul | AlphaType::Opaque)
    && let Some(bytes) = pm.bytes()
  {
    return run(
      bytes,
      pm.row_bytes(),
      pm.width() as usize,
      pm.height() as usize,
      pm.color_type(),
      pm.alpha_type(),
      raster.color_space(),
    );
  }

  // Fallback path: convert non-N32 / Unpremul / GPU image via read_pixels into N32 Premul
  let info = ImageInfo::new_n32_premul(image.dimensions(), image.color_space());
  let stride = info.min_row_bytes();
  let mut converted = vec![0u8; info.compute_min_byte_size()];
  if !image.read_pixels(&info, &mut converted, stride, (0, 0), CachingHint::Allow) {
    return None;
  }
  run(
    &converted,
    stride,
    info.width() as usize,
    info.height() as usize,
    info.color_type(),
    AlphaType::Premul,
    info.color_space(),
  )
}

/// Resamples an entire `SkImage` directly to exact integer `(target_w, target_h)` using the active SIMD kernel.
pub fn resample_sk_image_exact(image: &SkImage, target_w: i32, target_h: i32) -> Option<SkImage> {
  if target_w <= 0 || target_h <= 0 || target_w as f32 > MAX_DIMENSION || target_h as f32 > MAX_DIMENSION {
    return None;
  }
  let dims = image.dimensions();
  if dims.width <= 0 || dims.height <= 0 {
    return None;
  }
  if dims.width == target_w && dims.height == target_h {
    return Some(image.clone());
  }

  let out_w = target_w as usize;
  let out_h = target_h as usize;
  let key = ResampledImageKey {
    src_unique_id: image.unique_id(),
    sx_q4: 0,
    sy_q4: 0,
    sw_q4: dims.width * 16,
    sh_q4: dims.height * 16,
    out_w: out_w as u16,
    out_h: out_h as u16,
    phase_x_q6: 0,
    phase_y_q6: 0,
    span_w_q6: (target_w as u32) * 64,
    span_h_q6: (target_h as u32) * 64,
  };

  let cache_mutex = IMAGE_CACHE.get_or_init(|| Mutex::new(ImageCache::new()));
  if let Ok(mut guard) = cache_mutex.lock()
    && let Some(hit) = guard.get(&key)
  {
    return Some(hit);
  }

  let src_rect = Rect::from_wh(dims.width as f32, dims.height as f32);
  let resampled = resample_with_sk_image(
    image,
    &src_rect,
    0.0,
    target_w as f32,
    0.0,
    target_h as f32,
    0,
    0,
    out_w,
    out_h,
  )?;

  if let Ok(mut guard) = cache_mutex.lock() {
    guard.put(key, resampled.clone(), out_w * out_h * 4);
  }
  Some(resampled)
}

/// Draws `image` (`src_rect` -> `dst_rect`) onto `canvas` using the active SIMD Premultiplied Subpixel kernel.
/// Returns `true` if handled, or `false` when caller should fall back to Skia's standard sampling
/// (e.g. 1:1 unscaled integer blit, rotated/skewed transform, or >4096px destination).
pub fn draw_lanczos_to_canvas(
  canvas: &SkCanvas,
  image: &SkImage,
  src_rect: &Rect,
  dst_rect: &Rect,
  paint: &Paint,
) -> bool {
  let device = canvas.local_to_device_as_3x3();
  if device.skew_x() != 0.0 || device.skew_y() != 0.0 || device.has_perspective() {
    return false;
  }
  let (sx_m, sy_m) = (device.scale_x(), device.scale_y());
  if !(sx_m.is_finite() && sy_m.is_finite() && sx_m > 0.0 && sy_m > 0.0) {
    return false;
  }

  let placed = device.map_rect(dst_rect).0;
  let snap = |v: f32| {
    let r = v.round();
    if (v - r).abs() < 1e-3 { r } else { v }
  };
  let px0 = snap(placed.left);
  let py0 = snap(placed.top);
  let px1 = snap(placed.right);
  let py1 = snap(placed.bottom);
  let pw = px1 - px0;
  let ph = py1 - py0;
  if !(pw > 0.0 && ph > 0.0 && pw <= MAX_DIMENSION && ph <= MAX_DIMENSION) {
    return false;
  }

  // Fast 1:1 unscaled path: snap destination origin to exact integer device pixel so 1:1 icons/logos never smear on .5 centering
  if (pw - src_rect.width()).abs() < 1e-2
    && (ph - src_rect.height()).abs() < 1e-2
    && (src_rect.left - src_rect.left.round()).abs() < 1e-2
    && (src_rect.top - src_rect.top.round()).abs() < 1e-2
  {
    let rx = px0.round();
    let ry = py0.round();
    let dev_rect = Rect::from_xywh(rx, ry, src_rect.width().round(), src_rect.height().round());
    let sampling = SamplingOptions::new(FilterMode::Nearest, MipmapMode::None);
    canvas.save();
    canvas.set_matrix(&Matrix::new_identity().into());
    canvas.draw_image_rect_with_sampling_options(
      image,
      Some((src_rect, skia_safe::canvas::SrcRectConstraint::Strict)),
      dev_rect,
      sampling,
      paint,
    );
    canvas.restore();
    return true;
  }

  let ix0 = px0.floor() as i32;
  let iy0 = py0.floor() as i32;
  let ix1 = (px1.ceil() as i32).max(ix0 + 1);
  let iy1 = (py1.ceil() as i32).max(iy0 + 1);
  let out_w = (ix1 - ix0) as usize;
  let out_h = (iy1 - iy0) as usize;
  if out_w > MAX_DIMENSION as usize || out_h > MAX_DIMENSION as usize {
    return false;
  }

  let phase_x_q6 = ((px0 - ix0 as f32) * 64.0).round() as i16;
  let phase_y_q6 = ((py0 - iy0 as f32) * 64.0).round() as i16;
  let span_w_q6 = ((pw * 64.0).round() as u32).max(1);
  let span_h_q6 = ((ph * 64.0).round() as u32).max(1);

  let q_px0 = ix0 as f32 + (phase_x_q6 as f32) / 64.0;
  let q_py0 = iy0 as f32 + (phase_y_q6 as f32) / 64.0;
  let q_px1 = q_px0 + (span_w_q6 as f32) / 64.0;
  let q_py1 = q_py0 + (span_h_q6 as f32) / 64.0;

  let key = ResampledImageKey {
    src_unique_id: image.unique_id(),
    sx_q4: (src_rect.left * 16.0).round() as i32,
    sy_q4: (src_rect.top * 16.0).round() as i32,
    sw_q4: (src_rect.width() * 16.0).round() as i32,
    sh_q4: (src_rect.height() * 16.0).round() as i32,
    out_w: out_w as u16,
    out_h: out_h as u16,
    phase_x_q6,
    phase_y_q6,
    span_w_q6,
    span_h_q6,
  };

  let cache_mutex = IMAGE_CACHE.get_or_init(|| Mutex::new(ImageCache::new()));
  let cached = cache_mutex.lock().ok().and_then(|mut g| g.get(&key));

  let Some(resampled) = cached.or_else(|| {
    let img = resample_with_sk_image(
      image, src_rect, q_px0, q_px1, q_py0, q_py1, ix0, iy0, out_w, out_h,
    )?;
    if let Ok(mut g) = cache_mutex.lock() {
      g.put(key, img.clone(), out_w * out_h * 4);
    }
    Some(img)
  }) else {
    return false;
  };

  // Blit at exact integer device coordinates [ix0, iy0, ix1, iy1] so Skia composites 1:1 with zero secondary blur
  let dev_rect = Rect::new(ix0 as f32, iy0 as f32, ix1 as f32, iy1 as f32);
  let sampling = SamplingOptions::new(FilterMode::Linear, MipmapMode::None);
  canvas.save();
  canvas.set_matrix(&Matrix::new_identity().into());
  canvas.draw_image_rect_with_sampling_options(&resampled, None, dev_rect, sampling, paint);
  canvas.restore();
  true
}

#[cfg(test)]
mod tests {
  use super::*;

  fn make_test_src(w: usize, h: usize, opaque: bool) -> Vec<u8> {
    let mut src = vec![0u8; w * h * 4];
    for y in 0..h {
      for x in 0..w {
        let p = (y * w + x) * 4;
        let a = if opaque { 255u8 } else { ((x * 17 + y * 31) % 256) as u8 };
        src[p] = (((x * 9 + y * 3) % 256) as u16 * a as u16 / 255) as u8;
        src[p + 1] = (((x * 5 + y * 13) % 256) as u16 * a as u16 / 255) as u8;
        src[p + 2] = (((x * 23 + y * 7) % 256) as u16 * a as u16 / 255) as u8;
        src[p + 3] = a;
      }
    }
    src
  }

  #[test]
  fn simd_matches_scalar_bit_exact() {
    let cases: &[(usize, usize, usize, usize, f32, f32, f32, f32)] = &[
      // 6-tap & 8-tap typical anime card scales
      (180, 180, 144, 144, 0.0, 0.0, 144.0, 144.0),
      (180, 180, 120, 120, 0.0, 0.0, 120.0, 120.0),
      (180, 180, 100, 100, 0.0, 0.0, 100.0, 100.0),
      // >8-tap dense downscale path
      (180, 180, 40, 40, 0.0, 0.0, 40.0, 40.0),
      // Odd & subpixel fractional coverage
      (73, 59, 37, 29, 0.0, 0.0, 37.0, 29.0),
      (73, 59, 16, 16, 0.0, 0.0, 16.0, 16.0),
      (73, 59, 32, 32, 109.6, 40.8, 31.2, 31.2),
      // Tiny source widths (< 6, odd, 1px)
      (1, 1, 1, 1, 0.0, 0.0, 1.0, 1.0),
      (3, 5, 2, 3, 0.0, 0.0, 2.0, 3.0),
      (5, 7, 13, 9, 0.0, 0.0, 13.0, 9.0),
      (7, 9, 5, 6, 0.0, 0.0, 5.0, 6.0),
      (9, 9, 1, 1, 0.0, 0.0, 1.0, 1.0),
    ];

    for kernel in [
      ResampleKernel::KeysCubic085,
      ResampleKernel::Lanczos2,
      ResampleKernel::Lanczos3,
    ] {
      for &opaque in &[false, true] {
        for &(src_w, src_h, out_w, out_h, px0, py0, pw, ph) in cases {
          let src = make_test_src(src_w, src_h, opaque);
          let ix0 = px0.floor() as i32;
          let iy0 = py0.floor() as i32;
          let xk = build_axis_kernel_q14_with(kernel, 0.0, src_w as f32, src_w as i32, px0, px0 + pw, ix0, out_w);
          let yk = build_axis_kernel_q14_with(kernel, 0.0, src_h as f32, src_h as i32, py0, py0 + ph, iy0, out_h);
          let is_opaque = opaque && xk.all_unit_coverage && yk.all_unit_coverage;

          let mut ref_out = vec![0u8; out_w * out_h * 4];
          let mut simd_out = vec![0u8; out_w * out_h * 4];
          resample_premul_scalar(&src, src_w * 4, src_w, src_h, &xk, &yk, out_w, out_h, &mut ref_out);
          dispatch_resample_premul(&src, src_w * 4, src_w, src_h, &xk, &yk, out_w, out_h, &mut simd_out, is_opaque);
          assert_eq!(
            ref_out, simd_out,
            "SIMD diverged from scalar for {:?} opaque={} {}x{} -> {}x{} (fast_w={})",
            kernel, opaque, src_w, src_h, out_w, out_h, xk.fast_w_width
          );
        }
      }
    }
  }

  #[test]
  fn white_on_transparent_never_produces_dark_fringe() {
    let (src_w, src_h) = (20usize, 20usize);
    let mut src = vec![0u8; src_w * src_h * 4];
    for y in 6..14 {
      for x in 6..14 {
        let p = (y * src_w + x) * 4;
        src[p..p + 4].copy_from_slice(&[255, 255, 255, 255]);
      }
    }
    let (out_w, out_h) = (11usize, 11usize);
    for kernel in [
      ResampleKernel::KeysCubic085,
      ResampleKernel::Lanczos2,
      ResampleKernel::Lanczos3,
    ] {
      let xk = build_axis_kernel_q14_with(kernel, 0.0, 20.0, 20, 0.0, 11.0, 0, out_w);
      let yk = build_axis_kernel_q14_with(kernel, 0.0, 20.0, 20, 0.0, 11.0, 0, out_h);
      let mut out = vec![0u8; out_w * out_h * 4];
      dispatch_resample_premul(&src, src_w * 4, src_w, src_h, &xk, &yk, out_w, out_h, &mut out, false);

      for px in out.chunks_exact(4) {
        let (r, g, b, a) = (px[0], px[1], px[2], px[3]);
        assert_eq!(r, a, "dark fringe R!=A for {:?}", kernel);
        assert_eq!(g, a, "dark fringe G!=A for {:?}", kernel);
        assert_eq!(b, a, "dark fringe B!=A for {:?}", kernel);
      }
    }
  }
}
