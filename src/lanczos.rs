use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::{Mutex, OnceLock};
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

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct AxisKernelKey {
  src_start_q4: i32,
  src_span_q4: i32,
  src_limit: i32,
  phase_q6: i32,
  phys_span_q6: u32,
  out_len: u16,
}

#[derive(Clone)]
struct AxisKernelQ14 {
  offsets: Vec<u32>,
  counts: Vec<u16>,
  indices: Vec<i32>,
  weights: Vec<i16>,
  coverages_q14: Vec<i32>,
  all_unit_coverage: bool,
  max_taps: usize,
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
  hot: HashMap<AxisKernelKey, AxisKernelQ14, ahash::RandomState>,
  cold: HashMap<AxisKernelKey, AxisKernelQ14, ahash::RandomState>,
}

impl KernelCache {
  fn new() -> Self {
    Self {
      hot: HashMap::default(),
      cold: HashMap::default(),
    }
  }

  fn get(&mut self, key: &AxisKernelKey) -> Option<AxisKernelQ14> {
    if let Some(v) = self.hot.get(key) {
      return Some(v.clone());
    }
    let v = self.cold.remove(key)?;
    self.put(*key, v.clone());
    Some(v)
  }

  fn put(&mut self, key: AxisKernelKey, val: AxisKernelQ14) {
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
      // Evict the least-recently-used entry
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

static KERNEL_CACHE: OnceLock<Mutex<KernelCache>> = OnceLock::new();
static IMAGE_CACHE: OnceLock<Mutex<ImageCache>> = OnceLock::new();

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

fn build_axis_kernel_q14(
  src_start: f32,
  src_span: f32,
  src_limit: i32,
  phys0: f32,
  phys1: f32,
  int_start: i32,
  out_len: usize,
) -> AxisKernelQ14 {
  let key = AxisKernelKey {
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
  let support = 2.0 / filter_scale;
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

  let mut actual_max_taps = 1usize;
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

    if cov_q14 <= 0 {
      counts.push(0);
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
      let w = lanczos2(((i as f64 + 0.5) - center_src) * filter_scale);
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
  }

  let kernel = AxisKernelQ14 {
    offsets,
    counts,
    indices,
    weights,
    coverages_q14,
    all_unit_coverage,
    max_taps: actual_max_taps,
  };

  if let Ok(mut guard) = cache_mutex.lock() {
    guard.put(key, kernel.clone());
  }
  kernel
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
  use super::{AxisKernelQ14, finalize_row_scalar};
  use std::arch::x86_64::*;

  #[target_feature(enable = "sse4.1")]
  pub(super) unsafe fn hpass_row_sse41(
    s_row: &[u8],
    x_kernel: &AxisKernelQ14,
    out_w: usize,
    r_row: &mut [i16],
  ) {
    let s_ptr = s_row.as_ptr();
    let s_pixels = s_row.len() / 4;
    let r_ptr = r_row.as_mut_ptr();
    let idx_slice = &x_kernel.indices;
    let w_slice = &x_kernel.weights;

    for ox in 0..out_w {
      let sx_count = x_kernel.counts[ox] as usize;
      let d = ox * 4;
      if sx_count == 0 {
        unsafe {
          std::ptr::write_unaligned(r_ptr.add(d) as *mut u64, 0u64);
        }
        continue;
      }
      let sx_start = x_kernel.offsets[ox] as usize;
      unsafe {
        let mut acc = _mm_set1_epi32(512);
        let mut kx = 0usize;
        while kx + 2 <= sx_count {
          let i0 = (idx_slice[sx_start + kx] as usize).min(s_pixels - 1);
          let i1 = (idx_slice[sx_start + kx + 1] as usize).min(s_pixels - 1);
          let p0 = std::ptr::read_unaligned(s_ptr.add(i0 * 4) as *const i32);
          let p1 = std::ptr::read_unaligned(s_ptr.add(i1 * 4) as *const i32);
          let px01 = _mm_set_epi32(0, 0, p1, p0);
          let px16 = _mm_cvtepu8_epi16(px01);
          let interleaved = _mm_unpacklo_epi16(px16, _mm_srli_si128(px16, 8));

          let w0 = w_slice[sx_start + kx] as u16 as u32;
          let w1 = w_slice[sx_start + kx + 1] as u16 as u32;
          let w_pair = _mm_set1_epi32(((w1 << 16) | w0) as i32);
          acc = _mm_add_epi32(acc, _mm_madd_epi16(interleaved, w_pair));
          kx += 2;
        }
        if kx < sx_count {
          let i0 = (idx_slice[sx_start + kx] as usize).min(s_pixels - 1);
          let p0 = std::ptr::read_unaligned(s_ptr.add(i0 * 4) as *const i32);
          let px16 = _mm_cvtepu8_epi16(_mm_cvtsi32_si128(p0));
          let interleaved = _mm_unpacklo_epi16(px16, _mm_setzero_si128());
          let w0 = w_slice[sx_start + kx] as u16 as i32;
          let w_pair = _mm_set1_epi32(w0);
          acc = _mm_add_epi32(acc, _mm_madd_epi16(interleaved, w_pair));
        }

        let shifted = _mm_srai_epi32(acc, 10);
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
  ) {
    let mut ring_rows = 1usize;
    while ring_rows <= y_kernel.max_taps + 2 {
      ring_rows <<= 1;
    }
    let ring_mask = ring_rows - 1;
    let row_stride = out_w * 4;
    // Pad each ring row by 16 i16s so 256-bit loads remain safely in-bounds
    let padded_stride = (row_stride + 15) & !15;
    let mut ring = vec![0i16; ring_rows * padded_stride];
    let mut cached_row = vec![-1i32; ring_rows];
    let mut acc_tail = vec![0i32; row_stride];

    let alpha_shuf = _mm_setr_epi8(3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15);

    for oy in 0..out_h {
      let sy_count = y_kernel.counts[oy] as usize;
      let cov_y = y_kernel.coverages_q14[oy];
      let out_row = &mut out_bytes[oy * row_stride..(oy + 1) * row_stride];
      if sy_count == 0 || cov_y <= 0 {
        out_row.fill(0);
        continue;
      }

      let sy_start = y_kernel.offsets[oy] as usize;
      for ky in 0..sy_count {
        let src_y = y_kernel.indices[sy_start + ky].clamp(0, src_h as i32 - 1) as usize;
        let slot = src_y & ring_mask;
        if cached_row[slot] != src_y as i32 {
          cached_row[slot] = src_y as i32;
          let s_row = &src_bytes[src_y * src_row_bytes..src_y * src_row_bytes + src_w * 4];
          let ring_base = slot * padded_stride;
          let r_row = &mut ring[ring_base..ring_base + row_stride];
          unsafe {
            hpass_row_sse41(s_row, x_kernel, out_w, r_row);
          }
        }
      }

      if x_kernel.all_unit_coverage && cov_y == 16384 {
        let simd_end = (out_w / 4) * 16; // 4 pixels = 16 channels per AVX2 iteration
        let mut c = 0usize;
        while c < simd_end {
          unsafe {
            let mut acc_lo = _mm256_set1_epi32(1 << 17);
            let mut acc_hi = _mm256_set1_epi32(1 << 17);
            let mut ky = 0usize;
            while ky + 2 <= sy_count {
              let sy0 = y_kernel.indices[sy_start + ky].clamp(0, src_h as i32 - 1) as usize;
              let sy1 = y_kernel.indices[sy_start + ky + 1].clamp(0, src_h as i32 - 1) as usize;
              let p0 = ring.as_ptr().add((sy0 & ring_mask) * padded_stride + c);
              let p1 = ring.as_ptr().add((sy1 & ring_mask) * padded_stride + c);
              let r0 = _mm256_loadu_si256(p0 as *const __m256i);
              let r1 = _mm256_loadu_si256(p1 as *const __m256i);
              let lo = _mm256_unpacklo_epi16(r0, r1);
              let hi = _mm256_unpackhi_epi16(r0, r1);

              let w0 = y_kernel.weights[sy_start + ky] as u16 as u32;
              let w1 = y_kernel.weights[sy_start + ky + 1] as u16 as u32;
              let w_pair = _mm256_set1_epi32(((w1 << 16) | w0) as i32);
              acc_lo = _mm256_add_epi32(acc_lo, _mm256_madd_epi16(lo, w_pair));
              acc_hi = _mm256_add_epi32(acc_hi, _mm256_madd_epi16(hi, w_pair));
              ky += 2;
            }
            if ky < sy_count {
              let sy0 = y_kernel.indices[sy_start + ky].clamp(0, src_h as i32 - 1) as usize;
              let p0 = ring.as_ptr().add((sy0 & ring_mask) * padded_stride + c);
              let r0 = _mm256_loadu_si256(p0 as *const __m256i);
              let zero = _mm256_setzero_si256();
              let lo = _mm256_unpacklo_epi16(r0, zero);
              let hi = _mm256_unpackhi_epi16(r0, zero);
              let w0 = y_kernel.weights[sy_start + ky] as u16 as i32;
              let w_pair = _mm256_set1_epi32(w0);
              acc_lo = _mm256_add_epi32(acc_lo, _mm256_madd_epi16(lo, w_pair));
              acc_hi = _mm256_add_epi32(acc_hi, _mm256_madd_epi16(hi, w_pair));
            }

            let s_lo = _mm256_srai_epi32(acc_lo, 18);
            let s_hi = _mm256_srai_epi32(acc_hi, 18);
            let packed16 = _mm256_packs_epi32(s_lo, s_hi);
            let lane0 = _mm256_castsi256_si128(packed16);
            let lane1 = _mm256_extracti128_si256(packed16, 1);
            let u8_16 = _mm_packus_epi16(lane0, lane1);
            let alpha_rep = _mm_shuffle_epi8(u8_16, alpha_shuf);
            let clamped = _mm_min_epu8(u8_16, alpha_rep);
            _mm_storeu_si128(out_row.as_mut_ptr().add(c) as *mut __m128i, clamped);
          }
          c += 16;
        }

        // Remainder (< 4 pixels)
        for ox in (simd_end / 4)..out_w {
          let d = ox * 4;
          let mut c0 = 1i32 << 17;
          let mut c1 = 1i32 << 17;
          let mut c2 = 1i32 << 17;
          let mut c3 = 1i32 << 17;
          for ky in 0..sy_count {
            let sy0 = y_kernel.indices[sy_start + ky].clamp(0, src_h as i32 - 1) as usize;
            let wy = y_kernel.weights[sy_start + ky] as i32;
            let rb = (sy0 & ring_mask) * padded_stride + d;
            c0 += (ring[rb] as i32) * wy;
            c1 += (ring[rb + 1] as i32) * wy;
            c2 += (ring[rb + 2] as i32) * wy;
            c3 += (ring[rb + 3] as i32) * wy;
          }
          let a = (c3 >> 18).clamp(0, 255);
          out_row[d] = (c0 >> 18).clamp(0, a) as u8;
          out_row[d + 1] = (c1 >> 18).clamp(0, a) as u8;
          out_row[d + 2] = (c2 >> 18).clamp(0, a) as u8;
          out_row[d + 3] = a as u8;
        }
      } else {
        acc_tail.fill(1 << 17);
        for ky in 0..sy_count {
          let sy0 = y_kernel.indices[sy_start + ky].clamp(0, src_h as i32 - 1) as usize;
          let wy = y_kernel.weights[sy_start + ky] as i32;
          let r_row = &ring[(sy0 & ring_mask) * padded_stride..(sy0 & ring_mask) * padded_stride + row_stride];
          for i in 0..row_stride {
            acc_tail[i] += (r_row[i] as i32) * wy;
          }
        }
        finalize_row_scalar(&acc_tail, x_kernel, cov_y, out_w, out_row);
      }
    }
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
  ) {
    let mut ring_rows = 1usize;
    while ring_rows <= y_kernel.max_taps + 2 {
      ring_rows <<= 1;
    }
    let ring_mask = ring_rows - 1;
    let row_stride = out_w * 4;
    let padded_stride = (row_stride + 7) & !7;
    let mut ring = vec![0i16; ring_rows * padded_stride];
    let mut cached_row = vec![-1i32; ring_rows];
    let mut acc_tail = vec![0i32; row_stride];
    let alpha_shuf = _mm_setr_epi8(3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15);

    for oy in 0..out_h {
      let sy_count = y_kernel.counts[oy] as usize;
      let cov_y = y_kernel.coverages_q14[oy];
      let out_row = &mut out_bytes[oy * row_stride..(oy + 1) * row_stride];
      if sy_count == 0 || cov_y <= 0 {
        out_row.fill(0);
        continue;
      }
      let sy_start = y_kernel.offsets[oy] as usize;
      for ky in 0..sy_count {
        let src_y = y_kernel.indices[sy_start + ky].clamp(0, src_h as i32 - 1) as usize;
        let slot = src_y & ring_mask;
        if cached_row[slot] != src_y as i32 {
          cached_row[slot] = src_y as i32;
          let s_row = &src_bytes[src_y * src_row_bytes..src_y * src_row_bytes + src_w * 4];
          let ring_base = slot * padded_stride;
          let r_row = &mut ring[ring_base..ring_base + row_stride];
          unsafe {
            hpass_row_sse41(s_row, x_kernel, out_w, r_row);
          }
        }
      }

      if x_kernel.all_unit_coverage && cov_y == 16384 {
        let simd_end = (out_w / 2) * 8; // 2 pixels = 8 channels per SSE4.1 iteration
        let mut c = 0usize;
        while c < simd_end {
          unsafe {
            let mut acc_lo = _mm_set1_epi32(1 << 17);
            let mut acc_hi = _mm_set1_epi32(1 << 17);
            let mut ky = 0usize;
            while ky + 2 <= sy_count {
              let sy0 = y_kernel.indices[sy_start + ky].clamp(0, src_h as i32 - 1) as usize;
              let sy1 = y_kernel.indices[sy_start + ky + 1].clamp(0, src_h as i32 - 1) as usize;
              let p0 = ring.as_ptr().add((sy0 & ring_mask) * padded_stride + c);
              let p1 = ring.as_ptr().add((sy1 & ring_mask) * padded_stride + c);
              let r0 = _mm_loadu_si128(p0 as *const __m128i);
              let r1 = _mm_loadu_si128(p1 as *const __m128i);
              let lo = _mm_unpacklo_epi16(r0, r1);
              let hi = _mm_unpackhi_epi16(r0, r1);
              let w0 = y_kernel.weights[sy_start + ky] as u16 as u32;
              let w1 = y_kernel.weights[sy_start + ky + 1] as u16 as u32;
              let w_pair = _mm_set1_epi32(((w1 << 16) | w0) as i32);
              acc_lo = _mm_add_epi32(acc_lo, _mm_madd_epi16(lo, w_pair));
              acc_hi = _mm_add_epi32(acc_hi, _mm_madd_epi16(hi, w_pair));
              ky += 2;
            }
            if ky < sy_count {
              let sy0 = y_kernel.indices[sy_start + ky].clamp(0, src_h as i32 - 1) as usize;
              let p0 = ring.as_ptr().add((sy0 & ring_mask) * padded_stride + c);
              let r0 = _mm_loadu_si128(p0 as *const __m128i);
              let zero = _mm_setzero_si128();
              let lo = _mm_unpacklo_epi16(r0, zero);
              let hi = _mm_unpackhi_epi16(r0, zero);
              let w0 = y_kernel.weights[sy_start + ky] as u16 as i32;
              let w_pair = _mm_set1_epi32(w0);
              acc_lo = _mm_add_epi32(acc_lo, _mm_madd_epi16(lo, w_pair));
              acc_hi = _mm_add_epi32(acc_hi, _mm_madd_epi16(hi, w_pair));
            }
            let s_lo = _mm_srai_epi32(acc_lo, 18);
            let s_hi = _mm_srai_epi32(acc_hi, 18);
            let packed16 = _mm_packs_epi32(s_lo, s_hi);
            let u8_8 = _mm_packus_epi16(packed16, packed16);
            let alpha_rep = _mm_shuffle_epi8(u8_8, alpha_shuf);
            let clamped = _mm_min_epu8(u8_8, alpha_rep);
            _mm_storel_epi64(out_row.as_mut_ptr().add(c) as *mut __m128i, clamped);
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
            let sy0 = y_kernel.indices[sy_start + ky].clamp(0, src_h as i32 - 1) as usize;
            let wy = y_kernel.weights[sy_start + ky] as i32;
            let rb = (sy0 & ring_mask) * padded_stride + d;
            c0 += (ring[rb] as i32) * wy;
            c1 += (ring[rb + 1] as i32) * wy;
            c2 += (ring[rb + 2] as i32) * wy;
            c3 += (ring[rb + 3] as i32) * wy;
          }
          let a = (c3 >> 18).clamp(0, 255);
          out_row[d] = (c0 >> 18).clamp(0, a) as u8;
          out_row[d + 1] = (c1 >> 18).clamp(0, a) as u8;
          out_row[d + 2] = (c2 >> 18).clamp(0, a) as u8;
          out_row[d + 3] = a as u8;
        }
      } else {
        acc_tail.fill(1 << 17);
        for ky in 0..sy_count {
          let sy0 = y_kernel.indices[sy_start + ky].clamp(0, src_h as i32 - 1) as usize;
          let wy = y_kernel.weights[sy_start + ky] as i32;
          let r_row = &ring[(sy0 & ring_mask) * padded_stride..(sy0 & ring_mask) * padded_stride + row_stride];
          for i in 0..row_stride {
            acc_tail[i] += (r_row[i] as i32) * wy;
          }
        }
        finalize_row_scalar(&acc_tail, x_kernel, cov_y, out_w, out_row);
      }
    }
  }
}

//
// aarch64 ARM NEON SIMD Implementation (Neoverse-V2 / Apple Silicon / ARMv8-A baseline)
//

#[cfg(target_arch = "aarch64")]
mod arm_neon {
  use super::{AxisKernelQ14, finalize_row_scalar};
  use std::arch::aarch64::*;

  #[inline]
  unsafe fn hpass_row_neon(
    s_row: &[u8],
    x_kernel: &AxisKernelQ14,
    out_w: usize,
    r_row: &mut [i16],
  ) {
    let s_ptr = s_row.as_ptr();
    let s_pixels = s_row.len() / 4;
    let r_ptr = r_row.as_mut_ptr();
    let idx_slice = &x_kernel.indices;
    let w_slice = &x_kernel.weights;

    for ox in 0..out_w {
      let sx_count = x_kernel.counts[ox] as usize;
      let d = ox * 4;
      if sx_count == 0 {
        unsafe {
          std::ptr::write_unaligned(r_ptr.add(d) as *mut u64, 0u64);
        }
        continue;
      }
      let sx_start = x_kernel.offsets[ox] as usize;
      unsafe {
        let mut acc0 = vdupq_n_s32(512);
        let mut acc1 = vdupq_n_s32(0);
        let mut kx = 0usize;
        while kx + 2 <= sx_count {
          let i0 = (idx_slice[sx_start + kx] as usize).min(s_pixels - 1);
          let i1 = (idx_slice[sx_start + kx + 1] as usize).min(s_pixels - 1);
          let p0 = std::ptr::read_unaligned(s_ptr.add(i0 * 4) as *const u32);
          let p1 = std::ptr::read_unaligned(s_ptr.add(i1 * 4) as *const u32);
          let s16_0 = vreinterpret_s16_u16(vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(p0)))));
          let s16_1 = vreinterpret_s16_u16(vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(p1)))));
          acc0 = vmlal_n_s16(acc0, s16_0, w_slice[sx_start + kx]);
          acc1 = vmlal_n_s16(acc1, s16_1, w_slice[sx_start + kx + 1]);
          kx += 2;
        }
        if kx < sx_count {
          let i0 = (idx_slice[sx_start + kx] as usize).min(s_pixels - 1);
          let p0 = std::ptr::read_unaligned(s_ptr.add(i0 * 4) as *const u32);
          let s16_0 = vreinterpret_s16_u16(vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(p0)))));
          acc0 = vmlal_n_s16(acc0, s16_0, w_slice[sx_start + kx]);
        }
        let acc = vaddq_s32(acc0, acc1);
        let shifted = vshrn_n_s32(acc, 10);
        vst1_s16(r_ptr.add(d), shifted);
      }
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
  ) {
    let mut ring_rows = 1usize;
    while ring_rows <= y_kernel.max_taps + 2 {
      ring_rows <<= 1;
    }
    let ring_mask = ring_rows - 1;
    let row_stride = out_w * 4;
    let padded_stride = (row_stride + 7) & !7;
    let mut ring = vec![0i16; ring_rows * padded_stride];
    let mut cached_row = vec![-1i32; ring_rows];
    let mut acc_tail = vec![0i32; row_stride];
    let alpha_tbl = unsafe { vld1_u8([3u8, 3, 3, 3, 7, 7, 7, 7].as_ptr()) };

    for oy in 0..out_h {
      let sy_count = y_kernel.counts[oy] as usize;
      let cov_y = y_kernel.coverages_q14[oy];
      let out_row = &mut out_bytes[oy * row_stride..(oy + 1) * row_stride];
      if sy_count == 0 || cov_y <= 0 {
        out_row.fill(0);
        continue;
      }

      let sy_start = y_kernel.offsets[oy] as usize;
      for ky in 0..sy_count {
        let src_y = y_kernel.indices[sy_start + ky].clamp(0, src_h as i32 - 1) as usize;
        let slot = src_y & ring_mask;
        if cached_row[slot] != src_y as i32 {
          cached_row[slot] = src_y as i32;
          let s_row = &src_bytes[src_y * src_row_bytes..src_y * src_row_bytes + src_w * 4];
          let ring_base = slot * padded_stride;
          let r_row = &mut ring[ring_base..ring_base + row_stride];
          unsafe {
            hpass_row_neon(s_row, x_kernel, out_w, r_row);
          }
        }
      }

      if x_kernel.all_unit_coverage && cov_y == 16384 {
        let simd_end = (out_w / 2) * 8; // 2 pixels = 8 channels per NEON iteration
        let mut c = 0usize;
        while c < simd_end {
          unsafe {
            let mut acc_lo = vdupq_n_s32(1 << 17);
            let mut acc_hi = vdupq_n_s32(1 << 17);
            for ky in 0..sy_count {
              let sy0 = y_kernel.indices[sy_start + ky].clamp(0, src_h as i32 - 1) as usize;
              let wy = y_kernel.weights[sy_start + ky];
              let r_vec = vld1q_s16(ring.as_ptr().add((sy0 & ring_mask) * padded_stride + c));
              acc_lo = vmlal_n_s16(acc_lo, vget_low_s16(r_vec), wy);
              acc_hi = vmlal_high_n_s16(acc_hi, r_vec, wy);
            }
            let s_lo = vshrq_n_s32(acc_lo, 18);
            let s_hi = vshrq_n_s32(acc_hi, 18);
            let p01 = vqmovn_high_s32(vqmovn_s32(s_lo), s_hi);
            let u8_8 = vqmovun_s16(p01);
            let u8_16 = vcombine_u8(u8_8, u8_8);
            let alpha_rep = vqtbl1_u8(u8_16, alpha_tbl);
            let clamped = vmin_u8(u8_8, alpha_rep);
            vst1_u8(out_row.as_mut_ptr().add(c), clamped);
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
            let sy0 = y_kernel.indices[sy_start + ky].clamp(0, src_h as i32 - 1) as usize;
            let wy = y_kernel.weights[sy_start + ky] as i32;
            let rb = (sy0 & ring_mask) * padded_stride + d;
            c0 += (ring[rb] as i32) * wy;
            c1 += (ring[rb + 1] as i32) * wy;
            c2 += (ring[rb + 2] as i32) * wy;
            c3 += (ring[rb + 3] as i32) * wy;
          }
          let a = (c3 >> 18).clamp(0, 255);
          out_row[d] = (c0 >> 18).clamp(0, a) as u8;
          out_row[d + 1] = (c1 >> 18).clamp(0, a) as u8;
          out_row[d + 2] = (c2 >> 18).clamp(0, a) as u8;
          out_row[d + 3] = a as u8;
        }
      } else {
        acc_tail.fill(1 << 17);
        for ky in 0..sy_count {
          let sy0 = y_kernel.indices[sy_start + ky].clamp(0, src_h as i32 - 1) as usize;
          let wy = y_kernel.weights[sy_start + ky] as i32;
          let r_row = &ring[(sy0 & ring_mask) * padded_stride..(sy0 & ring_mask) * padded_stride + row_stride];
          for i in 0..row_stride {
            acc_tail[i] += (r_row[i] as i32) * wy;
          }
        }
        finalize_row_scalar(&acc_tail, x_kernel, cov_y, out_w, out_row);
      }
    }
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

    // If fractional edge coverage introduces partial alpha on an Opaque source, output must be Premul
    let out_alpha = if alpha_type == AlphaType::Opaque
      && x_kernel.all_unit_coverage
      && y_kernel.all_unit_coverage
    {
      AlphaType::Opaque
    } else {
      AlphaType::Premul
    };

    let out_stride = out_w * 4;
    let mut out_buf = vec![0u8; out_h * out_stride];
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

/// Resamples an entire `SkImage` directly to exact integer `(target_w, target_h)` using SIMD Lanczos-2.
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

/// Draws `image` (`src_rect` -> `dst_rect`) onto `canvas` using SIMD Premultiplied Subpixel Lanczos-2.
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

  #[test]
  fn simd_matches_scalar_bit_exact() {
    let (src_w, src_h) = (73usize, 59usize);
    let mut src = vec![0u8; src_w * src_h * 4];
    for y in 0..src_h {
      for x in 0..src_w {
        let p = (y * src_w + x) * 4;
        let a = ((x * 17 + y * 31) % 256) as u8;
        // Valid premultiplied pixels: C <= A
        src[p] = (((x * 9 + y * 3) % 256) as u16 * a as u16 / 255) as u8;
        src[p + 1] = (((x * 5 + y * 13) % 256) as u16 * a as u16 / 255) as u8;
        src[p + 2] = (((x * 23 + y * 7) % 256) as u16 * a as u16 / 255) as u8;
        src[p + 3] = a;
      }
    }

    for &(out_w, out_h, px0, py0, pw, ph) in &[
      (37usize, 29usize, 0.0f32, 0.0f32, 37.0f32, 29.0f32),
      (16usize, 16usize, 0.0f32, 0.0f32, 16.0f32, 16.0f32),
      (32usize, 32usize, 109.6f32, 40.8f32, 31.2f32, 31.2f32),
    ] {
      let ix0 = px0.floor() as i32;
      let iy0 = py0.floor() as i32;
      let xk = build_axis_kernel_q14(0.0, src_w as f32, src_w as i32, px0, px0 + pw, ix0, out_w);
      let yk = build_axis_kernel_q14(0.0, src_h as f32, src_h as i32, py0, py0 + ph, iy0, out_h);

      let mut ref_out = vec![0u8; out_w * out_h * 4];
      let mut simd_out = vec![0u8; out_w * out_h * 4];
      resample_premul_scalar(&src, src_w * 4, src_w, src_h, &xk, &yk, out_w, out_h, &mut ref_out);
      dispatch_resample_premul(&src, src_w * 4, src_w, src_h, &xk, &yk, out_w, out_h, &mut simd_out);
      assert_eq!(ref_out, simd_out, "SIMD output diverged from scalar for {}x{}", out_w, out_h);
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
    let xk = build_axis_kernel_q14(0.0, 20.0, 20, 0.0, 11.0, 0, out_w);
    let yk = build_axis_kernel_q14(0.0, 20.0, 20, 0.0, 11.0, 0, out_h);
    let mut out = vec![0u8; out_w * out_h * 4];
    dispatch_resample_premul(&src, src_w * 4, src_w, src_h, &xk, &yk, out_w, out_h, &mut out);

    for px in out.chunks_exact(4) {
      let (r, g, b, a) = (px[0], px[1], px[2], px[3]);
      // Every non-zero alpha pixel of pure white on transparent must stay pure premul white (R=G=B=A)
      assert_eq!(r, a);
      assert_eq!(g, a);
      assert_eq!(b, a);
    }
  }
}
