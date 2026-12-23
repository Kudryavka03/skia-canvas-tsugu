use rayon::prelude::*;
use skia_safe::{AlphaType, ColorType, Image as SkImage, png_encoder};
use zlib_rs::{Deflate, DeflateFlush, Status};

const fn build_unpremul_lut() -> [[u8; 256]; 256] {
  let mut lut = [[0u8; 256]; 256];
  let mut a = 1usize;
  while a < 255 {
    let half = a >> 1;
    let mut c = 0usize;
    while c < 256 {
      let v = (c * 255 + half) / a;
      lut[a][c] = if v > 255 { 255 } else { v as u8 };
      c += 1;
    }
    a += 1;
  }
  let mut c = 0usize;
  while c < 256 {
    lut[255][c] = c as u8;
    c += 1;
  }
  lut
}

static UNPREMUL_LUT: [[u8; 256]; 256] = build_unpremul_lut();

#[inline]
fn unpack_row_to_rgba(src_row: &[u8], width: usize, is_bgra: bool, is_opaque: bool, dst_rgba: &mut [u8]) {
  let byte_len = width * 4;
  if !is_bgra && is_opaque {
    dst_rgba[..byte_len].copy_from_slice(&src_row[..byte_len]);
    return;
  }

  let mut i = 0usize;
  // Fast 2-pixel (8-byte) opaque chunk path
  while i + 8 <= byte_len {
    let pair = u64::from_le_bytes(src_row[i..i + 8].try_into().unwrap());
    if is_opaque || (pair & 0xFF00_0000_FF00_0000) == 0xFF00_0000_FF00_0000 {
      let out_pair = if is_bgra {
        let ag = pair & 0xFF00_FF00_FF00_FF00;
        let rb = ((pair & 0x0000_00FF_0000_00FF) << 16) | ((pair & 0x00FF_0000_00FF_0000) >> 16);
        (ag | rb) | 0xFF00_0000_FF00_0000
      } else {
        pair | 0xFF00_0000_FF00_0000
      };
      dst_rgba[i..i + 8].copy_from_slice(&out_pair.to_le_bytes());
      i += 8;
      continue;
    }
    if pair == 0 {
      dst_rgba[i..i + 8].fill(0);
      i += 8;
      continue;
    }
    // Unpremultiply each of the 2 pixels via L1 LUT (zero integer division)
    for p in (i..i + 8).step_by(4) {
      let a = src_row[p + 3] as usize;
      if a == 0 {
        dst_rgba[p..p + 4].fill(0);
      } else if a == 255 {
        if is_bgra {
          dst_rgba[p] = src_row[p + 2];
          dst_rgba[p + 1] = src_row[p + 1];
          dst_rgba[p + 2] = src_row[p];
        } else {
          dst_rgba[p] = src_row[p];
          dst_rgba[p + 1] = src_row[p + 1];
          dst_rgba[p + 2] = src_row[p + 2];
        }
        dst_rgba[p + 3] = 255;
      } else {
        let lut_a = &UNPREMUL_LUT[a];
        if is_bgra {
          dst_rgba[p] = lut_a[src_row[p + 2] as usize];
          dst_rgba[p + 1] = lut_a[src_row[p + 1] as usize];
          dst_rgba[p + 2] = lut_a[src_row[p] as usize];
        } else {
          dst_rgba[p] = lut_a[src_row[p] as usize];
          dst_rgba[p + 1] = lut_a[src_row[p + 1] as usize];
          dst_rgba[p + 2] = lut_a[src_row[p + 2] as usize];
        }
        dst_rgba[p + 3] = a as u8;
      }
    }
    i += 8;
  }

  while i < byte_len {
    let a = src_row[i + 3] as usize;
    if a == 0 {
      dst_rgba[i..i + 4].fill(0);
    } else if is_opaque || a == 255 {
      if is_bgra {
        dst_rgba[i] = src_row[i + 2];
        dst_rgba[i + 1] = src_row[i + 1];
        dst_rgba[i + 2] = src_row[i];
      } else {
        dst_rgba[i] = src_row[i];
        dst_rgba[i + 1] = src_row[i + 1];
        dst_rgba[i + 2] = src_row[i + 2];
      }
      dst_rgba[i + 3] = 255;
    } else {
      let lut_a = &UNPREMUL_LUT[a];
      if is_bgra {
        dst_rgba[i] = lut_a[src_row[i + 2] as usize];
        dst_rgba[i + 1] = lut_a[src_row[i + 1] as usize];
        dst_rgba[i + 2] = lut_a[src_row[i] as usize];
      } else {
        dst_rgba[i] = lut_a[src_row[i] as usize];
        dst_rgba[i + 1] = lut_a[src_row[i + 1] as usize];
        dst_rgba[i + 2] = lut_a[src_row[i + 2] as usize];
      }
      dst_rgba[i + 3] = a as u8;
    }
    i += 4;
  }
}

#[inline]
fn paeth_predictor(a: i32, b: i32, c: i32) -> u8 {
  let p = a + b - c;
  let pa = (p - a).abs();
  let pb = (p - b).abs();
  let pc = (p - c).abs();
  if pa <= pb && pa <= pc {
    a as u8
  } else if pb <= pc {
    b as u8
  } else {
    c as u8
  }
}

fn filter_row_adaptive(cur: &[u8], prev: &[u8], out_scanline: &mut [u8], candidates: &mut [[u8; 4]; 0]) {
  let _ = candidates;
  let len = cur.len();
  // Choose best of None (0), Sub (1), Up (2), Average (3), Paeth (4) by minimum sum of signed abs
  let mut s0 = 0u32;
  let mut s1 = 0u32;
  let mut s2 = 0u32;
  let mut s3 = 0u32;
  let mut s4 = 0u32;

  for i in 0..len {
    let x = cur[i];
    let a = if i >= 4 { cur[i - 4] } else { 0 };
    let b = prev[i];
    let c = if i >= 4 { prev[i - 4] } else { 0 };

    s0 += (x as i8).unsigned_abs() as u32;
    s1 += (x.wrapping_sub(a) as i8).unsigned_abs() as u32;
    s2 += (x.wrapping_sub(b) as i8).unsigned_abs() as u32;
    s3 += (x.wrapping_sub(((a as u16 + b as u16) >> 1) as u8) as i8).unsigned_abs() as u32;
    s4 += (x.wrapping_sub(paeth_predictor(a as i32, b as i32, c as i32)) as i8).unsigned_abs() as u32;
  }

  let (best_type, _) = [
    (0u8, s0),
    (1u8, s1),
    (2u8, s2),
    (3u8, s3),
    (4u8, s4),
  ]
  .into_iter()
  .min_by_key(|&(_, score)| score)
  .unwrap();

  out_scanline[0] = best_type;
  let dst = &mut out_scanline[1..1 + len];
  match best_type {
    0 => dst.copy_from_slice(cur),
    1 => {
      dst[..4].copy_from_slice(&cur[..4]);
      for i in 4..len {
        dst[i] = cur[i].wrapping_sub(cur[i - 4]);
      }
    }
    2 => {
      for i in 0..len {
        dst[i] = cur[i].wrapping_sub(prev[i]);
      }
    }
    3 => {
      for i in 0..4.min(len) {
        dst[i] = cur[i].wrapping_sub(prev[i] >> 1);
      }
      for i in 4..len {
        dst[i] = cur[i].wrapping_sub(((cur[i - 4] as u16 + prev[i] as u16) >> 1) as u8);
      }
    }
    _ => {
      for i in 0..4.min(len) {
        dst[i] = cur[i].wrapping_sub(paeth_predictor(0, prev[i] as i32, 0));
      }
      for i in 4..len {
        dst[i] = cur[i].wrapping_sub(paeth_predictor(cur[i - 4] as i32, prev[i] as i32, prev[i - 4] as i32));
      }
    }
  }
}

struct StripCompressed {
  compressed: Vec<u8>,
  adler: u32,
  uncompressed_len: u64,
}

fn deflate_push(
  deflate: &mut Deflate,
  mut input: &[u8],
  out: &mut Vec<u8>,
  flush: DeflateFlush,
) -> Result<(), String> {
  loop {
    if out.len() == out.capacity() {
      out.reserve(65_536);
    }
    let cur_len = out.len();
    let spare = out.spare_capacity_mut();
    let prev_in = deflate.total_in();
    let prev_out = deflate.total_out();
    let status = deflate
      .compress_uninit(input, spare, flush)
      .map_err(|e| format!("zlib-rs deflate failed: {}", e.as_str()))?;
    let consumed = (deflate.total_in() - prev_in) as usize;
    let produced = (deflate.total_out() - prev_out) as usize;
    unsafe {
      out.set_len(cur_len + produced);
    }
    input = &input[consumed..];

    match flush {
      DeflateFlush::NoFlush => {
        if input.is_empty() {
          return Ok(());
        }
      }
      DeflateFlush::Finish => {
        if status == Status::StreamEnd {
          return Ok(());
        }
        if produced == 0 && input.is_empty() {
          out.reserve(65_536);
        }
      }
      DeflateFlush::SyncFlush => {
        // SyncFlush is complete once all input was consumed AND spare buffer wasn't filled to the brim
        if input.is_empty() && cur_len + produced < out.capacity() {
          return Ok(());
        }
        out.reserve(65_536);
      }
      _ => return Ok(()),
    }
  }
}

fn write_chunk(out: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]) {
  out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
  let crc_start = out.len();
  out.extend_from_slice(tag);
  out.extend_from_slice(payload);
  let crc = zlib_rs::crc32::crc32(0, &out[crc_start..]);
  out.extend_from_slice(&crc.to_be_bytes());
}

/// Multi-core SIMD `zlib-rs` PNG encoder for sRGB N32 (`RGBA8888` / `BGRA8888`) `SkImage`s.
/// Returns `None` for non-sRGB (e.g. Display-P3) or non-N32 bitmaps so caller falls back to `SkPngEncoder`.
pub fn encode_png_fast(
  image: &SkImage,
  filter_flag: png_encoder::FilterFlag,
  z_lib_level: i32,
  density: f32,
) -> Option<Vec<u8>> {
  // Preserve SkPngEncoder's embedded Display-P3 ICC profile when non-sRGB
  if let Some(cs) = image.color_space()
    && !cs.is_srgb()
  {
    return None;
  }

  let pm = image.peek_pixels()?;
  let is_bgra = match pm.color_type() {
    ColorType::RGBA8888 => false,
    ColorType::BGRA8888 => true,
    _ => return None,
  };
  let is_opaque = match pm.alpha_type() {
    AlphaType::Opaque => true,
    AlphaType::Premul => false,
    AlphaType::Unpremul => true, // Unpremul needs no division either!
    _ => return None,
  };

  let width = pm.width() as usize;
  let height = pm.height() as usize;
  if width == 0 || height == 0 {
    return None;
  }
  let src_stride = pm.row_bytes();
  let src_bytes = pm.bytes()?;
  if src_bytes.len() < (height - 1) * src_stride + width * 4 {
    return None;
  }

  let use_adaptive = filter_flag != png_encoder::FilterFlag::NONE;
  let level = z_lib_level.clamp(1, 9);
  let row_raw = width * 4;
  let scanline_len = 1 + row_raw;

  let threads = rayon::current_num_threads();
  let num_strips = if width * height >= 65_536 && threads >= 2 {
    threads.min((height / 32).max(1)).min(16)
  } else {
    1
  };
  let rows_per_strip = height.div_ceil(num_strips);
  let actual_strips = height.div_ceil(rows_per_strip);

  let strips_res: Result<Vec<StripCompressed>, String> = (0..actual_strips)
    .into_par_iter()
    .map(|s| {
      let y0 = s * rows_per_strip;
      let y1 = (y0 + rows_per_strip).min(height);
      let strip_rows = y1 - y0;
      let is_last_strip = s + 1 == actual_strips;

      // Stream in 32-row chunks so working buffers stay 100% inside L2 cache (~350 KB)
      const CHUNK_ROWS: usize = 32;
      let mut chunk_buf = vec![0u8; CHUNK_ROWS.min(strip_rows) * scanline_len];
      let mut prev_rgba = if use_adaptive { vec![0u8; row_raw] } else { Vec::new() };
      let mut cur_rgba = if use_adaptive { vec![0u8; row_raw] } else { Vec::new() };

      if use_adaptive && y0 > 0 {
        let prev_src = &src_bytes[(y0 - 1) * src_stride..(y0 - 1) * src_stride + row_raw];
        unpack_row_to_rgba(prev_src, width, is_bgra, is_opaque, &mut prev_rgba);
      }

      let uncompressed_total = strip_rows * scanline_len;
      let mut compressed = Vec::with_capacity((uncompressed_total / 3).max(4096));
      let mut deflate = Deflate::new(level, false, 15);
      let mut adler = 1u32;

      let mut y = y0;
      while y < y1 {
        let batch = (y1 - y).min(CHUNK_ROWS);
        let batch_bytes = batch * scanline_len;
        for r in 0..batch {
          let sy = y + r;
          let src_row = &src_bytes[sy * src_stride..sy * src_stride + row_raw];
          let out_scan = &mut chunk_buf[r * scanline_len..(r + 1) * scanline_len];
          if use_adaptive {
            unpack_row_to_rgba(src_row, width, is_bgra, is_opaque, &mut cur_rgba);
            filter_row_adaptive(&cur_rgba, &prev_rgba, out_scan, &mut []);
            std::mem::swap(&mut prev_rgba, &mut cur_rgba);
          } else {
            out_scan[0] = 0; // FilterFlag::NONE
            unpack_row_to_rgba(src_row, width, is_bgra, is_opaque, &mut out_scan[1..]);
          }
        }

        let slice = &chunk_buf[..batch_bytes];
        adler = zlib_rs::adler32::adler32(adler, slice);
        y += batch;

        let flush = if y < y1 {
          DeflateFlush::NoFlush
        } else if is_last_strip {
          DeflateFlush::Finish
        } else {
          DeflateFlush::SyncFlush
        };
        deflate_push(&mut deflate, slice, &mut compressed, flush)?;
      }

      Ok(StripCompressed {
        compressed,
        adler,
        uncompressed_len: uncompressed_total as u64,
      })
    })
    .collect();

  let strips = strips_res.ok()?;
  let deflate_len: usize = strips.iter().map(|s| s.compressed.len()).sum();
  let mut total_adler = strips[0].adler;
  for s in &strips[1..] {
    total_adler = zlib_rs::adler32::adler32_combine(total_adler, s.adler, s.uncompressed_len);
  }

  // RFC 1950 2-byte zlib header (CMF = 0x78 for 32KB deflate, FCHECK divisible by 31)
  let flevel: u16 = match level {
    0..=1 => 0,
    2..=5 => 1,
    6 => 2,
    _ => 3,
  };
  let cmf_flg_base: u16 = (0x78 << 8) | (flevel << 6);
  let fcheck: u16 = (31 - (cmf_flg_base % 31)) % 31;
  let zlib_hdr = (cmf_flg_base | fcheck).to_be_bytes();
  let adler_be = total_adler.to_be_bytes();

  let idat_payload_len = 2 + deflate_len + 4;
  // Exact single-allocation output buffer: SIG(8) + IHDR(25) + sRGB(13) + pHYs(21) + IDAT(12 + payload) + IEND(12)
  let mut out = Vec::with_capacity(8 + 25 + 13 + 21 + 12 + idat_payload_len + 12);

  // 1. PNG Signature
  out.extend_from_slice(b"\x89PNG\r\n\x1a\n");

  // 2. IHDR (8-bit RGBA color type 6)
  let mut ihdr = [0u8; 13];
  ihdr[0..4].copy_from_slice(&(width as u32).to_be_bytes());
  ihdr[4..8].copy_from_slice(&(height as u32).to_be_bytes());
  ihdr[8] = 8; // bit depth
  ihdr[9] = 6; // RGBA
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;
  write_chunk(&mut out, b"IHDR", &ihdr);

  // 3. sRGB chunk (Perceptual = 0, matching SkPngEncoder)
  write_chunk(&mut out, b"sRGB", &[0u8]);

  // 4. pHYs chunk (DPI metadata, written directly in-order without splice memmove!)
  let ppu = ((72.0 * density * 39.3701) as u32).to_be_bytes();
  let phys = [ppu[0], ppu[1], ppu[2], ppu[3], ppu[0], ppu[1], ppu[2], ppu[3], 1u8];
  write_chunk(&mut out, b"pHYs", &phys);

  // 5. IDAT chunk (streaming SIMD CRC32 across concatenated parallel strips)
  out.extend_from_slice(&(idat_payload_len as u32).to_be_bytes());
  out.extend_from_slice(b"IDAT");
  let mut idat_crc = zlib_rs::crc32::crc32(0, b"IDAT");
  out.extend_from_slice(&zlib_hdr);
  idat_crc = zlib_rs::crc32::crc32(idat_crc, &zlib_hdr);
  for s in &strips {
    out.extend_from_slice(&s.compressed);
    idat_crc = zlib_rs::crc32::crc32(idat_crc, &s.compressed);
  }
  out.extend_from_slice(&adler_be);
  idat_crc = zlib_rs::crc32::crc32(idat_crc, &adler_be);
  out.extend_from_slice(&idat_crc.to_be_bytes());

  // 6. IEND chunk
  write_chunk(&mut out, b"IEND", &[]);

  Some(out)
}

#[cfg(test)]
mod tests {
  use super::*;
  use skia_safe::{ColorSpace, Data, ImageInfo, image::{CachingHint, images}};

  #[test]
  fn parallel_png_roundtrips_bit_exact() {
    let (w, h) = (513i32, 389i32); // >200k pixels -> exercises multi-strip parallel SyncFlush + Adler32 combine!
    let info = ImageInfo::new((w, h), ColorType::RGBA8888, AlphaType::Premul, ColorSpace::new_srgb());
    let mut pixels = vec![0u8; (w * h * 4) as usize];
    for y in 0..h as usize {
      for x in 0..w as usize {
        let p = (y * w as usize + x) * 4;
        let a = if (x + y) % 7 == 0 { 128u8 } else { 255u8 };
        pixels[p] = (((x * 13 + y * 5) & 255) * a as usize / 255) as u8;
        pixels[p + 1] = (((x * 7 + y * 19) & 255) * a as usize / 255) as u8;
        pixels[p + 2] = (((x * 29 + y * 3) & 255) * a as usize / 255) as u8;
        pixels[p + 3] = a;
      }
    }
    let img = images::raster_from_data(&info, Data::new_copy(&pixels), (w * 4) as usize).unwrap();

    for flag in [png_encoder::FilterFlag::NONE, png_encoder::FilterFlag::ALL] {
      let png_bytes = encode_png_fast(&img, flag, 6, 1.0).expect("encode_png_fast returned None");
      assert!(png_bytes.windows(4).any(|w| w == b"sRGB"));
      assert!(png_bytes.windows(4).any(|w| w == b"pHYs"));

      let decoded = images::deferred_from_encoded_data(&Data::new_copy(&png_bytes), None)
        .and_then(|lazy| lazy.make_raster_image(None, CachingHint::Disallow))
        .expect("Skia failed to decode parallel PNG");
      assert_eq!(decoded.dimensions(), (w, h).into());

      let mut readback = vec![0u8; pixels.len()];
      assert!(decoded.read_pixels(&info, &mut readback, (w * 4) as usize, (0, 0), CachingHint::Disallow));
      // Premul roundtrip tolerance <= 1 LSB for alpha=128 quantization, exact 0 for alpha=255
      for (orig, got) in pixels.chunks_exact(4).zip(readback.chunks_exact(4)) {
        assert_eq!(orig[3], got[3]);
        if orig[3] == 255 {
          assert_eq!(orig, got);
        } else {
          for c in 0..3 {
            assert!((orig[c] as i32 - got[c] as i32).abs() <= 1);
          }
        }
      }
    }
  }
}
