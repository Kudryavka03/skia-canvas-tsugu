use rayon::prelude::*;
use skia_safe::{ColorType, Image as SkImage};
use std::sync::OnceLock;

/// Runtime kill-switch: `SKIA_CANVAS_FAST_JPEG=0|false|off` falls back to SkJpegEncoder.
#[inline]
fn fast_jpeg_enabled() -> bool {
  static ENABLED: OnceLock<bool> = OnceLock::new();
  *ENABLED.get_or_init(|| match std::env::var("SKIA_CANVAS_FAST_JPEG") {
    Ok(v) => !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off"),
    Err(_) => true,
  })
}

// ITU-T T.81 Annex K standard luminance quantization table (natural row-major order)
const STD_LUMA_QUANT: [u8; 64] = [
  16, 11, 10, 16, 24, 40, 51, 61,
  12, 12, 14, 19, 26, 58, 60, 55,
  14, 13, 16, 24, 40, 57, 69, 56,
  14, 17, 22, 29, 51, 87, 80, 62,
  18, 22, 37, 56, 68, 109, 103, 77,
  24, 35, 55, 64, 81, 104, 113, 92,
  49, 64, 78, 87, 103, 121, 120, 101,
  72, 92, 95, 98, 112, 100, 103, 99,
];

// ITU-T T.81 Annex K standard chrominance quantization table (natural row-major order)
const STD_CHROMA_QUANT: [u8; 64] = [
  17, 18, 24, 47, 99, 99, 99, 99,
  18, 21, 26, 66, 99, 99, 99, 99,
  24, 26, 56, 99, 99, 99, 99, 99,
  47, 66, 99, 99, 99, 99, 99, 99,
  99, 99, 99, 99, 99, 99, 99, 99,
  99, 99, 99, 99, 99, 99, 99, 99,
  99, 99, 99, 99, 99, 99, 99, 99,
  99, 99, 99, 99, 99, 99, 99, 99,
];

// Natural-order index for each zigzag position z in 0..64
const ZIGZAG: [usize; 64] = [
   0,  1,  8, 16,  9,  2,  3, 10,
  17, 24, 32, 25, 18, 11,  4,  5,
  12, 19, 26, 33, 40, 48, 41, 34,
  27, 20, 13,  6,  7, 14, 21, 28,
  35, 42, 49, 56, 57, 50, 43, 36,
  29, 22, 15, 23, 30, 37, 44, 51,
  58, 59, 52, 45, 38, 31, 39, 46,
  53, 60, 61, 54, 47, 55, 62, 63,
];

// ITU-T T.81 §K.3.3 standard Huffman tables
const DC_LUMA_BITS: [u8; 16] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
const DC_LUMA_VALS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

const DC_CHROMA_BITS: [u8; 16] = [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0];
const DC_CHROMA_VALS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

const AC_LUMA_BITS: [u8; 16] = [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 125];
const AC_LUMA_VALS: [u8; 162] = [
  0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12,
  0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
  0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08,
  0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0,
  0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16,
  0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28,
  0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39,
  0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
  0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59,
  0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
  0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79,
  0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
  0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98,
  0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7,
  0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6,
  0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5,
  0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4,
  0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
  0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea,
  0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
  0xf9, 0xfa,
];

const AC_CHROMA_BITS: [u8; 16] = [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 119];
const AC_CHROMA_VALS: [u8; 162] = [
  0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21,
  0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
  0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91,
  0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0,
  0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34,
  0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26,
  0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38,
  0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
  0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58,
  0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
  0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78,
  0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
  0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96,
  0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5,
  0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4,
  0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3,
  0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2,
  0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda,
  0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9,
  0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
  0xf9, 0xfa,
];

// IJG jfdctint.c constants (CONST_BITS = 13, PASS1_BITS = 2)
const CONST_BITS: i32 = 13;
const PASS1_BITS: i32 = 2;
const FIX_0_298631336: i32 = 2446;
const FIX_0_390180644: i32 = 3196;
const FIX_0_541196100: i32 = 4433;
const FIX_0_765366865: i32 = 6270;
const FIX_0_899976223: i32 = 7373;
const FIX_1_175875602: i32 = 9633;
const FIX_1_501321110: i32 = 12299;
const FIX_1_847759065: i32 = 15137;
const FIX_1_961570560: i32 = 16069;
const FIX_2_053119869: i32 = 16819;
const FIX_2_562915447: i32 = 20995;
const FIX_3_072711026: i32 = 25172;

// Division-free reciprocal quantization table for d = qval * 8 (d in 8..=2040).
#[repr(align(32))]
#[derive(Clone, Copy)]
struct QuantTable {
  raw: [u8; 64],
  half: [u16; 64],
  recip: [u16; 64],
  #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
  shift_mul: [u16; 64],
  #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
  neg_shift: [i16; 64],
  #[cfg_attr(not(any(test, not(any(target_arch = "x86_64", target_arch = "aarch64")))), allow(dead_code))]
  shift_b: [u8; 64],
}

impl QuantTable {
  fn from_base(base: &[u8; 64], quality: u32) -> Self {
    let q = quality.clamp(1, 100);
    let scale = if q < 50 { 5000 / q } else { 200 - q * 2 };
    let mut raw = [0u8; 64];
    let mut half = [0u16; 64];
    let mut recip = [0u16; 64];
    let mut shift_mul = [0u16; 64];
    let mut neg_shift = [0i16; 64];
    let mut shift_b = [0u8; 64];

    for i in 0..64 {
      let qval = ((base[i] as u32 * scale + 50) / 100).clamp(1, 255);
      raw[i] = qval as u8;
      let d = qval * 8;
      half[i] = (d >> 1) as u16;
      let b = 32 - (d - 1).leading_zeros(); // 2^(b-1) < d <= 2^b, b in 3..=11
      if (d & (d - 1)) == 0 {
        recip[i] = 0;
      } else {
        recip[i] = (((1u64 << (16 + b)) + d as u64 - 1) / d as u64 - 65536) as u16;
      }
      shift_mul[i] = 1u16 << (16 - b);
      neg_shift[i] = -(b as i16);
      shift_b[i] = b as u8;
    }

    Self { raw, half, recip, shift_mul, neg_shift, shift_b }
  }
}

#[derive(Clone, Copy)]
struct HuffLut {
  dc_luma: [(u16, u8); 12],
  dc_chroma: [(u16, u8); 12],
  ac_luma: [(u16, u8); 256],
  ac_chroma: [(u16, u8); 256],
}

const fn build_huff_dc(bits: &[u8; 16], vals: &[u8; 12]) -> [(u16, u8); 12] {
  let mut lut = [(0u16, 0u8); 12];
  let mut code: u16 = 0;
  let mut k: usize = 0;
  let mut len: usize = 0;
  while len < 16 {
    let mut j: u8 = 0;
    while j < bits[len] {
      let sym = vals[k] as usize;
      lut[sym] = (code, (len + 1) as u8);
      code += 1;
      k += 1;
      j += 1;
    }
    code <<= 1;
    len += 1;
  }
  lut
}

const fn build_huff_ac(bits: &[u8; 16], vals: &[u8; 162]) -> [(u16, u8); 256] {
  let mut lut = [(0u16, 0u8); 256];
  let mut code: u16 = 0;
  let mut k: usize = 0;
  let mut len: usize = 0;
  while len < 16 {
    let mut j: u8 = 0;
    while j < bits[len] {
      let sym = vals[k] as usize;
      lut[sym] = (code, (len + 1) as u8);
      code += 1;
      k += 1;
      j += 1;
    }
    code <<= 1;
    len += 1;
  }
  lut
}

static HUFF_LUT: HuffLut = HuffLut {
  dc_luma: build_huff_dc(&DC_LUMA_BITS, &DC_LUMA_VALS),
  dc_chroma: build_huff_dc(&DC_CHROMA_BITS, &DC_CHROMA_VALS),
  ac_luma: build_huff_ac(&AC_LUMA_BITS, &AC_LUMA_VALS),
  ac_chroma: build_huff_ac(&AC_CHROMA_BITS, &AC_CHROMA_VALS),
};

// Category (bit length) for |v| in 0..=2047
#[inline(always)]
fn jpeg_category(v: i32) -> (u32, u32) {
  let abs_v = v.unsigned_abs();
  let cat = 32 - abs_v.leading_zeros();
  let amp = if v >= 0 { abs_v } else { (v - 1) as u32 & ((1u32 << cat) - 1) };
  (cat, amp)
}

#[inline(always)]
fn has_ff_byte(word: u32) -> bool {
  let inv = !word;
  (inv.wrapping_sub(0x0101_0101) & word & 0x8080_8080) != 0
}

struct BitWriter {
  bits: u64,
  nbits: u32,
  out: Vec<u8>,
}

impl BitWriter {
  #[inline]
  fn with_capacity(cap: usize) -> Self {
    Self { bits: 0, nbits: 0, out: Vec::with_capacity(cap) }
  }

  #[inline(always)]
  fn emit_byte(&mut self, b: u8) {
    self.out.push(b);
    if b == 0xFF {
      self.out.push(0x00);
    }
  }

  #[inline(always)]
  fn emit_u32(&mut self, word: u32) {
    if !has_ff_byte(word) {
      self.out.extend_from_slice(&word.to_be_bytes());
    } else {
      self.emit_byte((word >> 24) as u8);
      self.emit_byte((word >> 16) as u8);
      self.emit_byte((word >> 8) as u8);
      self.emit_byte(word as u8);
    }
  }

  #[inline(always)]
  fn put_bits(&mut self, code: u32, len: u32) {
    debug_assert!(len <= 27);
    self.bits = (self.bits << len) | (code as u64);
    self.nbits += len;
    if self.nbits >= 32 {
      self.nbits -= 32;
      let word = (self.bits >> self.nbits) as u32;
      self.emit_u32(word);
    }
  }

  #[inline]
  fn finish_strip(&mut self) {
    while self.nbits >= 8 {
      self.nbits -= 8;
      let b = (self.bits >> self.nbits) as u8;
      self.emit_byte(b);
    }
    if self.nbits > 0 {
      let pad = 8 - self.nbits;
      let b = ((self.bits << pad) | ((1u64 << pad) - 1)) as u8;
      self.nbits = 0;
      self.emit_byte(b);
    }
  }
}

#[inline(always)]
fn descale(x: i32, n: u32) -> i32 {
  (x + (1 << (n - 1))) >> n
}

// Clamp DC to [-1024, 1023], AC to [-1023, 1023] for Baseline JPEG compliance.
#[inline(always)]
fn clamp_coeff(i: usize, v: i32) -> i16 {
  if i == 0 {
    v.clamp(-1024, 1023) as i16
  } else {
    v.clamp(-1023, 1023) as i16
  }
}

#[inline(always)]
fn quant_scalar_one(x: i16, half: u16, recip: u16, shift_b: u8) -> i32 {
  let sign = x >> 15; // 0 or -1
  let abs_x = (x ^ sign).wrapping_sub(sign) as u16;
  let t = abs_x.wrapping_add(half);
  let hi = ((t as u32 * recip as u32) >> 16) as u16;
  let q_abs = (t.wrapping_add(hi) >> shift_b) as i16;
  ((q_abs ^ sign).wrapping_sub(sign)) as i32
}

// Exact scalar 2D IJG integer fdct_islow + reciprocal quantization (kept as reference & fallback).
#[cfg_attr(any(target_arch = "x86_64", target_arch = "aarch64"), allow(dead_code))]
fn fdct_and_quant_scalar(block: &[i16; 64], qt: &QuantTable, out: &mut [i16; 64]) {
  let mut ws = [0i32; 64];

  // Pass 1: rows
  for r in 0..8 {
    let i = r * 8;
    let tmp0 = block[i] as i32 + block[i + 7] as i32;
    let tmp7 = block[i] as i32 - block[i + 7] as i32;
    let tmp1 = block[i + 1] as i32 + block[i + 6] as i32;
    let tmp6 = block[i + 1] as i32 - block[i + 6] as i32;
    let tmp2 = block[i + 2] as i32 + block[i + 5] as i32;
    let tmp5 = block[i + 2] as i32 - block[i + 5] as i32;
    let tmp3 = block[i + 3] as i32 + block[i + 4] as i32;
    let tmp4 = block[i + 3] as i32 - block[i + 4] as i32;

    let tmp10 = tmp0 + tmp3;
    let tmp13 = tmp0 - tmp3;
    let tmp11 = tmp1 + tmp2;
    let tmp12 = tmp1 - tmp2;

    ws[i] = (tmp10 + tmp11) << PASS1_BITS;
    ws[i + 4] = (tmp10 - tmp11) << PASS1_BITS;

    let z1 = (tmp12 + tmp13) * FIX_0_541196100;
    ws[i + 2] = descale(z1 + tmp13 * FIX_0_765366865, (CONST_BITS - PASS1_BITS) as u32);
    ws[i + 6] = descale(z1 + tmp12 * (-FIX_1_847759065), (CONST_BITS - PASS1_BITS) as u32);

    let mut z1 = tmp4 + tmp7;
    let mut z2 = tmp5 + tmp6;
    let mut z3 = tmp4 + tmp6;
    let mut z4 = tmp5 + tmp7;
    let z5 = (z3 + z4) * FIX_1_175875602;

    let t4 = tmp4 * FIX_0_298631336;
    let t5 = tmp5 * FIX_2_053119869;
    let t6 = tmp6 * FIX_3_072711026;
    let t7 = tmp7 * FIX_1_501321110;

    z1 *= -FIX_0_899976223;
    z2 *= -FIX_2_562915447;
    z3 = z3 * (-FIX_1_961570560) + z5;
    z4 = z4 * (-FIX_0_390180644) + z5;

    ws[i + 7] = descale(t4 + z1 + z3, (CONST_BITS - PASS1_BITS) as u32);
    ws[i + 5] = descale(t5 + z2 + z4, (CONST_BITS - PASS1_BITS) as u32);
    ws[i + 3] = descale(t6 + z2 + z3, (CONST_BITS - PASS1_BITS) as u32);
    ws[i + 1] = descale(t7 + z1 + z4, (CONST_BITS - PASS1_BITS) as u32);
  }

  // Pass 2: columns + quantize
  for c in 0..8 {
    let tmp0 = ws[c] + ws[56 + c];
    let tmp7 = ws[c] - ws[56 + c];
    let tmp1 = ws[8 + c] + ws[48 + c];
    let tmp6 = ws[8 + c] - ws[48 + c];
    let tmp2 = ws[16 + c] + ws[40 + c];
    let tmp5 = ws[16 + c] - ws[40 + c];
    let tmp3 = ws[24 + c] + ws[32 + c];
    let tmp4 = ws[24 + c] - ws[32 + c];

    let tmp10 = tmp0 + tmp3;
    let tmp13 = tmp0 - tmp3;
    let tmp11 = tmp1 + tmp2;
    let tmp12 = tmp1 - tmp2;

    let d0 = descale(tmp10 + tmp11, PASS1_BITS as u32) as i16;
    let d4 = descale(tmp10 - tmp11, PASS1_BITS as u32) as i16;

    let z1 = (tmp12 + tmp13) * FIX_0_541196100;
    let d2 = descale(z1 + tmp13 * FIX_0_765366865, (CONST_BITS + PASS1_BITS) as u32) as i16;
    let d6 = descale(z1 + tmp12 * (-FIX_1_847759065), (CONST_BITS + PASS1_BITS) as u32) as i16;

    let mut z1 = tmp4 + tmp7;
    let mut z2 = tmp5 + tmp6;
    let mut z3 = tmp4 + tmp6;
    let mut z4 = tmp5 + tmp7;
    let z5 = (z3 + z4) * FIX_1_175875602;

    let t4 = tmp4 * FIX_0_298631336;
    let t5 = tmp5 * FIX_2_053119869;
    let t6 = tmp6 * FIX_3_072711026;
    let t7 = tmp7 * FIX_1_501321110;

    z1 *= -FIX_0_899976223;
    z2 *= -FIX_2_562915447;
    z3 = z3 * (-FIX_1_961570560) + z5;
    z4 = z4 * (-FIX_0_390180644) + z5;

    let d7 = descale(t4 + z1 + z3, (CONST_BITS + PASS1_BITS) as u32) as i16;
    let d5 = descale(t5 + z2 + z4, (CONST_BITS + PASS1_BITS) as u32) as i16;
    let d3 = descale(t6 + z2 + z3, (CONST_BITS + PASS1_BITS) as u32) as i16;
    let d1 = descale(t7 + z1 + z4, (CONST_BITS + PASS1_BITS) as u32) as i16;

    let vals = [d0, d1, d2, d3, d4, d5, d6, d7];
    for r in 0..8 {
      let idx = r * 8 + c;
      out[idx] = clamp_coeff(
        idx,
        quant_scalar_one(vals[r], qt.half[idx], qt.recip[idx], qt.shift_b[idx]),
      );
    }
  }
}

#[inline(always)]
fn rgb_to_y(r: i32, g: i32, b: i32) -> i16 {
  (((19595 * r + 38470 * g + 7471 * b + 32768) >> 16) - 128) as i16
}

#[inline(always)]
fn rgb_to_cb(r: i32, g: i32, b: i32) -> i16 {
  ((-11059 * r - 21709 * g + 32768 * b + 32767) >> 16) as i16
}

#[inline(always)]
fn rgb_to_cr(r: i32, g: i32, b: i32) -> i16 {
  ((32768 * r - 27439 * g - 5329 * b + 32767) >> 16) as i16
}

#[inline(always)]
fn rgb4_to_cb(r4: i32, g4: i32, b4: i32) -> i16 {
  ((-11059 * r4 - 21709 * g4 + 32768 * b4 + (4 * 32767)) >> 18) as i16
}

#[inline(always)]
fn rgb4_to_cr(r4: i32, g4: i32, b4: i32) -> i16 {
  ((32768 * r4 - 27439 * g4 - 5329 * b4 + (4 * 32767)) >> 18) as i16
}

#[inline(always)]
fn load_rgb_clamped(src: &[u8], stride: usize, width: usize, height: usize, x: usize, y: usize, is_bgra: bool) -> (i32, i32, i32) {
  let sx = x.min(width - 1);
  let sy = y.min(height - 1);
  let p = sy * stride + sx * 4;
  if is_bgra {
    (src[p + 2] as i32, src[p + 1] as i32, src[p] as i32)
  } else {
    (src[p] as i32, src[p + 1] as i32, src[p + 2] as i32)
  }
}

fn fill_mcu_444_scalar(
  src: &[u8], stride: usize, width: usize, height: usize,
  x0: usize, y0: usize, is_bgra: bool,
  y_blk: &mut [i16; 64], cb_blk: &mut [i16; 64], cr_blk: &mut [i16; 64],
) {
  for r in 0..8 {
    let sy = (y0 + r).min(height - 1);
    let row = &src[sy * stride..];
    let dst = r * 8;
    if x0 + 8 <= width {
      for c in 0..8 {
        let p = (x0 + c) * 4;
        let (rv, gv, bv) = if is_bgra {
          (row[p + 2] as i32, row[p + 1] as i32, row[p] as i32)
        } else {
          (row[p] as i32, row[p + 1] as i32, row[p + 2] as i32)
        };
        y_blk[dst + c] = rgb_to_y(rv, gv, bv);
        cb_blk[dst + c] = rgb_to_cb(rv, gv, bv);
        cr_blk[dst + c] = rgb_to_cr(rv, gv, bv);
      }
    } else {
      for c in 0..8 {
        let (rv, gv, bv) = load_rgb_clamped(src, stride, width, height, x0 + c, y0 + r, is_bgra);
        y_blk[dst + c] = rgb_to_y(rv, gv, bv);
        cb_blk[dst + c] = rgb_to_cb(rv, gv, bv);
        cr_blk[dst + c] = rgb_to_cr(rv, gv, bv);
      }
    }
  }
}

fn fill_mcu_420_scalar(
  src: &[u8], stride: usize, width: usize, height: usize,
  x0: usize, y0: usize, is_bgra: bool,
  y_blks: &mut [[i16; 64]; 4], cb_blk: &mut [i16; 64], cr_blk: &mut [i16; 64],
) {
  for dy in 0..8 {
    let ry0 = (y0 + dy * 2).min(height - 1);
    let ry1 = (y0 + dy * 2 + 1).min(height - 1);
    let by = (dy >> 2) * 2;
    let yr = (dy & 3) * 2;
    for dx in 0..8 {
      let cx0 = (x0 + dx * 2).min(width - 1);
      let cx1 = (x0 + dx * 2 + 1).min(width - 1);
      let (r00, g00, b00) = load_rgb_clamped(src, stride, width, height, cx0, ry0, is_bgra);
      let (r01, g01, b01) = load_rgb_clamped(src, stride, width, height, cx1, ry0, is_bgra);
      let (r10, g10, b10) = load_rgb_clamped(src, stride, width, height, cx0, ry1, is_bgra);
      let (r11, g11, b11) = load_rgb_clamped(src, stride, width, height, cx1, ry1, is_bgra);

      let bx = dx >> 2;
      let xc = (dx & 3) * 2;
      let blk = by + bx;
      y_blks[blk][yr * 8 + xc] = rgb_to_y(r00, g00, b00);
      y_blks[blk][yr * 8 + xc + 1] = rgb_to_y(r01, g01, b01);
      y_blks[blk][(yr + 1) * 8 + xc] = rgb_to_y(r10, g10, b10);
      y_blks[blk][(yr + 1) * 8 + xc + 1] = rgb_to_y(r11, g11, b11);

      cb_blk[dy * 8 + dx] = rgb4_to_cb(r00 + r01 + r10 + r11, g00 + g01 + g10 + g11, b00 + b01 + b10 + b11);
      cr_blk[dy * 8 + dx] = rgb4_to_cr(r00 + r01 + r10 + r11, g00 + g01 + g10 + g11, b00 + b01 + b10 + b11);
    }
  }
}

// ============================================================================
// x86_64 AVX2 SIMD Fast Paths (100% bit-exact with scalar)
// ============================================================================
#[cfg(target_arch = "x86_64")]
mod simd_x86 {
  use super::*;
  use std::arch::x86_64::*;

  #[inline(always)]
  unsafe fn transpose_8x8_i32(r: &mut [__m256i; 8]) {
    unsafe {
      let t0 = _mm256_unpacklo_epi32(r[0], r[1]);
      let t1 = _mm256_unpackhi_epi32(r[0], r[1]);
      let t2 = _mm256_unpacklo_epi32(r[2], r[3]);
      let t3 = _mm256_unpackhi_epi32(r[2], r[3]);
      let t4 = _mm256_unpacklo_epi32(r[4], r[5]);
      let t5 = _mm256_unpackhi_epi32(r[4], r[5]);
      let t6 = _mm256_unpacklo_epi32(r[6], r[7]);
      let t7 = _mm256_unpackhi_epi32(r[6], r[7]);

      let u0 = _mm256_unpacklo_epi64(t0, t2);
      let u1 = _mm256_unpackhi_epi64(t0, t2);
      let u2 = _mm256_unpacklo_epi64(t1, t3);
      let u3 = _mm256_unpackhi_epi64(t1, t3);
      let u4 = _mm256_unpacklo_epi64(t4, t6);
      let u5 = _mm256_unpackhi_epi64(t4, t6);
      let u6 = _mm256_unpacklo_epi64(t5, t7);
      let u7 = _mm256_unpackhi_epi64(t5, t7);

      r[0] = _mm256_permute2x128_si256(u0, u4, 0x20);
      r[1] = _mm256_permute2x128_si256(u1, u5, 0x20);
      r[2] = _mm256_permute2x128_si256(u2, u6, 0x20);
      r[3] = _mm256_permute2x128_si256(u3, u7, 0x20);
      r[4] = _mm256_permute2x128_si256(u0, u4, 0x31);
      r[5] = _mm256_permute2x128_si256(u1, u5, 0x31);
      r[6] = _mm256_permute2x128_si256(u2, u6, 0x31);
      r[7] = _mm256_permute2x128_si256(u3, u7, 0x31);
    }
  }

  #[inline(always)]
  unsafe fn fdct_1d_8lanes(v: &mut [__m256i; 8], is_pass1: bool) {
    unsafe {
      let tmp0 = _mm256_add_epi32(v[0], v[7]);
      let tmp7 = _mm256_sub_epi32(v[0], v[7]);
      let tmp1 = _mm256_add_epi32(v[1], v[6]);
      let tmp6 = _mm256_sub_epi32(v[1], v[6]);
      let tmp2 = _mm256_add_epi32(v[2], v[5]);
      let tmp5 = _mm256_sub_epi32(v[2], v[5]);
      let tmp3 = _mm256_add_epi32(v[3], v[4]);
      let tmp4 = _mm256_sub_epi32(v[3], v[4]);

      let tmp10 = _mm256_add_epi32(tmp0, tmp3);
      let tmp13 = _mm256_sub_epi32(tmp0, tmp3);
      let tmp11 = _mm256_add_epi32(tmp1, tmp2);
      let tmp12 = _mm256_sub_epi32(tmp1, tmp2);

      let c_0541 = _mm256_set1_epi32(FIX_0_541196100);
      let c_0765 = _mm256_set1_epi32(FIX_0_765366865);
      let c_n1847 = _mm256_set1_epi32(-FIX_1_847759065);
      let c_1175 = _mm256_set1_epi32(FIX_1_175875602);
      let c_0298 = _mm256_set1_epi32(FIX_0_298631336);
      let c_2053 = _mm256_set1_epi32(FIX_2_053119869);
      let c_3072 = _mm256_set1_epi32(FIX_3_072711026);
      let c_1501 = _mm256_set1_epi32(FIX_1_501321110);
      let c_n0899 = _mm256_set1_epi32(-FIX_0_899976223);
      let c_n2562 = _mm256_set1_epi32(-FIX_2_562915447);
      let c_n1961 = _mm256_set1_epi32(-FIX_1_961570560);
      let c_n0390 = _mm256_set1_epi32(-FIX_0_390180644);

      let z1_e = _mm256_mullo_epi32(_mm256_add_epi32(tmp12, tmp13), c_0541);
      let o2_raw = _mm256_add_epi32(z1_e, _mm256_mullo_epi32(tmp13, c_0765));
      let o6_raw = _mm256_add_epi32(z1_e, _mm256_mullo_epi32(tmp12, c_n1847));

      let z1 = _mm256_mullo_epi32(_mm256_add_epi32(tmp4, tmp7), c_n0899);
      let z2 = _mm256_mullo_epi32(_mm256_add_epi32(tmp5, tmp6), c_n2562);
      let z3_s = _mm256_add_epi32(tmp4, tmp6);
      let z4_s = _mm256_add_epi32(tmp5, tmp7);
      let z5 = _mm256_mullo_epi32(_mm256_add_epi32(z3_s, z4_s), c_1175);
      let z3 = _mm256_add_epi32(_mm256_mullo_epi32(z3_s, c_n1961), z5);
      let z4 = _mm256_add_epi32(_mm256_mullo_epi32(z4_s, c_n0390), z5);

      let t4 = _mm256_mullo_epi32(tmp4, c_0298);
      let t5 = _mm256_mullo_epi32(tmp5, c_2053);
      let t6 = _mm256_mullo_epi32(tmp6, c_3072);
      let t7 = _mm256_mullo_epi32(tmp7, c_1501);

      let o7_raw = _mm256_add_epi32(_mm256_add_epi32(t4, z1), z3);
      let o5_raw = _mm256_add_epi32(_mm256_add_epi32(t5, z2), z4);
      let o3_raw = _mm256_add_epi32(_mm256_add_epi32(t6, z2), z3);
      let o1_raw = _mm256_add_epi32(_mm256_add_epi32(t7, z1), z4);

      if is_pass1 {
        let round = _mm256_set1_epi32(1 << (CONST_BITS - PASS1_BITS - 1));
        v[0] = _mm256_slli_epi32::<PASS1_BITS>(_mm256_add_epi32(tmp10, tmp11));
        v[4] = _mm256_slli_epi32::<PASS1_BITS>(_mm256_sub_epi32(tmp10, tmp11));
        v[2] = _mm256_srai_epi32::<{ CONST_BITS - PASS1_BITS }>(_mm256_add_epi32(o2_raw, round));
        v[6] = _mm256_srai_epi32::<{ CONST_BITS - PASS1_BITS }>(_mm256_add_epi32(o6_raw, round));
        v[7] = _mm256_srai_epi32::<{ CONST_BITS - PASS1_BITS }>(_mm256_add_epi32(o7_raw, round));
        v[5] = _mm256_srai_epi32::<{ CONST_BITS - PASS1_BITS }>(_mm256_add_epi32(o5_raw, round));
        v[3] = _mm256_srai_epi32::<{ CONST_BITS - PASS1_BITS }>(_mm256_add_epi32(o3_raw, round));
        v[1] = _mm256_srai_epi32::<{ CONST_BITS - PASS1_BITS }>(_mm256_add_epi32(o1_raw, round));
      } else {
        let round_e = _mm256_set1_epi32(1 << (PASS1_BITS - 1));
        let round_o = _mm256_set1_epi32(1 << (CONST_BITS + PASS1_BITS - 1));
        v[0] = _mm256_srai_epi32::<PASS1_BITS>(_mm256_add_epi32(_mm256_add_epi32(tmp10, tmp11), round_e));
        v[4] = _mm256_srai_epi32::<PASS1_BITS>(_mm256_add_epi32(_mm256_sub_epi32(tmp10, tmp11), round_e));
        v[2] = _mm256_srai_epi32::<{ CONST_BITS + PASS1_BITS }>(_mm256_add_epi32(o2_raw, round_o));
        v[6] = _mm256_srai_epi32::<{ CONST_BITS + PASS1_BITS }>(_mm256_add_epi32(o6_raw, round_o));
        v[7] = _mm256_srai_epi32::<{ CONST_BITS + PASS1_BITS }>(_mm256_add_epi32(o7_raw, round_o));
        v[5] = _mm256_srai_epi32::<{ CONST_BITS + PASS1_BITS }>(_mm256_add_epi32(o5_raw, round_o));
        v[3] = _mm256_srai_epi32::<{ CONST_BITS + PASS1_BITS }>(_mm256_add_epi32(o3_raw, round_o));
        v[1] = _mm256_srai_epi32::<{ CONST_BITS + PASS1_BITS }>(_mm256_add_epi32(o1_raw, round_o));
      }
    }
  }

  #[inline(always)]
  unsafe fn quant_16(x: __m256i, half: __m256i, recip: __m256i, shift_mul: __m256i) -> __m256i {
    unsafe {
      let sign = _mm256_srai_epi16::<15>(x);
      let abs_x = _mm256_abs_epi16(x);
      let t = _mm256_add_epi16(abs_x, half);
      let hi = _mm256_mulhi_epu16(t, recip);
      let s = _mm256_add_epi16(t, hi);
      let q_abs = _mm256_mulhi_epu16(s, shift_mul);
      _mm256_sub_epi16(_mm256_xor_si256(q_abs, sign), sign)
    }
  }

  #[target_feature(enable = "avx2")]
  pub unsafe fn fdct_and_quant_avx2(block: &[i16; 64], qt: &QuantTable, out: &mut [i16; 64]) {
    unsafe {
      let mut r = [
        _mm256_cvtepi16_epi32(_mm_loadu_si128(block.as_ptr() as *const __m128i)),
        _mm256_cvtepi16_epi32(_mm_loadu_si128(block.as_ptr().add(8) as *const __m128i)),
        _mm256_cvtepi16_epi32(_mm_loadu_si128(block.as_ptr().add(16) as *const __m128i)),
        _mm256_cvtepi16_epi32(_mm_loadu_si128(block.as_ptr().add(24) as *const __m128i)),
        _mm256_cvtepi16_epi32(_mm_loadu_si128(block.as_ptr().add(32) as *const __m128i)),
        _mm256_cvtepi16_epi32(_mm_loadu_si128(block.as_ptr().add(40) as *const __m128i)),
        _mm256_cvtepi16_epi32(_mm_loadu_si128(block.as_ptr().add(48) as *const __m128i)),
        _mm256_cvtepi16_epi32(_mm_loadu_si128(block.as_ptr().add(56) as *const __m128i)),
      ];

      // Transpose so each lane is one row; run Pass 1 across all 8 rows simultaneously
      transpose_8x8_i32(&mut r);
      fdct_1d_8lanes(&mut r, true);
      // Transpose back so each lane is one column; run Pass 2 across all 8 columns simultaneously
      transpose_8x8_i32(&mut r);
      fdct_1d_8lanes(&mut r, false);

      let min_ac = _mm256_set1_epi16(-1023);
      let max_ac = _mm256_set1_epi16(1023);

      let hp = qt.half.as_ptr();
      let rp = qt.recip.as_ptr();
      let sp = qt.shift_mul.as_ptr();

      for pair in 0..4 {
        let p = _mm256_packs_epi32(r[pair * 2], r[pair * 2 + 1]);
        let p = _mm256_permute4x64_epi64::<0xD8>(p);
        let idx = pair * 16;
        let q = quant_16(
          p,
          _mm256_load_si256(hp.add(idx) as *const __m256i),
          _mm256_load_si256(rp.add(idx) as *const __m256i),
          _mm256_load_si256(sp.add(idx) as *const __m256i),
        );
        let q = _mm256_max_epi16(_mm256_min_epi16(q, max_ac), min_ac);
        _mm256_storeu_si256(out.as_mut_ptr().add(idx) as *mut __m256i, q);
      }

      // Preserve exact DC clamp [-1024, 1023]
      let d0 = _mm256_cvtsi256_si32(r[0]) as i16;
      out[0] = quant_scalar_one(d0, qt.half[0], qt.recip[0], qt.shift_b[0]).clamp(-1024, 1023) as i16;
    }
  }

  #[target_feature(enable = "avx2")]
  pub unsafe fn fill_mcu_444_avx2(
    src: &[u8], stride: usize, x0: usize, y0: usize, is_bgra: bool,
    y_blk: &mut [i16; 64], cb_blk: &mut [i16; 64], cr_blk: &mut [i16; 64],
  ) {
    unsafe {
      let mask_ff = _mm256_set1_epi32(0xFF);
      let cy_r = _mm256_set1_epi32(19595);
      let cy_g = _mm256_set1_epi32(38470);
      let cy_b = _mm256_set1_epi32(7471);
      let cy_rnd = _mm256_set1_epi32(32768);
      let c_128 = _mm256_set1_epi32(128);

      let ccb_r = _mm256_set1_epi32(-11059);
      let ccb_g = _mm256_set1_epi32(-21709);
      let ccb_b = _mm256_set1_epi32(32768);
      let c_32767 = _mm256_set1_epi32(32767);

      let ccr_r = _mm256_set1_epi32(32768);
      let ccr_g = _mm256_set1_epi32(-27439);
      let ccr_b = _mm256_set1_epi32(-5329);

      for r in 0..8 {
        let ptr = src.as_ptr().add((y0 + r) * stride + x0 * 4);
        let px = _mm256_loadu_si256(ptr as *const __m256i);
        let c0 = _mm256_and_si256(px, mask_ff);
        let gv = _mm256_and_si256(_mm256_srli_epi32::<8>(px), mask_ff);
        let c2 = _mm256_and_si256(_mm256_srli_epi32::<16>(px), mask_ff);
        let (rv, bv) = if is_bgra { (c2, c0) } else { (c0, c2) };

        let yv = _mm256_sub_epi32(
          _mm256_srai_epi32::<16>(_mm256_add_epi32(
            _mm256_add_epi32(_mm256_mullo_epi32(rv, cy_r), _mm256_mullo_epi32(gv, cy_g)),
            _mm256_add_epi32(_mm256_mullo_epi32(bv, cy_b), cy_rnd),
          )),
          c_128,
        );
        let cbv = _mm256_srai_epi32::<16>(_mm256_add_epi32(
          _mm256_add_epi32(_mm256_mullo_epi32(rv, ccb_r), _mm256_mullo_epi32(gv, ccb_g)),
          _mm256_add_epi32(_mm256_mullo_epi32(bv, ccb_b), c_32767),
        ));
        let crv = _mm256_srai_epi32::<16>(_mm256_add_epi32(
          _mm256_add_epi32(_mm256_mullo_epi32(rv, ccr_r), _mm256_mullo_epi32(gv, ccr_g)),
          _mm256_add_epi32(_mm256_mullo_epi32(bv, ccr_b), c_32767),
        ));

        let yp = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(yv, yv));
        let cbp = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(cbv, cbv));
        let crp = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(crv, crv));

        let dst = r * 8;
        _mm_storeu_si128(y_blk.as_mut_ptr().add(dst) as *mut __m128i, _mm256_castsi256_si128(yp));
        _mm_storeu_si128(cb_blk.as_mut_ptr().add(dst) as *mut __m128i, _mm256_castsi256_si128(cbp));
        _mm_storeu_si128(cr_blk.as_mut_ptr().add(dst) as *mut __m128i, _mm256_castsi256_si128(crp));
      }
    }
  }

  #[target_feature(enable = "avx2")]
  pub unsafe fn fill_mcu_420_avx2(
    src: &[u8], stride: usize, x0: usize, y0: usize, is_bgra: bool,
    y_blks: &mut [[i16; 64]; 4], cb_blk: &mut [i16; 64], cr_blk: &mut [i16; 64],
  ) {
    unsafe {
      let mask_ff = _mm256_set1_epi32(0xFF);
      let cy_r = _mm256_set1_epi32(19595);
      let cy_g = _mm256_set1_epi32(38470);
      let cy_b = _mm256_set1_epi32(7471);
      let cy_rnd = _mm256_set1_epi32(32768);
      let c_128 = _mm256_set1_epi32(128);

      let ccb_r = _mm256_set1_epi32(-11059);
      let ccb_g = _mm256_set1_epi32(-21709);
      let ccb_b = _mm256_set1_epi32(32768);
      let c_4rnd = _mm256_set1_epi32(4 * 32767);

      let ccr_r = _mm256_set1_epi32(32768);
      let ccr_g = _mm256_set1_epi32(-27439);
      let ccr_b = _mm256_set1_epi32(-5329);

      for dy in 0..8 {
        let by = (dy >> 2) * 2;
        let yr = (dy & 3) * 2;
        let row0 = src.as_ptr().add((y0 + dy * 2) * stride + x0 * 4);
        let row1 = src.as_ptr().add((y0 + dy * 2 + 1) * stride + x0 * 4);

        for bx in 0..2 {
          let p0 = _mm256_loadu_si256(row0.add(bx * 32) as *const __m256i);
          let p1 = _mm256_loadu_si256(row1.add(bx * 32) as *const __m256i);

          let c0_0 = _mm256_and_si256(p0, mask_ff);
          let g0 = _mm256_and_si256(_mm256_srli_epi32::<8>(p0), mask_ff);
          let c2_0 = _mm256_and_si256(_mm256_srli_epi32::<16>(p0), mask_ff);
          let (r0, b0) = if is_bgra { (c2_0, c0_0) } else { (c0_0, c2_0) };

          let c0_1 = _mm256_and_si256(p1, mask_ff);
          let g1 = _mm256_and_si256(_mm256_srli_epi32::<8>(p1), mask_ff);
          let c2_1 = _mm256_and_si256(_mm256_srli_epi32::<16>(p1), mask_ff);
          let (r1, b1) = if is_bgra { (c2_1, c0_1) } else { (c0_1, c2_1) };

          let y0v = _mm256_sub_epi32(
            _mm256_srai_epi32::<16>(_mm256_add_epi32(
              _mm256_add_epi32(_mm256_mullo_epi32(r0, cy_r), _mm256_mullo_epi32(g0, cy_g)),
              _mm256_add_epi32(_mm256_mullo_epi32(b0, cy_b), cy_rnd),
            )),
            c_128,
          );
          let y1v = _mm256_sub_epi32(
            _mm256_srai_epi32::<16>(_mm256_add_epi32(
              _mm256_add_epi32(_mm256_mullo_epi32(r1, cy_r), _mm256_mullo_epi32(g1, cy_g)),
              _mm256_add_epi32(_mm256_mullo_epi32(b1, cy_b), cy_rnd),
            )),
            c_128,
          );
          let y0p = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(y0v, y0v));
          let y1p = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(y1v, y1v));
          let blk = by + bx;
          _mm_storeu_si128(y_blks[blk].as_mut_ptr().add(yr * 8) as *mut __m128i, _mm256_castsi256_si128(y0p));
          _mm_storeu_si128(y_blks[blk].as_mut_ptr().add((yr + 1) * 8) as *mut __m128i, _mm256_castsi256_si128(y1p));

          // Vertical + horizontal 2x2 sum -> 4 chroma values per 8-pixel half
          let rs = _mm256_hadd_epi32(_mm256_add_epi32(r0, r1), _mm256_add_epi32(r0, r1));
          let gs = _mm256_hadd_epi32(_mm256_add_epi32(g0, g1), _mm256_add_epi32(g0, g1));
          let bs = _mm256_hadd_epi32(_mm256_add_epi32(b0, b1), _mm256_add_epi32(b0, b1));
          let rs = _mm256_permutevar8x32_epi32(rs, _mm256_setr_epi32(0, 1, 4, 5, 0, 1, 4, 5));
          let gs = _mm256_permutevar8x32_epi32(gs, _mm256_setr_epi32(0, 1, 4, 5, 0, 1, 4, 5));
          let bs = _mm256_permutevar8x32_epi32(bs, _mm256_setr_epi32(0, 1, 4, 5, 0, 1, 4, 5));

          let cbv = _mm256_srai_epi32::<18>(_mm256_add_epi32(
            _mm256_add_epi32(_mm256_mullo_epi32(rs, ccb_r), _mm256_mullo_epi32(gs, ccb_g)),
            _mm256_add_epi32(_mm256_mullo_epi32(bs, ccb_b), c_4rnd),
          ));
          let crv = _mm256_srai_epi32::<18>(_mm256_add_epi32(
            _mm256_add_epi32(_mm256_mullo_epi32(rs, ccr_r), _mm256_mullo_epi32(gs, ccr_g)),
            _mm256_add_epi32(_mm256_mullo_epi32(bs, ccr_b), c_4rnd),
          ));
          let cbp = _mm256_packs_epi32(cbv, cbv);
          let crp = _mm256_packs_epi32(crv, crv);
          let cb_dst = cb_blk.as_mut_ptr().add(dy * 8 + bx * 4) as *mut i64;
          let cr_dst = cr_blk.as_mut_ptr().add(dy * 8 + bx * 4) as *mut i64;
          *cb_dst = _mm_cvtsi128_si64(_mm256_castsi256_si128(cbp));
          *cr_dst = _mm_cvtsi128_si64(_mm256_castsi256_si128(crp));
        }
      }
    }
  }
}

// ============================================================================
// ARM64 NEON SIMD Fast Paths (100% bit-exact with scalar)
// ============================================================================
#[cfg(target_arch = "aarch64")]
mod simd_neon {
  use super::*;
  use std::arch::aarch64::*;

  #[inline(always)]
  unsafe fn fdct_1d_4lanes(v: &mut [int32x4_t; 8], is_pass1: bool) {
    unsafe {
      let tmp0 = vaddq_s32(v[0], v[7]);
      let tmp7 = vsubq_s32(v[0], v[7]);
      let tmp1 = vaddq_s32(v[1], v[6]);
      let tmp6 = vsubq_s32(v[1], v[6]);
      let tmp2 = vaddq_s32(v[2], v[5]);
      let tmp5 = vsubq_s32(v[2], v[5]);
      let tmp3 = vaddq_s32(v[3], v[4]);
      let tmp4 = vsubq_s32(v[3], v[4]);

      let tmp10 = vaddq_s32(tmp0, tmp3);
      let tmp13 = vsubq_s32(tmp0, tmp3);
      let tmp11 = vaddq_s32(tmp1, tmp2);
      let tmp12 = vsubq_s32(tmp1, tmp2);

      let z1_e = vmulq_n_s32(vaddq_s32(tmp12, tmp13), FIX_0_541196100);
      let o2_raw = vmlaq_n_s32(z1_e, tmp13, FIX_0_765366865);
      let o6_raw = vmlaq_n_s32(z1_e, tmp12, -FIX_1_847759065);

      let z1 = vmulq_n_s32(vaddq_s32(tmp4, tmp7), -FIX_0_899976223);
      let z2 = vmulq_n_s32(vaddq_s32(tmp5, tmp6), -FIX_2_562915447);
      let z3_s = vaddq_s32(tmp4, tmp6);
      let z4_s = vaddq_s32(tmp5, tmp7);
      let z5 = vmulq_n_s32(vaddq_s32(z3_s, z4_s), FIX_1_175875602);
      let z3 = vmlaq_n_s32(z5, z3_s, -FIX_1_961570560);
      let z4 = vmlaq_n_s32(z5, z4_s, -FIX_0_390180644);

      let o7_raw = vaddq_s32(vmlaq_n_s32(z1, tmp4, FIX_0_298631336), z3);
      let o5_raw = vaddq_s32(vmlaq_n_s32(z2, tmp5, FIX_2_053119869), z4);
      let o3_raw = vaddq_s32(vmlaq_n_s32(z2, tmp6, FIX_3_072711026), z3);
      let o1_raw = vaddq_s32(vmlaq_n_s32(z1, tmp7, FIX_1_501321110), z4);

      if is_pass1 {
        let round = vdupq_n_s32(1 << (CONST_BITS - PASS1_BITS - 1));
        v[0] = vshlq_n_s32::<PASS1_BITS>(vaddq_s32(tmp10, tmp11));
        v[4] = vshlq_n_s32::<PASS1_BITS>(vsubq_s32(tmp10, tmp11));
        v[2] = vshrq_n_s32::<{ CONST_BITS - PASS1_BITS }>(vaddq_s32(o2_raw, round));
        v[6] = vshrq_n_s32::<{ CONST_BITS - PASS1_BITS }>(vaddq_s32(o6_raw, round));
        v[7] = vshrq_n_s32::<{ CONST_BITS - PASS1_BITS }>(vaddq_s32(o7_raw, round));
        v[5] = vshrq_n_s32::<{ CONST_BITS - PASS1_BITS }>(vaddq_s32(o5_raw, round));
        v[3] = vshrq_n_s32::<{ CONST_BITS - PASS1_BITS }>(vaddq_s32(o3_raw, round));
        v[1] = vshrq_n_s32::<{ CONST_BITS - PASS1_BITS }>(vaddq_s32(o1_raw, round));
      } else {
        let round_e = vdupq_n_s32(1 << (PASS1_BITS - 1));
        let round_o = vdupq_n_s32(1 << (CONST_BITS + PASS1_BITS - 1));
        v[0] = vshrq_n_s32::<PASS1_BITS>(vaddq_s32(vaddq_s32(tmp10, tmp11), round_e));
        v[4] = vshrq_n_s32::<PASS1_BITS>(vaddq_s32(vsubq_s32(tmp10, tmp11), round_e));
        v[2] = vshrq_n_s32::<{ CONST_BITS + PASS1_BITS }>(vaddq_s32(o2_raw, round_o));
        v[6] = vshrq_n_s32::<{ CONST_BITS + PASS1_BITS }>(vaddq_s32(o6_raw, round_o));
        v[7] = vshrq_n_s32::<{ CONST_BITS + PASS1_BITS }>(vaddq_s32(o7_raw, round_o));
        v[5] = vshrq_n_s32::<{ CONST_BITS + PASS1_BITS }>(vaddq_s32(o5_raw, round_o));
        v[3] = vshrq_n_s32::<{ CONST_BITS + PASS1_BITS }>(vaddq_s32(o3_raw, round_o));
        v[1] = vshrq_n_s32::<{ CONST_BITS + PASS1_BITS }>(vaddq_s32(o1_raw, round_o));
      }
    }
  }

  #[inline(always)]
  unsafe fn transpose_4x4_s32(r0: int32x4_t, r1: int32x4_t, r2: int32x4_t, r3: int32x4_t) -> [int32x4_t; 4] {
    unsafe {
      let t01 = vtrnq_s32(r0, r1);
      let t23 = vtrnq_s32(r2, r3);
      [
        vcombine_s32(vget_low_s32(t01.0), vget_low_s32(t23.0)),
        vcombine_s32(vget_low_s32(t01.1), vget_low_s32(t23.1)),
        vcombine_s32(vget_high_s32(t01.0), vget_high_s32(t23.0)),
        vcombine_s32(vget_high_s32(t01.1), vget_high_s32(t23.1)),
      ]
    }
  }

  #[inline(always)]
  unsafe fn quant_8(x: int16x8_t, half: uint16x8_t, recip: uint16x8_t, neg_shift: int16x8_t) -> int16x8_t {
    unsafe {
      let sign = vshrq_n_s16::<15>(x);
      let abs_x = vreinterpretq_u16_s16(vabsq_s16(x));
      let t = vaddq_u16(abs_x, half);
      let hi_lo = vshrn_n_u32::<16>(vmull_u16(vget_low_u16(t), vget_low_u16(recip)));
      let hi_hi = vshrn_n_u32::<16>(vmull_u16(vget_high_u16(t), vget_high_u16(recip)));
      let s = vaddq_u16(t, vcombine_u16(hi_lo, hi_hi));
      let q_abs = vreinterpretq_s16_u16(vshlq_u16(s, neg_shift));
      vsubq_s16(veorq_s16(q_abs, sign), sign)
    }
  }

  pub unsafe fn fdct_and_quant_neon(block: &[i16; 64], qt: &QuantTable, out: &mut [i16; 64]) {
    unsafe {
      // Load 8 rows as lo/hi 4-element halves, transpose to 8 row-vectors of 4 cols each
      let mut lo = [vdupq_n_s32(0); 8];
      let mut hi = [vdupq_n_s32(0); 8];
      for r in 0..8 {
        let v = vld1q_s16(block.as_ptr().add(r * 8));
        lo[r] = vmovl_s16(vget_low_s16(v));
        hi[r] = vmovl_s16(vget_high_s16(v));
      }

      // 8x8 transpose into row-lanes: tl[0..4] = cols 0..4 of rows 0..4; tr[0..4] = cols 4..8 of rows 0..4
      // bl[0..4] = cols 0..4 of rows 4..8; br[0..4] = cols 4..8 of rows 4..8
      let tl = transpose_4x4_s32(lo[0], lo[1], lo[2], lo[3]);
      let tr = transpose_4x4_s32(hi[0], hi[1], hi[2], hi[3]);
      let bl = transpose_4x4_s32(lo[4], lo[5], lo[6], lo[7]);
      let br = transpose_4x4_s32(hi[4], hi[5], hi[6], hi[7]);

      let mut p1_top = [tl[0], tl[1], tl[2], tl[3], tr[0], tr[1], tr[2], tr[3]];
      let mut p1_bot = [bl[0], bl[1], bl[2], bl[3], br[0], br[1], br[2], br[3]];
      fdct_1d_4lanes(&mut p1_top, true);
      fdct_1d_4lanes(&mut p1_bot, true);

      // Transpose back for Pass 2 (columns)
      let atl = transpose_4x4_s32(p1_top[0], p1_top[1], p1_top[2], p1_top[3]);
      let atr = transpose_4x4_s32(p1_top[4], p1_top[5], p1_top[6], p1_top[7]);
      let abl = transpose_4x4_s32(p1_bot[0], p1_bot[1], p1_bot[2], p1_bot[3]);
      let abr = transpose_4x4_s32(p1_bot[4], p1_bot[5], p1_bot[6], p1_bot[7]);

      let mut c_left = [atl[0], atl[1], atl[2], atl[3], abl[0], abl[1], abl[2], abl[3]];
      let mut c_right = [atr[0], atr[1], atr[2], atr[3], abr[0], abr[1], abr[2], abr[3]];
      fdct_1d_4lanes(&mut c_left, false);
      fdct_1d_4lanes(&mut c_right, false);

      let min_ac = vdupq_n_s16(-1023);
      let max_ac = vdupq_n_s16(1023);
      for r in 0..8 {
        let idx = r * 8;
        let row = vcombine_s16(vqmovn_s32(c_left[r]), vqmovn_s32(c_right[r]));
        let q = quant_8(
          row,
          vld1q_u16(qt.half.as_ptr().add(idx)),
          vld1q_u16(qt.recip.as_ptr().add(idx)),
          vld1q_s16(qt.neg_shift.as_ptr().add(idx)),
        );
        let q = vmaxq_s16(vminq_s16(q, max_ac), min_ac);
        vst1q_s16(out.as_mut_ptr().add(idx), q);
      }

      let d0 = vgetq_lane_s32::<0>(c_left[0]) as i16;
      out[0] = quant_scalar_one(d0, qt.half[0], qt.recip[0], qt.shift_b[0]).clamp(-1024, 1023) as i16;
    }
  }

  #[inline(always)]
  unsafe fn rgb_8_to_ycbcr(
    r: uint8x8_t, g: uint8x8_t, b: uint8x8_t,
  ) -> (int16x8_t, int16x8_t, int16x8_t) {
    unsafe {
      let rl = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(vmovl_u8(r))));
      let rh = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(vmovl_u8(r))));
      let gl = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(vmovl_u8(g))));
      let gh = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(vmovl_u8(g))));
      let bl = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(vmovl_u8(b))));
      let bh = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(vmovl_u8(b))));

      let yr = vdupq_n_s32(32768);
      let crnd = vdupq_n_s32(32767);
      let c128 = vdupq_n_s32(128);

      let yl = vsubq_s32(vshrq_n_s32::<16>(vmlaq_n_s32(vmlaq_n_s32(vmlaq_n_s32(yr, rl, 19595), gl, 38470), bl, 7471)), c128);
      let yh = vsubq_s32(vshrq_n_s32::<16>(vmlaq_n_s32(vmlaq_n_s32(vmlaq_n_s32(yr, rh, 19595), gh, 38470), bh, 7471)), c128);

      let cbl = vshrq_n_s32::<16>(vmlaq_n_s32(vmlaq_n_s32(vmlaq_n_s32(crnd, rl, -11059), gl, -21709), bl, 32768));
      let cbh = vshrq_n_s32::<16>(vmlaq_n_s32(vmlaq_n_s32(vmlaq_n_s32(crnd, rh, -11059), gh, -21709), bh, 32768));

      let crl = vshrq_n_s32::<16>(vmlaq_n_s32(vmlaq_n_s32(vmlaq_n_s32(crnd, rl, 32768), gl, -27439), bl, -5329));
      let crh = vshrq_n_s32::<16>(vmlaq_n_s32(vmlaq_n_s32(vmlaq_n_s32(crnd, rh, 32768), gh, -27439), bh, -5329));

      (
        vcombine_s16(vqmovn_s32(yl), vqmovn_s32(yh)),
        vcombine_s16(vqmovn_s32(cbl), vqmovn_s32(cbh)),
        vcombine_s16(vqmovn_s32(crl), vqmovn_s32(crh)),
      )
    }
  }

  #[inline(always)]
  unsafe fn rgb_16_to_y(r: uint8x16_t, g: uint8x16_t, b: uint8x16_t) -> (int16x8_t, int16x8_t) {
    unsafe {
      let yr = vdupq_n_s32(32768);
      let c128 = vdupq_n_s32(128);
      let rl = vmovl_u8(vget_low_u8(r));
      let gl = vmovl_u8(vget_low_u8(g));
      let bl = vmovl_u8(vget_low_u8(b));
      let rh = vmovl_u8(vget_high_u8(r));
      let gh = vmovl_u8(vget_high_u8(g));
      let bh = vmovl_u8(vget_high_u8(b));

      let y0 = vsubq_s32(vshrq_n_s32::<16>(vmlaq_n_s32(vmlaq_n_s32(vmlaq_n_s32(yr, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(rl))), 19595), vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(gl))), 38470), vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(bl))), 7471)), c128);
      let y1 = vsubq_s32(vshrq_n_s32::<16>(vmlaq_n_s32(vmlaq_n_s32(vmlaq_n_s32(yr, vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(rl))), 19595), vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(gl))), 38470), vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(bl))), 7471)), c128);
      let y2 = vsubq_s32(vshrq_n_s32::<16>(vmlaq_n_s32(vmlaq_n_s32(vmlaq_n_s32(yr, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(rh))), 19595), vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(gh))), 38470), vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(bh))), 7471)), c128);
      let y3 = vsubq_s32(vshrq_n_s32::<16>(vmlaq_n_s32(vmlaq_n_s32(vmlaq_n_s32(yr, vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(rh))), 19595), vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(gh))), 38470), vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(bh))), 7471)), c128);
      (
        vcombine_s16(vqmovn_s32(y0), vqmovn_s32(y1)),
        vcombine_s16(vqmovn_s32(y2), vqmovn_s32(y3)),
      )
    }
  }

  pub unsafe fn fill_mcu_444_neon(
    src: &[u8], stride: usize, x0: usize, y0: usize, is_bgra: bool,
    y_blk: &mut [i16; 64], cb_blk: &mut [i16; 64], cr_blk: &mut [i16; 64],
  ) {
    unsafe {
      for r in 0..8 {
        let px = vld4_u8(src.as_ptr().add((y0 + r) * stride + x0 * 4));
        let (rv, gv, bv) = if is_bgra { (px.2, px.1, px.0) } else { (px.0, px.1, px.2) };
        let (yv, cbv, crv) = rgb_8_to_ycbcr(rv, gv, bv);
        let dst = r * 8;
        vst1q_s16(y_blk.as_mut_ptr().add(dst), yv);
        vst1q_s16(cb_blk.as_mut_ptr().add(dst), cbv);
        vst1q_s16(cr_blk.as_mut_ptr().add(dst), crv);
      }
    }
  }

  pub unsafe fn fill_mcu_420_neon(
    src: &[u8], stride: usize, x0: usize, y0: usize, is_bgra: bool,
    y_blks: &mut [[i16; 64]; 4], cb_blk: &mut [i16; 64], cr_blk: &mut [i16; 64],
  ) {
    unsafe {
      let c_4rnd = vdupq_n_s32(4 * 32767);
      for dy in 0..8 {
        let by = (dy >> 2) * 2;
        let yr = (dy & 3) * 2;
        let p0 = vld4q_u8(src.as_ptr().add((y0 + dy * 2) * stride + x0 * 4));
        let p1 = vld4q_u8(src.as_ptr().add((y0 + dy * 2 + 1) * stride + x0 * 4));
        let (r0, g0, b0) = if is_bgra { (p0.2, p0.1, p0.0) } else { (p0.0, p0.1, p0.2) };
        let (r1, g1, b1) = if is_bgra { (p1.2, p1.1, p1.0) } else { (p1.0, p1.1, p1.2) };

        let (y0_l, y0_r) = rgb_16_to_y(r0, g0, b0);
        let (y1_l, y1_r) = rgb_16_to_y(r1, g1, b1);
        vst1q_s16(y_blks[by].as_mut_ptr().add(yr * 8), y0_l);
        vst1q_s16(y_blks[by].as_mut_ptr().add((yr + 1) * 8), y1_l);
        vst1q_s16(y_blks[by + 1].as_mut_ptr().add(yr * 8), y0_r);
        vst1q_s16(y_blks[by + 1].as_mut_ptr().add((yr + 1) * 8), y1_r);

        // Pairwise horizontal sum of 16 u8s -> 8 u16s per row, then vertical add -> 8 u16 sums in [0..=1020]
        let rs = vaddq_u16(vpaddlq_u8(r0), vpaddlq_u8(r1));
        let gs = vaddq_u16(vpaddlq_u8(g0), vpaddlq_u8(g1));
        let bs = vaddq_u16(vpaddlq_u8(b0), vpaddlq_u8(b1));

        let rl = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(rs)));
        let rh = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(rs)));
        let gl = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(gs)));
        let gh = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(gs)));
        let bl = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(bs)));
        let bh = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(bs)));

        let cbl = vshrq_n_s32::<18>(vmlaq_n_s32(vmlaq_n_s32(vmlaq_n_s32(c_4rnd, rl, -11059), gl, -21709), bl, 32768));
        let cbh = vshrq_n_s32::<18>(vmlaq_n_s32(vmlaq_n_s32(vmlaq_n_s32(c_4rnd, rh, -11059), gh, -21709), bh, 32768));
        let crl = vshrq_n_s32::<18>(vmlaq_n_s32(vmlaq_n_s32(vmlaq_n_s32(c_4rnd, rl, 32768), gl, -27439), bl, -5329));
        let crh = vshrq_n_s32::<18>(vmlaq_n_s32(vmlaq_n_s32(vmlaq_n_s32(c_4rnd, rh, 32768), gh, -27439), bh, -5329));

        vst1q_s16(cb_blk.as_mut_ptr().add(dy * 8), vcombine_s16(vqmovn_s32(cbl), vqmovn_s32(cbh)));
        vst1q_s16(cr_blk.as_mut_ptr().add(dy * 8), vcombine_s16(vqmovn_s32(crl), vqmovn_s32(crh)));
      }
    }
  }
}

#[derive(Clone, Copy)]
enum SimdBackend {
  Scalar,
  #[cfg(target_arch = "x86_64")]
  Avx2,
  #[cfg(target_arch = "aarch64")]
  Neon,
}

#[inline]
fn detect_backend() -> SimdBackend {
  #[cfg(target_arch = "x86_64")]
  {
    if is_x86_feature_detected!("avx2") {
      return SimdBackend::Avx2;
    }
  }
  #[cfg(target_arch = "aarch64")]
  {
    return SimdBackend::Neon;
  }
  #[allow(unreachable_code)]
  SimdBackend::Scalar
}

#[inline(always)]
fn fdct_and_quant(block: &[i16; 64], qt: &QuantTable, out: &mut [i16; 64], backend: SimdBackend) {
  match backend {
    #[cfg(target_arch = "x86_64")]
    SimdBackend::Avx2 => unsafe { simd_x86::fdct_and_quant_avx2(block, qt, out) },
    #[cfg(target_arch = "aarch64")]
    SimdBackend::Neon => unsafe { simd_neon::fdct_and_quant_neon(block, qt, out) },
    SimdBackend::Scalar => fdct_and_quant_scalar(block, qt, out),
  }
}

#[inline(always)]
fn encode_block(
  bw: &mut BitWriter,
  qblock: &[i16; 64],
  prev_dc: &mut i16,
  dc_lut: &[(u16, u8); 12],
  ac_lut: &[(u16, u8); 256],
) {
  // DC differential coding
  let dc = qblock[0];
  let diff = dc as i32 - *prev_dc as i32;
  *prev_dc = dc;
  if diff == 0 {
    let (code, len) = dc_lut[0];
    bw.put_bits(code as u32, len as u32);
  } else {
    let (cat, amp) = jpeg_category(diff);
    let (code, len) = dc_lut[cat as usize];
    bw.put_bits(((code as u32) << cat) | amp, len as u32 + cat);
  }

  // Gather AC coefficients in zigzag order and record non-zero bitmask (bits 1..=63)
  let mut zz = [0i16; 64];
  let mut mask: u64 = 0;
  for z in 1..64 {
    let v = qblock[ZIGZAG[z]];
    zz[z] = v;
    if v != 0 {
      mask |= 1u64 << z;
    }
  }

  let mut prev_z = 0usize;
  let (zrl_code, zrl_len) = ac_lut[0xF0];
  while mask != 0 {
    let z = mask.trailing_zeros() as usize;
    mask &= mask - 1;
    let mut run = z - prev_z - 1;
    while run >= 16 {
      bw.put_bits(zrl_code as u32, zrl_len as u32);
      run -= 16;
    }
    let val = zz[z] as i32;
    let (cat, amp) = jpeg_category(val);
    let sym = (run << 4) | (cat as usize);
    let (code, len) = ac_lut[sym];
    bw.put_bits(((code as u32) << cat) | amp, len as u32 + cat);
    prev_z = z;
  }

  if prev_z < 63 {
    let (eob_code, eob_len) = ac_lut[0x00];
    bw.put_bits(eob_code as u32, eob_len as u32);
  }
}

fn encode_strip(
  src: &[u8],
  stride: usize,
  width: usize,
  height: usize,
  is_bgra: bool,
  downsample: bool,
  mcu_row_start: usize,
  mcu_row_end: usize,
  mcu_cols: usize,
  luma_qt: &QuantTable,
  chroma_qt: &QuantTable,
  backend: SimdBackend,
) -> Vec<u8> {
  let mcu_size = if downsample { 16 } else { 8 };
  let strip_px = (mcu_row_end - mcu_row_start) * mcu_size * width;
  let mut bw = BitWriter::with_capacity((strip_px / 6).max(4096));
  let mut prev_dc = [0i16; 3];
  let mut qtmp = [0i16; 64];

  if downsample {
    let mut y_blks = [[0i16; 64]; 4];
    let mut cb_blk = [0i16; 64];
    let mut cr_blk = [0i16; 64];

    for mr in mcu_row_start..mcu_row_end {
      let y0 = mr * 16;
      let full_y = y0 + 16 <= height;
      for mc in 0..mcu_cols {
        let x0 = mc * 16;
        if full_y && x0 + 16 <= width {
          match backend {
            #[cfg(target_arch = "x86_64")]
            SimdBackend::Avx2 => unsafe { simd_x86::fill_mcu_420_avx2(src, stride, x0, y0, is_bgra, &mut y_blks, &mut cb_blk, &mut cr_blk) },
            #[cfg(target_arch = "aarch64")]
            SimdBackend::Neon => unsafe { simd_neon::fill_mcu_420_neon(src, stride, x0, y0, is_bgra, &mut y_blks, &mut cb_blk, &mut cr_blk) },
            SimdBackend::Scalar => fill_mcu_420_scalar(src, stride, width, height, x0, y0, is_bgra, &mut y_blks, &mut cb_blk, &mut cr_blk),
          }
        } else {
          fill_mcu_420_scalar(src, stride, width, height, x0, y0, is_bgra, &mut y_blks, &mut cb_blk, &mut cr_blk);
        }

        for b in 0..4 {
          fdct_and_quant(&y_blks[b], luma_qt, &mut qtmp, backend);
          encode_block(&mut bw, &qtmp, &mut prev_dc[0], &HUFF_LUT.dc_luma, &HUFF_LUT.ac_luma);
        }
        fdct_and_quant(&cb_blk, chroma_qt, &mut qtmp, backend);
        encode_block(&mut bw, &qtmp, &mut prev_dc[1], &HUFF_LUT.dc_chroma, &HUFF_LUT.ac_chroma);
        fdct_and_quant(&cr_blk, chroma_qt, &mut qtmp, backend);
        encode_block(&mut bw, &qtmp, &mut prev_dc[2], &HUFF_LUT.dc_chroma, &HUFF_LUT.ac_chroma);
      }
    }
  } else {
    let mut y_blk = [0i16; 64];
    let mut cb_blk = [0i16; 64];
    let mut cr_blk = [0i16; 64];

    for mr in mcu_row_start..mcu_row_end {
      let y0 = mr * 8;
      let full_y = y0 + 8 <= height;
      for mc in 0..mcu_cols {
        let x0 = mc * 8;
        if full_y && x0 + 8 <= width {
          match backend {
            #[cfg(target_arch = "x86_64")]
            SimdBackend::Avx2 => unsafe { simd_x86::fill_mcu_444_avx2(src, stride, x0, y0, is_bgra, &mut y_blk, &mut cb_blk, &mut cr_blk) },
            #[cfg(target_arch = "aarch64")]
            SimdBackend::Neon => unsafe { simd_neon::fill_mcu_444_neon(src, stride, x0, y0, is_bgra, &mut y_blk, &mut cb_blk, &mut cr_blk) },
            SimdBackend::Scalar => fill_mcu_444_scalar(src, stride, width, height, x0, y0, is_bgra, &mut y_blk, &mut cb_blk, &mut cr_blk),
          }
        } else {
          fill_mcu_444_scalar(src, stride, width, height, x0, y0, is_bgra, &mut y_blk, &mut cb_blk, &mut cr_blk);
        }

        fdct_and_quant(&y_blk, luma_qt, &mut qtmp, backend);
        encode_block(&mut bw, &qtmp, &mut prev_dc[0], &HUFF_LUT.dc_luma, &HUFF_LUT.ac_luma);
        fdct_and_quant(&cb_blk, chroma_qt, &mut qtmp, backend);
        encode_block(&mut bw, &qtmp, &mut prev_dc[1], &HUFF_LUT.dc_chroma, &HUFF_LUT.ac_chroma);
        fdct_and_quant(&cr_blk, chroma_qt, &mut qtmp, backend);
        encode_block(&mut bw, &qtmp, &mut prev_dc[2], &HUFF_LUT.dc_chroma, &HUFF_LUT.ac_chroma);
      }
    }
  }

  bw.finish_strip();
  bw.out
}

fn write_dqt(out: &mut Vec<u8>, id: u8, qt: &QuantTable) {
  out.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, id]);
  for z in 0..64 {
    out.push(qt.raw[ZIGZAG[z]]);
  }
}

fn write_dht(out: &mut Vec<u8>, class_id: u8, bits: &[u8; 16], vals: &[u8]) {
  let len = (2 + 1 + 16 + vals.len()) as u16;
  out.extend_from_slice(&[0xFF, 0xC4]);
  out.extend_from_slice(&len.to_be_bytes());
  out.push(class_id);
  out.extend_from_slice(bits);
  out.extend_from_slice(vals);
}

fn assemble_jpeg(
  width: usize,
  height: usize,
  downsample: bool,
  density: f32,
  luma_qt: &QuantTable,
  chroma_qt: &QuantTable,
  dri: Option<u16>,
  strips: &[Vec<u8>],
) -> Vec<u8> {
  let scan_bytes: usize = strips.iter().map(|s| s.len()).sum();
  let rst_bytes = strips.len().saturating_sub(1) * 2;
  let hdr_cap = 2 + 18 + 2 * 69 + 19 + 6 + (4 + 29) + (4 + 29) + (4 + 179) + (4 + 179) + 14 + 2;
  let mut out = Vec::with_capacity(hdr_cap + scan_bytes + rst_bytes);

  // SOI
  out.extend_from_slice(&[0xFF, 0xD8]);

  // APP0 / JFIF (DPI at exact offset 13..18, matching SkJpegEncoder + page.rs JpegDpi)
  let dpi_val = (72.0 * density).round().clamp(1.0, 65535.0) as u16;
  let [l, r] = dpi_val.to_be_bytes();
  out.extend_from_slice(&[
    0xFF, 0xE0, 0x00, 0x10,
    b'J', b'F', b'I', b'F', 0x00,
    0x01, 0x01,
    0x01, l, r, l, r,
    0x00, 0x00,
  ]);

  // DQT (Y=0, C=1)
  write_dqt(&mut out, 0, luma_qt);
  write_dqt(&mut out, 1, chroma_qt);

  // SOF0 (Baseline DCT, 8-bit, 3 components)
  let [hb, lb] = (height as u16).to_be_bytes();
  let [wb, lw] = (width as u16).to_be_bytes();
  let y_samp = if downsample { 0x22 } else { 0x11 };
  out.extend_from_slice(&[
    0xFF, 0xC0, 0x00, 0x11, 0x08,
    hb, lb, wb, lw,
    0x03,
    0x01, y_samp, 0x00,
    0x02, 0x11, 0x01,
    0x03, 0x11, 0x01,
  ]);

  // DRI (only for multi-strip parallel encodes)
  if let Some(interval) = dri {
    let [ri_hi, ri_lo] = interval.to_be_bytes();
    out.extend_from_slice(&[0xFF, 0xDD, 0x00, 0x04, ri_hi, ri_lo]);
  }

  // DHT (Annex K standard tables)
  write_dht(&mut out, 0x00, &DC_LUMA_BITS, &DC_LUMA_VALS);
  write_dht(&mut out, 0x10, &AC_LUMA_BITS, &AC_LUMA_VALS);
  write_dht(&mut out, 0x01, &DC_CHROMA_BITS, &DC_CHROMA_VALS);
  write_dht(&mut out, 0x11, &AC_CHROMA_BITS, &AC_CHROMA_VALS);

  // SOS
  out.extend_from_slice(&[
    0xFF, 0xDA, 0x00, 0x0C, 0x03,
    0x01, 0x00,
    0x02, 0x11,
    0x03, 0x11,
    0x00, 0x3F, 0x00,
  ]);

  // Entropy-coded strips joined by RST0..RST7
  for (idx, strip) in strips.iter().enumerate() {
    if idx > 0 {
      out.extend_from_slice(&[0xFF, 0xD0 + ((idx - 1) & 7) as u8]);
    }
    out.extend_from_slice(strip);
  }

  // EOI
  out.extend_from_slice(&[0xFF, 0xD9]);
  out
}

fn encode_raw_pixels(
  src: &[u8],
  stride: usize,
  width: usize,
  height: usize,
  is_bgra: bool,
  quality: u32,
  downsample: bool,
  density: f32,
  force_strips: Option<usize>,
  backend: SimdBackend,
) -> Vec<u8> {
  let luma_qt = QuantTable::from_base(&STD_LUMA_QUANT, quality);
  let chroma_qt = QuantTable::from_base(&STD_CHROMA_QUANT, quality);
  let mcu_size = if downsample { 16 } else { 8 };
  let mcu_cols = width.div_ceil(mcu_size);
  let mcu_rows = height.div_ceil(mcu_size);
  let pixels = width * height;
  let threads = rayon::current_num_threads();

  let (actual_strips, rows_per_strip) = if let Some(forced) = force_strips {
    let max_rps = (65535 / mcu_cols.max(1)).max(1);
    let rps = mcu_rows.div_ceil(forced.max(1)).min(max_rps).max(1);
    (mcu_rows.div_ceil(rps), rps)
  } else if pixels < 200_000 || threads < 2 || mcu_rows < 2 || mcu_cols > 65535 {
    (1, mcu_rows)
  } else {
    let max_rps = (65535 / mcu_cols).max(1);
    let target_strips = if pixels < 1_500_000 {
      threads.min(4)
    } else {
      (threads * 2).min(16)
    };
    let rps = mcu_rows.div_ceil(target_strips).min(max_rps).max(1);
    (mcu_rows.div_ceil(rps), rps)
  };

  let strips: Vec<Vec<u8>> = if actual_strips == 1 {
    vec![encode_strip(
      src, stride, width, height, is_bgra, downsample,
      0, mcu_rows, mcu_cols, &luma_qt, &chroma_qt, backend,
    )]
  } else {
    (0..actual_strips)
      .into_par_iter()
      .map(|s| {
        let mr0 = s * rows_per_strip;
        let mr1 = (mr0 + rows_per_strip).min(mcu_rows);
        encode_strip(
          src, stride, width, height, is_bgra, downsample,
          mr0, mr1, mcu_cols, &luma_qt, &chroma_qt, backend,
        )
      })
      .collect()
  };

  let dri = if actual_strips > 1 {
    Some((rows_per_strip * mcu_cols) as u16)
  } else {
    None
  };
  assemble_jpeg(width, height, downsample, density, &luma_qt, &chroma_qt, dri, &strips)
}

/// Multi-core SIMD Baseline JPEG encoder for sRGB N32 (`RGBA8888` / `BGRA8888`) `SkImage`s.
/// Matches `SkJpegEncoder`'s default `AlphaOption::Ignore` semantics (reads stored R/G/B bytes).
/// Returns `None` for non-sRGB (e.g. Display-P3), non-N32, oversized, or disabled kill-switch so caller falls back to `SkJpegEncoder`.
pub fn encode_jpeg_fast(
  image: &SkImage,
  quality: u32,
  downsample: bool,
  density: f32,
) -> Option<Vec<u8>> {
  if !fast_jpeg_enabled() {
    return None;
  }

  // Preserve Display-P3 ICC profile via SkJpegEncoder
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

  let width = pm.width() as usize;
  let height = pm.height() as usize;
  if width == 0 || height == 0 || width > 65535 || height > 65535 {
    return None;
  }

  let src_stride = pm.row_bytes();
  let src_bytes = pm.bytes()?;
  if src_bytes.len() < (height - 1) * src_stride + width * 4 {
    return None;
  }

  let backend = detect_backend();
  Some(encode_raw_pixels(
    src_bytes, src_stride, width, height, is_bgra,
    quality, downsample, density, None, backend,
  ))
}

#[cfg(test)]
mod tests {
  use super::*;
  use skia_safe::{
    AlphaType, ColorSpace, Data, ImageInfo,
    image::{CachingHint, images},
    jpeg_encoder,
  };

  fn make_rich_rgba(w: usize, h: usize) -> Vec<u8> {
    let mut px = vec![0u8; w * h * 4];
    for y in 0..h {
      for x in 0..w {
        let p = (y * w + x) * 4;
        // Blend smooth gradient, UI rectangles, and pseudo-random high-frequency detail
        let hval = ((x as u32).wrapping_mul(374761393) ^ (y as u32).wrapping_mul(668265263))
          .wrapping_mul(1274126177) >> 24;
        let is_box = (x % 97) < 32 && (y % 83) < 28;
        let r = if is_box { 245 } else { ((x * 255 / w.max(1)) as u32 + (hval & 31)).min(255) as u8 };
        let g = if is_box { 70 } else { ((y * 255 / h.max(1)) as u32 + ((hval >> 2) & 31)).min(255) as u8 };
        let b = if is_box { 130 } else { (((x + y) * 127 / (w + h).max(1)) as u32 + ((hval >> 3) & 31)).min(255) as u8 };
        px[p] = r;
        px[p + 1] = g;
        px[p + 2] = b;
        px[p + 3] = 255;
      }
    }
    px
  }

  fn compute_psnr(a: &[u8], b: &[u8]) -> f64 {
    let mut mse = 0f64;
    let mut n = 0usize;
    for (pa, pb) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
      for c in 0..3 {
        let d = pa[c] as f64 - pb[c] as f64;
        mse += d * d;
        n += 1;
      }
    }
    mse /= n as f64;
    if mse == 0.0 { 99.9 } else { 10.0 * (255.0 * 255.0 / mse).log10() }
  }

  fn decode_rgb(bytes: &[u8], info: &ImageInfo) -> Vec<u8> {
    let img = images::deferred_from_encoded_data(&Data::new_copy(bytes), None)
      .and_then(|lazy| lazy.make_raster_image(None, CachingHint::Disallow))
      .expect("Skia failed to decode JPEG");
    assert_eq!(img.dimensions(), info.dimensions());
    let mut out = vec![0u8; info.width() as usize * info.height() as usize * 4];
    assert!(img.read_pixels(info, &mut out, info.width() as usize * 4, (0, 0), CachingHint::Disallow));
    out
  }

  #[test]
  fn quant_reciprocal_matches_exact_division() {
    for qval in 1u32..=255 {
      let d = qval * 8;
      let half = (d >> 1) as u16;
      let b = 32 - (d - 1).leading_zeros();
      let recip = if (d & (d - 1)) == 0 {
        0u16
      } else {
        (((1u64 << (16 + b)) + d as u64 - 1) / d as u64 - 65536) as u16
      };
      for x in -16000i16..=16000i16 {
        let got = quant_scalar_one(x, half, recip, b as u8);
        let mag = ((x as i32).abs() + (d as i32 >> 1)) / d as i32;
        let expected = if x < 0 { -mag } else { mag };
        assert_eq!(got, expected, "qval={qval} d={d} x={x} got={got} expected={expected}");
      }
    }
  }

  #[test]
  fn simd_fdct_and_quant_match_scalar_bit_exact() {
    let backend = detect_backend();
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_u64 = || {
      state ^= state << 13;
      state ^= state >> 7;
      state ^= state << 17;
      state
    };

    for &q in &[10u32, 60, 85, 95, 100] {
      let lqt = QuantTable::from_base(&STD_LUMA_QUANT, q);
      let cqt = QuantTable::from_base(&STD_CHROMA_QUANT, q);

      // 120 test blocks: constant extremes, checkerboard, random
      for case in 0..120 {
        let mut blk = [0i16; 64];
        match case {
          0 => blk.fill(-128),
          1 => blk.fill(127),
          2 => blk.fill(0),
          3 => for i in 0..64 { blk[i] = if ((i / 8) + (i % 8)) % 2 == 0 { -128 } else { 127 }; },
          4 => for i in 0..64 { blk[i] = if (i % 8) < 4 { -128 } else { 127 }; },
          _ => for i in 0..64 { blk[i] = ((next_u64() & 0xFF) as i16) - 128; },
        }

        for qt in [&lqt, &cqt] {
          let mut expected = [0i16; 64];
          let mut got = [0i16; 64];
          fdct_and_quant_scalar(&blk, qt, &mut expected);
          fdct_and_quant(&blk, qt, &mut got, backend);
          assert_eq!(got, expected, "FDCT+quant mismatch q={q} case={case}");
        }
      }
    }

    // Also test RGB->YCbCr 4:4:4 and 4:2:0 bit-exactness across RGBA & BGRA
    let (w, h) = (32usize, 32usize);
    let mut rgba = vec![0u8; w * h * 4];
    for px in rgba.chunks_exact_mut(4) {
      let r = next_u64();
      px[0] = r as u8;
      px[1] = (r >> 8) as u8;
      px[2] = (r >> 16) as u8;
      px[3] = (r >> 24) as u8;
    }

    for is_bgra in [false, true] {
      let (mut sy, mut scb, mut scr) = ([0i16; 64], [0i16; 64], [0i16; 64]);
      let (mut vy, mut vcb, mut vcr) = ([0i16; 64], [0i16; 64], [0i16; 64]);
      fill_mcu_444_scalar(&rgba, w * 4, w, h, 8, 8, is_bgra, &mut sy, &mut scb, &mut scr);
      match backend {
        #[cfg(target_arch = "x86_64")]
        SimdBackend::Avx2 => unsafe { simd_x86::fill_mcu_444_avx2(&rgba, w * 4, 8, 8, is_bgra, &mut vy, &mut vcb, &mut vcr) },
        #[cfg(target_arch = "aarch64")]
        SimdBackend::Neon => unsafe { simd_neon::fill_mcu_444_neon(&rgba, w * 4, 8, 8, is_bgra, &mut vy, &mut vcb, &mut vcr) },
        SimdBackend::Scalar => fill_mcu_444_scalar(&rgba, w * 4, w, h, 8, 8, is_bgra, &mut vy, &mut vcb, &mut vcr),
      }
      assert_eq!(vy, sy, "444 Y mismatch is_bgra={is_bgra}");
      assert_eq!(vcb, scb, "444 Cb mismatch is_bgra={is_bgra}");
      assert_eq!(vcr, scr, "444 Cr mismatch is_bgra={is_bgra}");

      let (mut sy4, mut scb4, mut scr4) = ([[0i16; 64]; 4], [0i16; 64], [0i16; 64]);
      let (mut vy4, mut vcb4, mut vcr4) = ([[0i16; 64]; 4], [0i16; 64], [0i16; 64]);
      fill_mcu_420_scalar(&rgba, w * 4, w, h, 0, 16, is_bgra, &mut sy4, &mut scb4, &mut scr4);
      match backend {
        #[cfg(target_arch = "x86_64")]
        SimdBackend::Avx2 => unsafe { simd_x86::fill_mcu_420_avx2(&rgba, w * 4, 0, 16, is_bgra, &mut vy4, &mut vcb4, &mut vcr4) },
        #[cfg(target_arch = "aarch64")]
        SimdBackend::Neon => unsafe { simd_neon::fill_mcu_420_neon(&rgba, w * 4, 0, 16, is_bgra, &mut vy4, &mut vcb4, &mut vcr4) },
        SimdBackend::Scalar => fill_mcu_420_scalar(&rgba, w * 4, w, h, 0, 16, is_bgra, &mut vy4, &mut vcb4, &mut vcr4),
      }
      assert_eq!(vy4, sy4, "420 Y mismatch is_bgra={is_bgra}");
      assert_eq!(vcb4, scb4, "420 Cb mismatch is_bgra={is_bgra}");
      assert_eq!(vcr4, scr4, "420 Cr mismatch is_bgra={is_bgra}");
    }
  }

  #[test]
  fn parallel_jpeg_roundtrip_and_psnr_parity() {
    let sizes = [(63usize, 47usize), (513, 389), (1024, 601)];
    let qualities = [60u32, 85, 100];

    for &(w, h) in &sizes {
      let rgba = make_rich_rgba(w, h);
      let mut bgra = rgba.clone();
      for px in bgra.chunks_exact_mut(4) {
        px.swap(0, 2);
      }

      for (ct, pixels) in [(ColorType::RGBA8888, &rgba), (ColorType::BGRA8888, &bgra)] {
        let info = ImageInfo::new((w as i32, h as i32), ct, AlphaType::Premul, ColorSpace::new_srgb());
        let img = images::raster_from_data(&info, Data::new_copy(pixels), w * 4).unwrap();
        let ref_rgba_info = ImageInfo::new((w as i32, h as i32), ColorType::RGBA8888, AlphaType::Premul, ColorSpace::new_srgb());

        for &q in &qualities {
          for downsample in [false, true] {
            let fast = encode_jpeg_fast(&img, q, downsample, 1.0).expect("encode_jpeg_fast returned None");
            let sk_opts = jpeg_encoder::Options {
              quality: q,
              downsample: if downsample {
                jpeg_encoder::Downsample::BothDirections
              } else {
                jpeg_encoder::Downsample::No
              },
              ..jpeg_encoder::Options::default()
            };
            let skia_data = jpeg_encoder::encode_image(None, &img, &sk_opts).expect("SkJpegEncoder failed");

            let fast_dec = decode_rgb(&fast, &ref_rgba_info);
            let skia_dec = decode_rgb(skia_data.as_bytes(), &ref_rgba_info);
            let psnr_fast = compute_psnr(&rgba, &fast_dec);
            let psnr_skia = compute_psnr(&rgba, &skia_dec);
            let diff = psnr_fast - psnr_skia;
            assert!(
              diff.abs() <= 0.15,
              "PSNR drift too large ({w}x{h} q={q} ds={downsample} ct={ct:?}): fast={psnr_fast:.2} skia={psnr_skia:.2} diff={diff:+.2}"
            );
          }
        }
      }
    }
  }

  #[test]
  fn dri_overflow_and_rst_wraparound_gt_8_strips() {
    let (w, h) = (321usize, 353usize);
    let rgba = make_rich_rgba(w, h);
    let info = ImageInfo::new((w as i32, h as i32), ColorType::RGBA8888, AlphaType::Premul, ColorSpace::new_srgb());
    let backend = detect_backend();

    for downsample in [false, true] {
      // Force 12 strips so RST0..RST7 wraps around to RST0..RST2
      let jpeg = encode_raw_pixels(&rgba, w * 4, w, h, false, 85, downsample, 2.0, Some(12), backend);
      // Verify DPI at offset 13..18 == 144 (72 * 2)
      assert_eq!(&jpeg[13..18], &[1, 0x00, 0x90, 0x00, 0x90]);
      // Count RST markers
      let mut rst_seen = Vec::new();
      let mut i = 0;
      let mut in_scan = false;
      while i + 1 < jpeg.len() {
        if jpeg[i] == 0xFF {
          let m = jpeg[i + 1];
          if m == 0xDA {
            in_scan = true;
            let len = u16::from_be_bytes([jpeg[i + 2], jpeg[i + 3]]) as usize;
            i += 2 + len;
            continue;
          }
          if in_scan {
            if (0xD0..=0xD7).contains(&m) {
              rst_seen.push(m);
            } else if m == 0xD9 {
              break;
            }
          }
          i += 2;
          continue;
        }
        i += 1;
      }
      assert!(rst_seen.len() >= 10, "expected >=10 RST markers, got {}", rst_seen.len());
      for (k, &m) in rst_seen.iter().enumerate() {
        assert_eq!(m, 0xD0 + (k & 7) as u8, "RST wraparound error at k={k}");
      }

      let dec = decode_rgb(&jpeg, &info);
      let psnr = compute_psnr(&rgba, &dec);
      let img = images::raster_from_data(&info, Data::new_copy(&rgba), w * 4).unwrap();
      let sk_opts = jpeg_encoder::Options {
        quality: 85,
        downsample: if downsample {
          jpeg_encoder::Downsample::BothDirections
        } else {
          jpeg_encoder::Downsample::No
        },
        ..jpeg_encoder::Options::default()
      };
      let skia_data = jpeg_encoder::encode_image(None, &img, &sk_opts).expect("SkJpegEncoder failed");
      let skia_dec = decode_rgb(skia_data.as_bytes(), &info);
      let psnr_skia = compute_psnr(&rgba, &skia_dec);
      assert!(
        (psnr - psnr_skia).abs() <= 0.15,
        "PSNR drift after RST wraparound (ds={downsample}): fast={psnr:.2} skia={psnr_skia:.2}"
      );
    }

    // Verify BitWriter byte-stuffs a padded 0xFF byte in finish_strip()
    let mut bw = BitWriter::with_capacity(8);
    bw.put_bits(0b11111, 5); // remaining 3 bits padded with 1s -> 0xFF -> must stuff 0x00!
    bw.finish_strip();
    assert_eq!(bw.out, vec![0xFF, 0x00]);
  }
}
