//! Load-time weight repacking into kernel-friendly "structure of arrays" layouts (no change in values).
//!
//! Q8_0 rows (34-byte blocks: f16 d, i8 q[32]) -> qs: i8 [rows][K] + d: f16 [rows][K/32]
//! NVFP4 rows (36-byte blocks: u8 d[4], u8 qs[32]) -> qs: u8 [rows][K/2] + sc: u8 [rows][K/16]
//! Rows are processed in parallel on all CPU cores.

use anyhow::{Result, ensure};

/// Repacked matrix: two planes.
pub struct Soa {
    pub qs: Vec<u8>,
    pub sc: Vec<u8>,
}

fn par_rows(rows: usize, f: impl Fn(std::ops::Range<usize>) + Sync) {
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).min(32);
    let per = rows.div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for start in (0..rows).step_by(per) {
            let f = &f;
            s.spawn(move || f(start..(start + per).min(rows)));
        }
    });
}

/// Shared mutable output for disjoint parallel writes.
struct Out(*mut u8);
unsafe impl Sync for Out {}
unsafe impl Send for Out {}

pub fn q8_soa(src: &[u8], rows: usize, k: usize) -> Result<Soa> {
    let mut qs = vec![0u8; rows * k];
    let mut sc = vec![0u8; rows * k / 16];
    q8_soa_into(src, rows, k, &mut qs, &mut sc)?;
    Ok(Soa { qs, sc })
}

/// Q8_0 rows into caller-provided planes (qs: rows * k bytes, sc: rows * k / 16 bytes).
pub fn q8_soa_into(src: &[u8], rows: usize, k: usize, qs: &mut [u8], sc: &mut [u8]) -> Result<()> {
    ensure!(k % 32 == 0 && src.len() == rows * k / 32 * 34, "q8_soa: bad shape");
    ensure!(qs.len() == rows * k && sc.len() == rows * k / 16, "q8_soa: bad output size");
    let nb = k / 32;
    let (oq, os) = (Out(qs.as_mut_ptr()), Out(sc.as_mut_ptr()));
    par_rows(rows, |r| {
        let (oq, os) = (&oq, &os);
        for row in r {
            for b in 0..nb {
                let blk = &src[(row * nb + b) * 34..(row * nb + b + 1) * 34];
                unsafe {
                    std::ptr::copy_nonoverlapping(blk.as_ptr(), os.0.add((row * nb + b) * 2), 2);
                    std::ptr::copy_nonoverlapping(blk.as_ptr().add(2), oq.0.add(row * k + b * 32), 32);
                }
            }
        }
    });
    Ok(())
}

pub fn nvfp4_soa(src: &[u8], rows: usize, k: usize) -> Result<Soa> {
    let mut qs = vec![0u8; rows * k / 2];
    let mut sc = vec![0u8; rows * k / 16];
    nvfp4_soa_into(src, rows, k, &mut qs, &mut sc)?;
    Ok(Soa { qs, sc })
}

/// NVFP4 rows into caller-provided planes (qs: rows * k / 2 bytes, sc: rows * k / 16 bytes).
pub fn nvfp4_soa_into(src: &[u8], rows: usize, k: usize, qs: &mut [u8], sc: &mut [u8]) -> Result<()> {
    ensure!(k % 64 == 0 && src.len() == rows * k / 64 * 36, "nvfp4_soa: bad shape");
    ensure!(qs.len() == rows * k / 2 && sc.len() == rows * k / 16, "nvfp4_soa: bad output size");
    let nb = k / 64;
    let (oq, os) = (Out(qs.as_mut_ptr()), Out(sc.as_mut_ptr()));
    par_rows(rows, |r| {
        let (oq, os) = (&oq, &os);
        for row in r {
            for b in 0..nb {
                let blk = &src[(row * nb + b) * 36..(row * nb + b + 1) * 36];
                unsafe {
                    std::ptr::copy_nonoverlapping(blk.as_ptr(), os.0.add((row * nb + b) * 4), 4);
                    std::ptr::copy_nonoverlapping(blk.as_ptr().add(4), oq.0.add((row * nb + b) * 32), 32);
                }
            }
        }
    });
    // the expert kernels decode UE4M3 scales with a normal-number bit trick (no subnormals, no zero, no sign bit)
    ensure!(
        sc.iter().all(|&b| b & 0x78 != 0 && b & 0x80 == 0),
        "nvfp4_soa: subnormal/zero/negative block scales are not supported by the fast expert kernels"
    );
    Ok(())
}

/// Low-bit formats whose expert tensors load in the split layout (kernels/codecs.cuh, code = ggml id + 64): every
/// block's leading f16 scale d moves to the sc plane (f16 [rows][K / blk]), qs keeps the rest of each block.
/// Q5_0 / Q5_1 also regroup every 4 blocks as their 4 x 16 nibble bytes, then their 4 qh words (80 B, 16-byte aligned).
pub fn splits(id: u32) -> bool {
    use crate::codecs::{IQ1_M, IQ1_S, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS, IQ4_NL, IQ4_XS, MXFP4, Q2_0, Q5_0, Q5_1};
    matches!(id, IQ2_XXS | IQ2_XS | IQ2_S | IQ1_S | IQ1_M | IQ3_XXS | IQ3_S | IQ4_NL | IQ4_XS | MXFP4 | Q5_0 | Q5_1 | Q2_0)
}

/// Bytes of every block moved to the sc plane, in order (padded to the second value), so that the quant data left
/// in qs is aligned: IQ4_XS d | scales_h | scales_l, IQ3_S d | qh | scales, IQ1_M its scale words, MXFP4 its E8M0
/// scale, Q5_1 d | m, else d
/// (codecs.cuh split_sc / split_qb).
fn split_hdr(id: u32) -> (&'static [(usize, usize)], usize) {
    use crate::codecs::{IQ1_M, IQ3_S, IQ4_XS, MXFP4, Q5_1};
    match id {
        Q5_1 => (&[(0, 4)], 4),
        IQ4_XS => (&[(0, 8)], 8),
        MXFP4 => (&[(0, 1)], 1),
        IQ3_S => (&[(0, 2), (66, 8), (106, 4)], 16),
        IQ1_M => (&[(48, 8)], 8),
        _ => (&[(0, 2)], 2),
    }
}

pub fn split_d(src: &[u8], rows: usize, k: usize, id: u32) -> Result<Soa> {
    let (e, bb) = inkling_core::GgmlType::Other(id).block().expect("known quant format");
    ensure!(k % e == 0 && src.len() == rows * k / e * bb, "split_d: bad shape");
    let q5 = id == crate::codecs::Q5_0 || id == crate::codecs::Q5_1;
    ensure!(!q5 || (k / e) % 4 == 0, "split_d: Q5_0 / Q5_1 rows must hold a multiple of 4 blocks");
    let (hdr, hb) = split_hdr(id);
    let moved: usize = hdr.iter().map(|r| r.1).sum();
    // the bytes that stay in qs: the complement of the header ranges
    let mut keep = Vec::new();
    let mut at = 0;
    for &(o, n) in hdr {
        if o > at {
            keep.push((at, o - at));
        }
        at = o + n;
    }
    if at < bb {
        keep.push((at, bb - at));
    }
    let (nb, qb) = (k / e, bb - moved);
    let mut qs = vec![0u8; rows * nb * qb];
    let mut sc = vec![0u8; rows * nb * hb];
    let (oq, os) = (Out(qs.as_mut_ptr()), Out(sc.as_mut_ptr()));
    par_rows(rows, |r| {
        let (oq, os) = (&oq, &os);
        for row in r {
            for b in 0..nb {
                let i = row * nb + b;
                let blk = &src[i * bb..(i + 1) * bb];
                unsafe {
                    let mut o = os.0.add(i * hb);
                    for &(at, n) in hdr {
                        std::ptr::copy_nonoverlapping(blk.as_ptr().add(at), o, n);
                        o = o.add(n);
                    }
                    if q5 {
                        let c = oq.0.add((row * nb + b / 4 * 4) * qb);
                        std::ptr::copy_nonoverlapping(blk.as_ptr().add(moved + 4), c.add(16 * (b % 4)), 16);
                        std::ptr::copy_nonoverlapping(blk.as_ptr().add(moved), c.add(64 + 4 * (b % 4)), 4);
                    } else {
                        let mut o = oq.0.add(i * qb);
                        for &(at, n) in &keep {
                            std::ptr::copy_nonoverlapping(blk.as_ptr().add(at), o, n);
                            o = o.add(n);
                        }
                    }
                }
            }
        }
    });
    Ok(Soa { qs, sc })
}
