//! Pure-Rust IEEE-754 `f16` / `bf16` conversions and read-only OS memory-mapped files (`Mmap`).
//! Replaces the `half` and `memmap2` crates with zero external dependencies.
use std::ops::Deref;

/// IEEE-754 binary16 (half precision) floating-point value.
#[allow(non_camel_case_types)]
#[derive(Copy, Clone, Default, Debug, PartialEq, Eq)]
#[repr(transparent)]
pub struct f16(pub u16);

impl f16 {
    #[inline]
    pub const fn from_bits(bits: u16) -> Self { Self(bits) }
    #[inline]
    pub const fn to_bits(self) -> u16 { self.0 }
    #[inline]
    pub const fn from_le_bytes(b: [u8; 2]) -> Self { Self(u16::from_le_bytes(b)) }
    #[inline]
    pub const fn to_le_bytes(self) -> [u8; 2] { self.0.to_le_bytes() }

    #[inline]
    pub fn from_f32(v: f32) -> Self {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let frac = bits & 0x007F_FFFF;

        if exp == 0xFF {
            // Inf or NaN
            if frac == 0 {
                return Self(sign | 0x7C00);
            }
            let qnan = ((frac >> 13) as u16) | 0x0200;
            return Self(sign | 0x7C00 | qnan);
        }

        let new_exp = exp - 127 + 15;
        if new_exp >= 31 {
            // Overflow -> Inf
            return Self(sign | 0x7C00);
        }
        if new_exp <= 0 {
            if new_exp < -10 {
                return Self(sign);
            }
            // Subnormal with round-to-nearest-even
            let mant = (frac | 0x0080_0000) as u32;
            let shift = (14 - new_exp) as u32;
            let half = 1u32 << (shift - 1);
            let rem = mant & ((1u32 << shift) - 1);
            let mut sub = (mant >> shift) as u16;
            if rem > half || (rem == half && (sub & 1) != 0) {
                sub += 1;
            }
            return Self(sign | sub);
        }

        // Normal with round-to-nearest-even
        let mut h = ((new_exp as u32) << 10) | (frac >> 13);
        let rem = frac & 0x1FFF;
        if rem > 0x1000 || (rem == 0x1000 && (h & 1) != 0) {
            h += 1;
        }
        Self(sign | (h as u16))
    }

    #[inline]
    pub fn to_f32(self) -> f32 {
        let bits = self.0 as u32;
        let sign = (bits & 0x8000) << 16;
        let exp = (bits >> 10) & 0x1F;
        let frac = bits & 0x03FF;

        let f32_bits = if exp == 0 {
            if frac == 0 {
                sign
            } else {
                // Subnormal
                let mut e = 127 - 14u32;
                let mut f = frac;
                while (f & 0x0400) == 0 {
                    f <<= 1;
                    e -= 1;
                }
                f &= 0x03FF;
                sign | (e << 23) | (f << 13)
            }
        } else if exp == 31 {
            // Inf or NaN
            sign | 0x7F80_0000 | (frac << 13)
        } else {
            sign | ((exp + (127 - 15)) << 23) | (frac << 13)
        };
        f32::from_bits(f32_bits)
    }
}

/// Brain floating-point (`bfloat16`) value.
#[allow(non_camel_case_types)]
#[derive(Copy, Clone, Default, Debug, PartialEq, Eq)]
#[repr(transparent)]
pub struct bf16(pub u16);

impl bf16 {
    #[inline]
    pub const fn from_bits(bits: u16) -> Self { Self(bits) }
    #[inline]
    pub const fn to_bits(self) -> u16 { self.0 }
    #[inline]
    pub const fn from_le_bytes(b: [u8; 2]) -> Self { Self(u16::from_le_bytes(b)) }
    #[inline]
    pub const fn to_le_bytes(self) -> [u8; 2] { self.0.to_le_bytes() }

    #[inline]
    pub fn from_f32(v: f32) -> Self {
        let bits = v.to_bits();
        if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
            // NaN: quiet it
            return Self(((bits >> 16) as u16) | 0x0040);
        }
        let lsb = (bits >> 16) & 1;
        let rounded = bits.wrapping_add(0x7FFF + lsb);
        Self((rounded >> 16) as u16)
    }

    #[inline]
    pub fn to_f32(self) -> f32 {
        f32::from_bits((self.0 as u32) << 16)
    }
}

/// Read-only memory-mapped file.
pub struct Mmap {
    ptr: *const u8,
    len: usize,
    #[cfg(windows)]
    mapping: *mut std::ffi::c_void,
}

unsafe impl Send for Mmap {}
unsafe impl Sync for Mmap {}

impl Deref for Mmap {
    type Target = [u8];
    #[inline]
    fn deref(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }
}

#[cfg(windows)]
mod os_mmap {
    use super::Mmap;
    use std::ffi::c_void;
    use std::fs::File;
    use std::io;
    use std::os::windows::io::AsRawHandle;

    const PAGE_READONLY: u32 = 0x02;
    const FILE_MAP_READ: u32 = 0x04;

    unsafe extern "system" {
        fn CreateFileMappingW(
            hfile: *mut c_void,
            attrs: *const c_void,
            protect: u32,
            max_hi: u32,
            max_lo: u32,
            name: *const u16,
        ) -> *mut c_void;
        fn MapViewOfFile(
            hmap: *mut c_void,
            access: u32,
            off_hi: u32,
            off_lo: u32,
            bytes: usize,
        ) -> *mut c_void;
        fn UnmapViewOfFile(addr: *const c_void) -> i32;
        fn CloseHandle(h: *mut c_void) -> i32;
    }

    impl Mmap {
        pub unsafe fn map(file: &File) -> io::Result<Self> {
            let len = file.metadata()?.len() as usize;
            if len == 0 {
                return Ok(Self { ptr: std::ptr::null(), len: 0, mapping: std::ptr::null_mut() });
            }
            let h = file.as_raw_handle();
            let mapping = unsafe { CreateFileMappingW(h, std::ptr::null(), PAGE_READONLY, 0, 0, std::ptr::null()) };
            if mapping.is_null() {
                return Err(io::Error::last_os_error());
            }
            let view = unsafe { MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, len) };
            if view.is_null() {
                let err = io::Error::last_os_error();
                unsafe { CloseHandle(mapping) };
                return Err(err);
            }
            Ok(Self { ptr: view as *const u8, len, mapping })
        }
    }

    impl Drop for Mmap {
        fn drop(&mut self) {
            unsafe {
                if !self.ptr.is_null() {
                    UnmapViewOfFile(self.ptr as *const c_void);
                }
                if !self.mapping.is_null() {
                    CloseHandle(self.mapping);
                }
            }
        }
    }
}

#[cfg(unix)]
mod os_mmap {
    use super::Mmap;
    use std::ffi::c_void;
    use std::fs::File;
    use std::io;
    use std::os::unix::io::AsRawFd;

    const PROT_READ: i32 = 1;
    const MAP_PRIVATE: i32 = 2;

    unsafe extern "C" {
        fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
    }

    impl Mmap {
        pub unsafe fn map(file: &File) -> io::Result<Self> {
            let len = file.metadata()?.len() as usize;
            if len == 0 {
                return Ok(Self { ptr: std::ptr::null(), len: 0 });
            }
            let ptr = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, file.as_raw_fd(), 0) };
            if ptr == (!0usize as *mut c_void) {
                return Err(io::Error::last_os_error());
            }
            Ok(Self { ptr: ptr as *const u8, len })
        }
    }

    impl Drop for Mmap {
        fn drop(&mut self) {
            if !self.ptr.is_null() && self.len > 0 {
                unsafe { munmap(self.ptr as *mut c_void, self.len) };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_and_bf16_roundtrip() {
        for &v in &[0.0f32, -0.0, 1.0, -1.0, 0.5, 65504.0, 1e-4, 3.140625, f32::INFINITY, f32::NEG_INFINITY] {
            let h = f16::from_f32(v);
            let back = h.to_f32();
            if v.is_infinite() {
                assert_eq!(back, v);
            } else {
                assert!((back - v).abs() <= v.abs() * 1e-3 + 1e-6, "f16 mismatch for {v}: got {back}");
            }
            let b = bf16::from_f32(v);
            let bback = b.to_f32();
            if v.is_infinite() {
                assert_eq!(bback, v);
            } else {
                assert!((bback - v).abs() <= v.abs() * 1e-2 + 1e-6, "bf16 mismatch for {v}: got {bback}");
            }
        }
        assert!(f16::from_f32(f32::NAN).to_f32().is_nan());
        assert!(bf16::from_f32(f32::NAN).to_f32().is_nan());
    }
}
