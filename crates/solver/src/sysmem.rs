//! Available system memory and temporary-volume disk space, cross-platform.
//! The solver arenas and preflight admission checks size against these so a
//! laptop refuses a workstation-sized spot instead of thrashing into OOM or
//! filling the temporary disk.

use std::path::Path;

/// Currently available RAM in MiB (Linux MemAvailable / Windows
/// ullAvailPhys). None on platforms without a probe.
pub fn avail_mem_mb() -> Option<f64> {
    imp::avail_mem_mb()
}

/// Currently available free bytes for the caller on the filesystem holding
/// `path`. None on platforms without a probe or if the path cannot be queried.
pub fn avail_disk_bytes(path: &Path) -> Option<u64> {
    imp::avail_disk_bytes(path)
}

/// Currently available free bytes on the OS temporary volume (`std::env::temp_dir()`).
pub fn avail_temp_disk_bytes() -> Option<u64> {
    avail_disk_bytes(&std::env::temp_dir())
}

#[cfg(target_os = "linux")]
mod imp {
    use std::path::Path;

    pub fn avail_mem_mb() -> Option<f64> {
        let s = std::fs::read_to_string("/proc/meminfo").ok()?;
        s.lines()
            .find(|l| l.starts_with("MemAvailable:"))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|kb| kb.parse::<f64>().ok())
            .map(|kb| kb / 1024.0)
    }

    #[cfg(target_pointer_width = "64")]
    pub fn avail_disk_bytes(path: &Path) -> Option<u64> {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;

        // glibc / musl 64-bit Linux `struct statvfs` (112 bytes; f_frsize at 8, f_bavail at 32).
        #[repr(C)]
        struct StatVfs {
            f_bsize: u64,
            f_frsize: u64,
            f_blocks: u64,
            f_bfree: u64,
            f_bavail: u64,
            _rest: [u64; 9],
        }
        extern "C" {
            fn statvfs(path: *const std::ffi::c_char, buf: *mut StatVfs) -> std::ffi::c_int;
        }
        let cpath = CString::new(path.as_os_str().as_bytes()).ok()?;
        let mut st = std::mem::MaybeUninit::<StatVfs>::zeroed();
        // SAFETY: `cpath` is NUL-terminated and `st` has the exact Linux LP64 statvfs layout.
        let rc = unsafe { statvfs(cpath.as_ptr(), st.as_mut_ptr()) };
        if rc != 0 {
            return None;
        }
        // SAFETY: `statvfs` returned 0, so `st` is initialized.
        let st = unsafe { st.assume_init() };
        st.f_bavail.checked_mul(st.f_frsize)
    }

    #[cfg(not(target_pointer_width = "64"))]
    pub fn avail_disk_bytes(_path: &Path) -> Option<u64> {
        None
    }
}

#[cfg(windows)]
mod imp {
    use std::path::Path;

    // GlobalMemoryStatusEx and GetDiskFreeSpaceExW from kernel32 — declared
    // here to avoid pulling in the windows-sys crate for two calls.
    #[repr(C)]
    struct MemoryStatusEx {
        length: u32,
        memory_load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page_file: u64,
        avail_page_file: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_extended_virtual: u64,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(buf: *mut MemoryStatusEx) -> i32;
        fn GetDiskFreeSpaceExW(
            directory_name: *const u16,
            free_bytes_available_to_caller: *mut u64,
            total_number_of_bytes: *mut u64,
            total_number_of_free_bytes: *mut u64,
        ) -> i32;
    }

    pub fn avail_mem_mb() -> Option<f64> {
        let mut st = MemoryStatusEx {
            length: std::mem::size_of::<MemoryStatusEx>() as u32,
            memory_load: 0,
            total_phys: 0,
            avail_phys: 0,
            total_page_file: 0,
            avail_page_file: 0,
            total_virtual: 0,
            avail_virtual: 0,
            avail_extended_virtual: 0,
        };
        // SAFETY: `st` is a correctly sized, initialised MEMORYSTATUSEX.
        let ok = unsafe { GlobalMemoryStatusEx(&mut st) };
        (ok != 0).then(|| st.avail_phys as f64 / (1024.0 * 1024.0))
    }

    pub fn avail_disk_bytes(path: &Path) -> Option<u64> {
        use std::os::windows::ffi::OsStrExt;
        let wide: Vec<u16> = path
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let mut free_avail = 0u64;
        let mut total = 0u64;
        let mut total_free = 0u64;
        // SAFETY: `wide` is NUL-terminated UTF-16 and all out pointers are valid.
        let ok = unsafe {
            GetDiskFreeSpaceExW(wide.as_ptr(), &mut free_avail, &mut total, &mut total_free)
        };
        (ok != 0).then_some(free_avail)
    }
}

#[cfg(target_os = "macos")]
mod imp {
    use std::path::Path;

    pub fn avail_mem_mb() -> Option<f64> {
        None
    }

    pub fn avail_disk_bytes(path: &Path) -> Option<u64> {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;

        let cpath = CString::new(path.as_os_str().as_bytes()).ok()?;
        let mut st = std::mem::MaybeUninit::<libc::statvfs>::zeroed();
        // SAFETY: `cpath` is NUL-terminated and `st` matches `libc::statvfs`.
        let rc = unsafe { libc::statvfs(cpath.as_ptr(), st.as_mut_ptr()) };
        if rc != 0 {
            return None;
        }
        // SAFETY: `statvfs` returned 0, so `st` is initialized.
        let st = unsafe { st.assume_init() };
        (st.f_bavail as u64).checked_mul(st.f_frsize as u64)
    }
}

#[cfg(not(any(target_os = "linux", windows, target_os = "macos")))]
mod imp {
    use std::path::Path;

    pub fn avail_mem_mb() -> Option<f64> {
        None
    }

    pub fn avail_disk_bytes(_path: &Path) -> Option<u64> {
        None
    }
}
