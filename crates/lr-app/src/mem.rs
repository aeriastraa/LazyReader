//! Process memory measurement using Win32 GetProcessMemoryInfo (RAM < 100 MB verification).

use windows::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
use windows::Win32::System::Threading::GetCurrentProcess;

#[derive(Debug, Clone, Copy)]
pub struct MemoryStats {
    pub working_set_mb: f64,
    pub peak_working_set_mb: f64,
    pub private_page_mb: f64,
}

pub fn current_memory() -> MemoryStats {
    unsafe {
        let mut pmc = PROCESS_MEMORY_COUNTERS {
            cb: std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
            ..Default::default()
        };
        let proc = GetCurrentProcess();
        let ok = GetProcessMemoryInfo(proc, &mut pmc, pmc.cb).is_ok();
        if !ok {
            return MemoryStats {
                working_set_mb: 0.0,
                peak_working_set_mb: 0.0,
                private_page_mb: 0.0,
            };
        }
        const MB: f64 = 1024.0 * 1024.0;
        MemoryStats {
            working_set_mb: pmc.WorkingSetSize as f64 / MB,
            peak_working_set_mb: pmc.PeakWorkingSetSize as f64 / MB,
            private_page_mb: pmc.PagefileUsage as f64 / MB,
        }
    }
}
