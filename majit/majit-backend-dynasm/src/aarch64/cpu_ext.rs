//! aarch64-specific per-CPU assembler state held by `DynasmBackend`.
//!
//! PyPy stores `self.malloc_slowpath` and
//! `self.propagate_exception_path` on its one `AssemblerARM64` per CPU.
//! Pyre creates a trace assembler per compilation, so these code buffers live
//! one level higher here and every loop/bridge receives the cached address.

use crate::codebuf::ArenaExecutableBuffer;
use crate::guard::CpuDescrHandle;
use majit_backend::AsmMemoryManager;
use std::sync::Arc;

pub(crate) struct Aarch64CpuExt {
    asm_memory_manager: Arc<AsmMemoryManager>,
    malloc_slowpath_fixed: Option<usize>,
    _malloc_slowpath_fixed_buffer: Option<ArenaExecutableBuffer>,
    propagate_exception_path: Option<usize>,
    _propagate_exception_path_buffer: Option<ArenaExecutableBuffer>,
    /// `AssemblerARM64.wb_slowpath`; `0` where no helper is built yet.
    wb_slowpath: [usize; 5],
    _wb_slowpath_buffers: Vec<ArenaExecutableBuffer>,
    /// `build_frame_realloc_slowpath`: once per CPU. The per-bridge
    /// `_check_frame_depth` calls this address.
    frame_realloc_slowpath: Option<usize>,
    _frame_realloc_slowpath_buffer: Option<ArenaExecutableBuffer>,
    /// `AssemblerARM64.failure_recovery_code`: four `_build_failure_recovery`
    /// entries indexed by `exc + 2 * withfloats`.
    failure_recovery_code: [usize; 4],
    /// `setup_once` `self.gcmap_for_finish`.
    pub(crate) gcmap_for_finish: &'static [usize; 2],
    _failure_recovery_buffers: Vec<ArenaExecutableBuffer>,
}

impl Aarch64CpuExt {
    pub(crate) fn new(asm_memory_manager: Arc<AsmMemoryManager>) -> Self {
        Self {
            asm_memory_manager,
            malloc_slowpath_fixed: None,
            _malloc_slowpath_fixed_buffer: None,
            propagate_exception_path: None,
            _propagate_exception_path_buffer: None,
            wb_slowpath: [0; 5],
            _wb_slowpath_buffers: Vec::new(),
            frame_realloc_slowpath: None,
            _frame_realloc_slowpath_buffer: None,
            failure_recovery_code: [0; 4],
            gcmap_for_finish: crate::gcmap::gcmap_for_finish(),
            _failure_recovery_buffers: Vec::new(),
        }
    }

    /// `aarch64/assembler.py setup_once` `_build_failure_recovery`: build
    /// the four `(exc, withfloats)` stubs once per CPU.
    pub(crate) fn ensure_failure_recovery(&mut self) -> [usize; 4] {
        if self.failure_recovery_code[0] != 0 {
            return self.failure_recovery_code;
        }
        let (buffers, addrs) = super::assembler::build_failure_recoveries(&self.asm_memory_manager);
        debug_assert!(
            addrs.iter().all(|&a| a != 0),
            "build_failure_recoveries returned a null entry"
        );
        self._failure_recovery_buffers = buffers;
        self.failure_recovery_code = addrs;
        addrs
    }

    /// `build_frame_realloc_slowpath`, memoised once per CPU.
    pub(crate) fn ensure_frame_realloc_slowpath(&mut self) -> usize {
        if let Some(addr) = self.frame_realloc_slowpath {
            return addr;
        }
        let (buffer, addr) =
            super::assembler::build_frame_realloc_slowpath(&self.asm_memory_manager);
        debug_assert!(
            addr != 0,
            "build_frame_realloc_slowpath returned a null entry"
        );
        self._frame_realloc_slowpath_buffer = Some(buffer);
        self.frame_realloc_slowpath = Some(addr);
        addr
    }

    fn ensure_propagate_exception_path(&mut self, cpu_handle: &CpuDescrHandle) -> usize {
        if let Some(addr) = self.propagate_exception_path {
            return addr;
        }
        let (buffer, addr) =
            super::assembler::build_propagate_exception_path(cpu_handle, &self.asm_memory_manager);
        debug_assert_ne!(addr, 0);
        self._propagate_exception_path_buffer = Some(buffer);
        self.propagate_exception_path = Some(addr);
        addr
    }

    /// `aarch64/assembler.py setup_once` / `_build_malloc_slowpath`: build
    /// once per CPU and reuse for fixed and varsize-frame nursery probes.
    pub(crate) fn ensure_malloc_slowpath_fixed(&mut self, cpu_handle: &CpuDescrHandle) -> usize {
        if let Some(addr) = self.malloc_slowpath_fixed {
            return addr;
        }
        let propagate_path = self.ensure_propagate_exception_path(cpu_handle);
        let (buffer, addr) =
            super::assembler::build_malloc_slowpath_fixed(propagate_path, &self.asm_memory_manager);
        debug_assert_ne!(addr, 0);
        self._malloc_slowpath_fixed_buffer = Some(buffer);
        self.malloc_slowpath_fixed = Some(addr);
        addr
    }

    /// `aarch64/assembler.py setup_once`: `_build_wb_slowpath` for every
    /// `withcards`/`withfloats` pair and the `for_frame` helper. Runs from
    /// `setup_once` and from `set_gc_allocator`, not per compile.
    pub(crate) fn build_wb_slowpaths(&mut self) {
        // `_build_wb_slowpath(False)`, `(True)`, `(False, for_frame=True)`,
        // then the `withfloats=True` pair.
        for (withcards, withfloats, for_frame) in [
            (false, false, false),
            (true, false, false),
            (false, false, true),
            (false, true, false),
            (true, true, false),
        ] {
            let helper_num = if for_frame {
                4
            } else {
                usize::from(withcards) + 2 * usize::from(withfloats)
            };
            // An entry built by an earlier call is kept; one left at 0 (no
            // `withcards` helper for the descr seen then) is built when
            // `set_gc_allocator` installs a collector whose descr has one.
            if self.wb_slowpath[helper_num] != 0 {
                continue;
            }
            let Some((buffer, addr)) = super::assembler::build_wb_slowpath(
                withcards,
                withfloats,
                for_frame,
                &self.asm_memory_manager,
            ) else {
                continue;
            };
            self.wb_slowpath[helper_num] = addr;
            self._wb_slowpath_buffers.push(buffer);
        }
    }

    /// The entries [`Self::build_wb_slowpaths`] built, which every compile
    /// hands to its assembler.
    pub(crate) fn wb_slowpath(&self) -> [usize; 5] {
        self.wb_slowpath
    }

    pub(crate) fn has_propagate_dependent_caches(&self) -> bool {
        self.malloc_slowpath_fixed.is_some() || self.propagate_exception_path.is_some()
    }
}
