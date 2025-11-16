// src/utils.rs
// 职责：存放所有 "Evil" (unsafe) 辅助代码，用于指针操作和线程池。

use bevy_ecs::{
    component::ComponentId,
    prelude::*,
    storage::{Table, TableId},
};
use fork_union::ThreadPool;
use std::mem::{MaybeUninit, transmute_copy};

 
#[derive(Resource)]
pub struct EvilWorldReference {
    world: *mut World,
}

impl From<&World> for EvilWorldReference {
    fn from(value: &World) -> Self {
        Self {
            world: value as *const World as *mut World,
        }
    }
}

impl EvilWorldReference {
    #[inline(always)]
    pub unsafe fn as_mut_unchecked(&self) -> &mut World {
        unsafe { self.world.as_mut().unwrap_unchecked() }
    }

    #[inline(always)]
    pub unsafe fn get_table(&self, table_id: TableId) -> Option<&Table> {
        unsafe { self.as_mut_unchecked().storages().tables.get(table_id) }
    }

    #[inline(always)]
    #[allow(mutable_transmutes)]
    pub unsafe fn get_table_column_mut<T>(
        &self,
        table_id: TableId,
        component_id: ComponentId,
    ) -> &mut [T] {
        unsafe {
            let slice = self
                .get_table(table_id)
                .unwrap_unchecked()
                .get_data_slice_for::<T>(component_id)
                .unwrap_unchecked();
            std::mem::transmute::<_, &mut [T]>(slice)
        }
    }

    #[inline(always)]
    pub unsafe fn get_table_column<T>(&self, table_id: TableId, component_id: ComponentId) -> &[T] {
        unsafe {
            let slice = self
                .get_table(table_id)
                .unwrap_unchecked()
                .get_data_slice_for::<T>(component_id)
                .unwrap_unchecked();
            std::mem::transmute::<_, &[T]>(slice)
        }
    }
}

unsafe impl Send for EvilWorldReference {}
unsafe impl Sync for EvilWorldReference {}

// ----- FUPool (fork_union ThreadPool wrapper) -----
#[derive(Resource)]
pub struct FUPool {
    pub pool: ThreadPool,
}

// ----- ChunkPtr (unsafe pointer slice) -----
#[derive(Copy, Clone)]
pub struct ChunkPtr<T> {
    pub ptr: *mut T,
    pub len: usize,
}

impl<T> ChunkPtr<T> {
    #[inline(always)]
    pub unsafe fn as_mut(&self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
    
    #[inline(always)]
    pub unsafe fn offset(&self, offset: isize) -> *mut T {
        unsafe { self.ptr.offset(offset) }
    }
}
unsafe impl<T> Send for ChunkPtr<T> {}
unsafe impl<T> Sync for ChunkPtr<T> {}

// ----- Pointer Splitting Logic -----
// 支持定长 N，自动 remainder 分配
pub unsafe fn split_ptr_n<T, const N: usize>(ptr: *mut T, len: usize) -> [ChunkPtr<T>; N] {
    let base = len / N;
    let rem = len % N;
    // 用 MaybeUninit 安全初始化数组
    unsafe {
        let mut out: [MaybeUninit<ChunkPtr<T>>; N] = MaybeUninit::uninit().assume_init();
        let mut offset = 0usize;
        for i in 0..N {
            let chunk_len = base + if i < rem { 1 } else { 0 };
            let chunk_ptr = if chunk_len > 0 { ptr.add(offset) } else { ptr };
            out[i] = MaybeUninit::new(ChunkPtr {
                ptr: chunk_ptr,
                len: chunk_len,
            });
            offset += chunk_len;
        }
        // 转换为已初始化数组
        transmute_copy::<_, [ChunkPtr<T>; N]>(&out)
    }
}