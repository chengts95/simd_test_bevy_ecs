// src/systems.rs
// 职责：定义所有被测试的系统函数 (计算逻辑)。

use crate::components::{Position, Velocity};
use crate::unsafe_utils::{EvilWorldReference, FUPool, split_ptr_n};
use bevy_ecs::prelude::*;
use std::arch::x86_64::*;

pub struct BevySystemMap {
    pub map: Vec<Box<dyn System<In = (), Out = ()>>>,
    pub init: bool,
}
impl BevySystemMap {
    pub fn new() -> Self {
        Self {
            map: Vec::new(),
            init: false,
        }
    }
    pub fn register_system<S, M>(&mut self, system: S) -> usize
    where
        S: IntoSystem<(), (), M> + 'static,
    {
        self.map.push(Box::new(IntoSystem::into_system(system)));
        self.map.len() - 1
    }
    pub fn initialize_systems(&mut self, w: &mut World) {
        if !self.init {
            for i in &mut self.map {
                i.initialize(w);
            }
            self.init = true;
        }
    }
}
pub struct SchedulerApp {
    pub world: World,
    pub sys_repo: BevySystemMap, // 你的注册表
}
impl SchedulerApp {
    pub fn new() -> Self {
        Self {
            world: World::new(),
            sys_repo: BevySystemMap::new(),
        }
    }

    /// 注册系统并返回 task 节点索引（方便连边）
    pub fn add_system<S, M>(&mut self, sys: S) -> usize
    where
        S: IntoSystem<(), (), M> + 'static,
    {
        let id = self.sys_repo.register_system(sys); // 返回 u32 id
        id
    }

    pub fn finish(&mut self) -> Result<(), &'static str> {
        self.sys_repo.initialize_systems(&mut self.world);

        Ok(())
    }
    /// 初始化 + 一键执行（串行线性）
    #[inline(always)]
    pub fn run_frame(&mut self) {
        let repo = &mut self.sys_repo;
        let world = &mut self.world;
        for i in 0..repo.map.len() {
            let _ = repo.map[i].run((), world);
        }

        world.clear_trackers();
    }
}
// ----- 1. ECS baseline system (for loop) -----
pub fn move_system(mut q: Query<(&mut Position, &Velocity)>) {
    for (mut pos, v) in q.iter_mut() {
        pos.x += v.x;
        pos.y += v.y;
    }
}

/// ----- 2. ECS baseline system (iterator) -----
/// cannot add #[target_feature(enable = "avx2")] to this function 
///because IntoSystem is not implemented for fn item `#[target_features]
/// avx2 can be emitted by default 
pub fn move_system_iter(mut q: Query<(&mut Position, &Velocity)>) {
    q.iter_mut().for_each(|(mut pos, v)| {
        pos.x += v.x;
        pos.y += v.y;
    })
}
#[target_feature(enable = "avx2")]
fn move_execution(positions: &mut [Position], velocities: &[Velocity]) {
    for i in 0..positions.len() {
        positions[i].x += velocities[i].x;
        positions[i].y += velocities[i].y;
    }
}
// ----- 4. Serial Table-based (AVX2) System -----
#[allow(mutable_transmutes)]

pub fn move_system_tabled(world: &mut World, q: &mut QueryState<(&mut Position, &Velocity)>) {
    unsafe {
        let storages = world.storages();
        q.update_archetypes(world);
        let component_id = world.component_id::<Position>().unwrap();
        let component_id2 = world.component_id::<Velocity>().unwrap();
        for table_id in q.matched_tables() {
            let table = storages.tables.get(table_id).unwrap_unchecked();
            let positions = table
                .get_data_slice_for::<Position>(component_id)
                .unwrap_unchecked();
            let velocities = table
                .get_data_slice_for::<Velocity>(component_id2)
                .unwrap_unchecked();

            // Safety: we know &mut Position，so transmute is safe
            let positions = std::mem::transmute::<_, &mut [Position]>(positions);
            let velocities = std::mem::transmute::<_, &[Velocity]>(velocities);
            move_execution(positions, velocities);
        }
    }
}
// ----- 3. AVX2 SIMD Kernel -----
#[target_feature(enable = "avx2")]
pub unsafe fn add_position_velocity_avx2(pos: &mut [Position], vel: &[Velocity]) {
    let n = pos.len();
    let stride = 8; // 8 x f32 per AVX2 register (256 bit)
    let mut i = 0;
    unsafe {
        while i + stride <= n {
            let p_ptr = pos.as_mut_ptr().add(i) as *mut f32;
            let v_ptr = vel.as_ptr().add(i) as *const f32;

            let p_chunk1 = _mm256_loadu_ps(p_ptr);
            let v_chunk1 = _mm256_loadu_ps(v_ptr);
            let p_chunk2 = _mm256_loadu_ps(p_ptr.add(8));
            let v_chunk2 = _mm256_loadu_ps(v_ptr.add(8));
            let sum1 = _mm256_add_ps(p_chunk1, v_chunk1);
            let sum2 = _mm256_add_ps(p_chunk2, v_chunk2);
            _mm256_storeu_ps(p_ptr, sum1);
            _mm256_storeu_ps(p_ptr.add(8), sum2);

            i += stride;
        }
    }
    // Fallback for tail
    for j in i..n {
        pos[j].x += vel[j].x;
        pos[j].y += vel[j].y;
    }
}

// ----- 4. Serial Table-based (AVX2) System -----
#[allow(mutable_transmutes)]
#[inline(always)]
pub fn move_system_avx2(world: &mut World, q: &mut QueryState<(&mut Position, &Velocity)>) {
    unsafe {
        let storages = world.storages();
        q.update_archetypes(world);
        let component_id = world.component_id::<Position>().unwrap();
        let component_id2 = world.component_id::<Velocity>().unwrap();
        for table_id in q.matched_tables() {
            let table = storages.tables.get(table_id).unwrap_unchecked();
            let positions = table
                .get_data_slice_for::<Position>(component_id)
                .unwrap_unchecked();
            let velocities = table
                .get_data_slice_for::<Velocity>(component_id2)
                .unwrap_unchecked();

            // Safety: we know &mut Position，so transmute is safe
            let positions = std::mem::transmute::<_, &mut [Position]>(positions);
            let velocities = std::mem::transmute::<_, &[Velocity]>(velocities);
            add_position_velocity_avx2(positions, velocities);
        }
    }
}

// ----- 5. "Evil" Serial Table-based (AVX2) System -----
#[inline(always)]
pub fn move_system_avx2_evil(
    world: Res<EvilWorldReference>,
    q: &mut QueryState<(&mut Position, &Velocity)>,
) {
    unsafe {
        let world_ref = world.as_mut_unchecked();
        q.update_archetypes(&world_ref);

        let component_id = world_ref.component_id::<Position>().unwrap();
        let component_id2 = world_ref.component_id::<Velocity>().unwrap();
        for table_id in q.matched_tables() {
            let positions = world.get_table_column_mut::<Position>(table_id, component_id);
            let velocities = world.get_table_column::<Velocity>(table_id, component_id2);
            add_position_velocity_avx2(positions, velocities);
        }
    }
}

// ----- 6. Parallel (FUPool) Table-based (AVX2) System -----
#[allow(mutable_transmutes)]
#[inline(always)]
pub fn move_system_avx2_mt(world: &mut World, q: &mut QueryState<(&mut Position, &Velocity)>) {
    unsafe {
        world.resource_scope(|world, mut pool: Mut<'_, FUPool>| {
            let storages = world.storages();
            q.update_archetypes(world);
            let component_id = world.component_id::<Position>().unwrap();
            let component_id2 = world.component_id::<Velocity>().unwrap();

            for table_id in q.matched_tables() {
                let table = storages.tables.get(table_id).unwrap_unchecked();
                let positions = table
                    .get_data_slice_for::<Position>(component_id)
                    .unwrap_unchecked();
                let velocities = table
                    .get_data_slice_for::<Velocity>(component_id2)
                    .unwrap_unchecked();
                let positions = std::mem::transmute::<_, &mut [Position]>(positions);
                let velocities = std::mem::transmute::<_, &mut [Velocity]>(velocities);

                const N_CHUNKS: usize = 8;
                let pos_chunks =
                    split_ptr_n::<_, N_CHUNKS>(positions.as_mut_ptr(), positions.len());
                let vel_chunks =
                    split_ptr_n::<_, N_CHUNKS>(velocities.as_mut_ptr(), velocities.len());

                pool.pool.for_n(N_CHUNKS, move |x| {
                    let pos = &pos_chunks[x.task_index];
                    let vel = &vel_chunks[x.task_index];
                    let pos_slice = pos.as_mut();
                    let vel_slice = vel.as_mut();
                    add_position_velocity_avx2(pos_slice, vel_slice);
                });
            }
        });
    }
}

// ----- 7. Parallel (Bevy Tasks) Table-based (AVX2) System -----
#[allow(mutable_transmutes)]
#[inline(always)]
pub fn move_system_avx2_tasks(world: &mut World, q: &mut QueryState<(&mut Position, &Velocity)>) {
    unsafe {
        let pool = bevy_tasks::ComputeTaskPool::get();
        let storages = world.storages();
        q.update_archetypes(world);
        let component_id = world.component_id::<Position>().unwrap();
        let component_id2 = world.component_id::<Velocity>().unwrap();

        for table_id in q.matched_tables() {
            let table = storages.tables.get(table_id).unwrap_unchecked();
            let positions = table
                .get_data_slice_for::<Position>(component_id)
                .unwrap_unchecked();
            let velocities = table
                .get_data_slice_for::<Velocity>(component_id2)
                .unwrap_unchecked();
            let positions = std::mem::transmute::<_, &mut [Position]>(positions);
            let velocities = std::mem::transmute::<_, &mut [Velocity]>(velocities);

            const N_CHUNKS: usize = 8;
            let pos_chunks = split_ptr_n::<_, N_CHUNKS>(positions.as_mut_ptr(), positions.len());
            let vel_chunks = split_ptr_n::<_, N_CHUNKS>(velocities.as_mut_ptr(), velocities.len());

            pool.scope(|s| {
                for i in 0..N_CHUNKS {
                    let pos = &pos_chunks[i];
                    let vel = &vel_chunks[i];
                    s.spawn(async {
                        let pos_slice = pos.as_mut();
                        let vel_slice = vel.as_mut(); // Safety: 见上
                        add_position_velocity_avx2(pos_slice, vel_slice);
                    });
                }
            });
        }
    }
}
// ----- 7. Parallel (Bevy Tasks Query Iter) System -----
#[allow(mutable_transmutes)]
#[inline(always)]
pub fn move_system_bevy_tasks(mut q:   Query<(&mut Position, &Velocity)>) {
       q.par_iter_mut().for_each(|(mut pos, v)| {
        pos.x += v.x;
        pos.y += v.y;
    })
}
