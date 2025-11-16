// src/benchmarks.rs
// 职责：定义所有独立的基准测试用例，并注册它们。

use bevy_app::{App, Update};
use bevy_ecs::prelude::*;

use core_affinity::{CoreId, set_for_current};
use fork_union::{Prong, ThreadPool};
use std::time::Instant;

use crate::components::{ENTITY_COUNT, LOOP_COUT, Position, SYSTEM_COUNT, Velocity};
use crate::systems::{
    SchedulerApp, move_system, move_system_avx2, move_system_avx2_evil, move_system_avx2_mt,
    move_system_avx2_tasks, move_system_bevy_tasks, move_system_iter, move_system_tabled,
};
use crate::unsafe_utils::{ChunkPtr, EvilWorldReference, FUPool, split_ptr_n};
/// Macro to handle the repetitive benchmark logic: warmup, timing, and printing.
macro_rules! bench_op {
    // Standard case: Run operation LOOP_COUT times and print average.
    ($op:expr) => {
        // Warmup
        for _ in 0..5 {
            // Use std::hint::black_box to prevent optimizer from removing the operation.
            std::hint::black_box($op);
        }
        // Benchmark
        let t0 = Instant::now();
        for _ in 0..LOOP_COUT {
            std::hint::black_box($op);
        }
        let duration = t0.elapsed() / LOOP_COUT;
        println!("Avg time: {:?}", duration);
    };
    // Once case: Run operation once (for tests like world_parallel).
    (once, $op:expr) => {
        // Warmup
        for _ in 0..5 {
            std::hint::black_box($op);
        }
        // Benchmark
        let t0 = Instant::now();
        std::hint::black_box($op);
        let duration = t0.elapsed();
        println!("Total time: {:?}", duration);
    };
    // Threaded case: Print average time with thread count.
    (threaded, $n:expr, $op:expr) => {
        // Warmup
        for _ in 0..5 {
            std::hint::black_box($op);
        }
        // Benchmark
        let t0 = Instant::now();
        for _ in 0..LOOP_COUT {
            std::hint::black_box($op);
        }
        let duration = t0.elapsed() / LOOP_COUT;
        println!("Avg time ({} threads): {:?}", $n, duration);
    };
}

// ----- Benchmark Harness -----
pub struct Benchmark {
    pub name: &'static str,
    pub test_fn: fn(),
}

pub fn register_benchmarks() -> Vec<Benchmark> {
    vec![
        Benchmark {
            name: "Bevy World serial (query for)",
            test_fn: test_ecs_serial,
        },
        Benchmark {
            name: "Bevy App serial (query iter for each)",
            test_fn: test_ecs_serial_iter,
        },
        Benchmark {
            name: "Bevy World serial (querystate table)",
            test_fn: test_ecs_serial_bevy_table,
        },
        Benchmark {
            name: "Bevy App parallel (query par_iter)",
            test_fn: test_ecs_parallel_iter_scheduler,
        },
        Benchmark {
            name: "Own App serial (scheduler)",
            test_fn: test_ecs_serial_scheduler,
        },
        Benchmark {
            name: "Own App Table serial (AVX2)",
            test_fn: test_ecs_serial_tabled,
        },
        Benchmark {
            name: "ECS Evil Table serial + AVX2",
            test_fn: test_ecs_serial_evil,
        }, 
        Benchmark {
            name: "ECS Table parallel (FUPool) + AVX2",
            test_fn: test_ecs_parallel_scheduler_tabled,
        },
        Benchmark {
            name: "ECS Bevy Task Table parallel + AVX2",
            test_fn: test_ecs_parallel_task_sched_tabled,
        },
        Benchmark {
            name: "BadEvilHack Vec parallel <4 threads>",
            test_fn: test_bad_evil_hack_n_4,
        },
        // Benchmark {
        //     name: "My New Test",
        //     test_fn: test_my_new_function,
        // },
    ]
}

// ----- Helper Function -----

/// Creates a World and populates it with ENTITY_COUNT entities.
fn setup_world() -> World {
    let mut world = World::new();
    world.spawn_batch((0..ENTITY_COUNT).map(|i| {
        (
            Position {
                x: i as f32,
                y: (i * 3) as f32,
            },
            Velocity {
                x: i as f32,
                y: (i * 3) as f32,
            },
        )
    }));
    world
}
/// Sets up a SchedulerApp, spawns entities, and adds a system.
fn setup_bevy_app<S, M>(system: S) -> App
where
    S: IntoSystem<(), (), M> + 'static,
{
    let mut app = App::new();
    app.add_systems(Update, system);
    app.world_mut().spawn_batch((0..ENTITY_COUNT).map(|i| {
        (
            Position {
                x: i as f32,
                y: (i * 3) as f32,
            },
            Velocity {
                x: i as f32,
                y: (i * 3) as f32,
            },
        )
    }));
    app
}
/// Sets up a SchedulerApp, spawns entities, and adds a system.
fn setup_scheduler_app<S, M>(system: S) -> SchedulerApp
where
    S: IntoSystem<(), (), M> + 'static,
{
    let mut app = SchedulerApp::new();
    app.add_system(system);
    app.finish().unwrap();
    app.world.spawn_batch((0..ENTITY_COUNT).map(|i| {
        (
            Position {
                x: i as f32,
                y: (i * 3) as f32,
            },
            Velocity {
                x: i as f32,
                y: (i * 3) as f32,
            },
        )
    }));
    app
}

/// Sets up a SchedulerApp with an FUPool resource, spawns entities, and adds a system.
fn setup_scheduler_app_with_fupool<S, M>(system: S) -> SchedulerApp
where
    S: IntoSystem<(), (), M> + 'static,
{
    let mut app = SchedulerApp::new();
    let mut pool = ThreadPool::try_spawn(8).unwrap();
    pool.for_threads(|x, _| {
        set_for_current(CoreId { id: (2 * x) % 16 });
    });
    app.world.insert_resource(FUPool { pool });
    app.add_system(system);
    app.finish().unwrap();
    app.world.spawn_batch((0..ENTITY_COUNT).map(|i| {
        (
            Position {
                x: i as f32,
                y: (i * 3) as f32,
            },
            Velocity {
                x: i as f32,
                y: (i * 3) as f32,
            },
        )
    }));
    app
}

// ----- Benchmark Functions -----
/// Tests serial execution using the `SchedulerApp` harness with the simple `move_system_iter`.
/// This serves as a baseline for the custom scheduler's overhead.
pub fn test_ecs_serial_scheduler() {
    let mut app = setup_bevy_app(move_system_iter);
    bench_op!(app.update());
}
// ----- Benchmark Functions -----
/// Tests serial execution using the `SchedulerApp` harness with the simple `move_system_iter`.
/// This serves as a baseline for the custom scheduler's overhead.
pub fn test_ecs_parallel_iter_scheduler() {
    let mut app = setup_bevy_app(move_system_bevy_tasks);
    bench_op!(app.update());
}

/// Tests serial execution directly on `World` using a table-based `QueryState`
/// combined with the AVX2-accelerated `move_system_avx2`.
pub fn test_ecs_serial_tabled() {
    let mut world = setup_world();
    let mut q = world.query::<(&mut Position, &Velocity)>();

    // Warmup (manual call)
    for _ in 0..5 {
        move_system_avx2(&mut world, &mut q);
    }

    // Re-acquire query state post-warmup
    let mut q = world.query::<(&mut Position, &Velocity)>();

    // Benchmark
    let t0 = Instant::now();
    for _ in 0..LOOP_COUT {
        move_system_avx2(&mut world, &mut q);
    }
    let duration = t0.elapsed() / LOOP_COUT;
    println!("Avg time: {:?}", duration);
}

/// Tests serial execution using Bevy's built-in `world.run_system_cached`.
/// This serves as the baseline for standard Bevy `for` loop system performance.
pub fn test_ecs_serial() {
    let mut world = setup_world();
    bench_op!(world.run_system_cached(move_system).unwrap());
}
/// Tests serial execution using Bevy's built-in `world.run_system_cached`.
/// This serves as the baseline for unchanged tick Bevy `for` loop system performance.
pub fn test_ecs_serial_bevy_table() {
    let mut world = setup_world();
    bench_op!(world.run_system_cached(move_system_tabled).unwrap());
}

/// Tests serial execution using Bevy's built-in `world.run_system_cached`
/// with the iterator-based `move_system_iter`.
pub fn test_ecs_serial_iter() {
    let mut world = setup_world();
    bench_op!(world.run_system_cached(move_system_iter).unwrap());
}

 

/// Tests parallel execution using the `SchedulerApp` harness with `FUPool`
/// and the AVX2-accelerated `move_system_avx2_mt`.
pub fn test_ecs_parallel_scheduler_tabled() {
    let mut app = setup_scheduler_app_with_fupool(move_system_avx2_mt);
    bench_op!(app.run_frame());
}

/// Tests serial execution using the "Evil" `EvilWorldReference` pattern.
/// This captures the `QueryState` outside the system closure,
/// measuring performance of the `unsafe` world access pattern with AVX2.
pub fn test_ecs_serial_evil() {
    let mut app = SchedulerApp::new();
    let mut q = app.world.query::<(&mut Position, &Velocity)>();
    app.add_system(move |world: Res<EvilWorldReference>| move_system_avx2_evil(world, &mut q));
    app.world
        .insert_resource(EvilWorldReference::from(&app.world));

    app.world.spawn_batch((0..ENTITY_COUNT).map(|i| {
        (
            Position {
                x: i as f32,
                y: (i * 3) as f32,
            },
            Velocity {
                x: i as f32,
                y: (i * 3) as f32,
            },
        )
    }));
    app.finish().unwrap();

    bench_op!(app.run_frame());
}

/// Tests parallel execution using the `SchedulerApp` harness
/// with Bevy's built-in `ComputeTaskPool` (`move_system_avx2_tasks`).
pub fn test_ecs_parallel_task_sched_tabled() {
    let mut app = setup_scheduler_app(move_system_avx2_tasks);
    bench_op!(app.run_frame());
}

/// Tests parallel execution on raw `Vec` data using `fork_union::ThreadPool`
/// with 4 hardcoded threads (`N=4`).
/// This is a "bad" hack because it doesn't use the ECS,
/// serving as a raw performance baseline for parallel iteration over `Vec` chunks.
pub fn test_bad_evil_hack_n_4() {
    const N: usize = 4;
    let mut pool = ThreadPool::try_spawn(N).unwrap();
    pool.for_threads(|x, _| {
        set_for_current(CoreId {
            id: (2 * x) % SYSTEM_COUNT,
        });
    });

    let mut data: Vec<Position> = (0..ENTITY_COUNT)
        .map(|i| Position {
            x: i as f32,
            y: (i * 3) as f32,
        })
        .collect::<Vec<_>>();
    let v: Vec<Velocity> = (0..ENTITY_COUNT)
        .map(|i| Velocity {
            x: i as f32,
            y: (i * 3) as f32,
        })
        .collect::<Vec<_>>();

    unsafe {
        let data_chunks = split_ptr_n::<_, N>(data.as_mut_ptr(), data.len());
        let v_chunks = split_ptr_n::<_, N>(v.as_ptr() as *mut Velocity, v.len());

        let task = |a: Prong| {
            let d = &data_chunks[a.task_index];
            let v = &v_chunks[a.task_index];
            let slice = std::slice::from_raw_parts_mut(d.ptr, d.len);
            let v_slice = std::slice::from_raw_parts(v.ptr as *const Velocity, v.len);

            for (pos, vel) in slice.iter_mut().zip(v_slice) {
                pos.x += vel.x;
                pos.y += vel.y;
            }
        };

        bench_op!(threaded, N, pool.for_n(N, task));
    }
}
