// src/main.rs
// 程序的入口。
// 职责：设置全局环境（TaskPool, Core Affinity），运行基准测试。

use bevy_app::{App, TaskPoolOptions, TaskPoolPlugin, TaskPoolThreadAssignmentPolicy};
use core_affinity::{CoreId, set_for_current};
use std::sync::{
    Arc,
    atomic::{AtomicU16, Ordering::Relaxed},
};

// 声明新的模块
mod benchmarks;
mod components;
mod systems;
mod unsafe_utils;

// 导入基准测试运行器
use benchmarks::{Benchmark, register_benchmarks};

static GLOBAL: AtomicU16 = AtomicU16::new(0);

fn main() {
    // 1. 设置主线程的核心亲和性
    set_for_current(CoreId { id: 0 });

    // 2. 设置 Bevy Task Pool (用于 test_ecs_parallel_task_sched_tabled)
    // 这部分逻辑与原始代码保持一致
    let mut app = App::new();
    let mut options = TaskPoolOptions::with_num_threads(bevy_tasks::available_parallelism() / 2);
    options.io.min_threads = 0;
    options.async_compute.min_threads = 0;
    options.io.max_threads = 0;
    options.async_compute.max_threads = 0;
    options.compute = TaskPoolThreadAssignmentPolicy {
        min_threads: bevy_tasks::available_parallelism() / 2,
        max_threads: bevy_tasks::available_parallelism() / 2,
        percent: 1.0,
        on_thread_spawn: Some(Arc::new(|| {
            let id = GLOBAL.fetch_add(1, Relaxed);
            // println!("init Bevy Task thread on Core:{}", 2 * id);
            set_for_current(CoreId {
                id: 2 * id as usize,
            });
        })),
        on_thread_destroy: None,
    };

    app.add_plugins(TaskPoolPlugin {
        task_pool_options: options,
    });

    println!(
        "===== Move System Test with {} Entities =====",
        components::ENTITY_COUNT
    );
    println!();

    // 3. 注册并运行所有基准测试
    let benchmarks: Vec<Benchmark> = register_benchmarks();

    for (i, benchmark) in benchmarks.iter().enumerate() {
        println!("===== [{}] {} =====", i + 1, benchmark.name);
        (benchmark.test_fn)(); // 运行测试函数
        println!();
    }
}
