// src/components.rs
// 职责：定义ECS组件和全局常量。

use bevy_ecs::prelude::Component;

pub const ENTITY_COUNT: usize = 1000000;
pub const SYSTEM_COUNT: usize = 8;
pub const LOOP_COUT: u32 = 1000;

#[derive(Component, Debug, Clone, Copy)]
pub struct Position {
    pub x: f32,
    pub y: f32,
}

#[derive(Component, Debug, Clone, Copy)]
pub struct Velocity {
    pub x: f32,
    pub y: f32,
}