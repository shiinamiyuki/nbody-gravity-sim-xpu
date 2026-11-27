#![forbid(unsafe_code)]

pub mod export;
pub mod ic;
pub mod octree;
pub mod parallel;
pub mod server;
pub mod sim;
pub mod solver;
pub mod types;

pub use sim::{SimDiagnostics, Simulation};
pub use solver::{BarnesHutSolver, DirectSolver, FmmSolver};
pub use types::{AccuracyMetrics, Body, ForceResult, GravitySolver, Particles, SimParams, Vec3};
