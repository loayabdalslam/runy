pub mod model;
pub mod ops;
pub mod pool;
pub mod racore;
pub mod server;
pub mod speculative;
pub mod tokenizer;
pub mod tools;

pub fn engine_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}
