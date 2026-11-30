pub mod model;
pub mod ops;
pub mod pool;
pub mod server;
pub mod speculative;
pub mod tokenizer;
pub mod tools;

pub fn engine_version() -> &'static str {
    "0.4.0"
}
