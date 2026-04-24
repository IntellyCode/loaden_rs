//! OutputOperation — shared abstraction for operations that produce data.
//!
//! In Python, `OutputOperation` overrides `_run()` to pipe the `_loop()` return
//! value through a processor before writing to `context`.  In Rust we don't
//! replicate the thread lifecycle override; each concrete output operation's
//! `run_loop()` does the work inline.
//!
//! This module documents the convention followed by all concrete output
//! operations:
//!
//! ```text
//! impl Operation for ConcreteOutputOp {
//!     fn run_loop(&mut self) -> bool {
//!         let (cont, payload) = self.poll();
//!         let processed = self.processor.process(payload);
//!         self.context.write(processed);
//!         cont
//!     }
//! }
//! ```
//!
//! The `context` field (an `Arc<Context<T>>`) is exposed so callers can read
//! the latest output value without owning the operation struct.

// Nothing to export — the convention is enforced by impl pattern, not a trait.
// This module exists as a documentation / namespace anchor.
