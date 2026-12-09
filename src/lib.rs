//! A minimal agent runtime after Microsoft FreeHand: one loop, one `bash` tool, and a
//! transcript the model sees in full.

pub mod agent;
pub mod anthropic;
pub mod bash;
pub mod message;
pub mod model;
pub mod tool;

pub use agent::{Agent, AgentConfig, Event, Outcome};
pub use model::Model;
