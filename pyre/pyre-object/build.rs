//! Owner-crate build script: fnaddr publication fragments when enabled.

#[path = "../../scripts/fnaddr_publication_build.rs"]
mod fnaddr_publication_build;

fn main() {
    fnaddr_publication_build::emit("pyre-object");
}
