use std::fmt;

/// `rpython/rlib/rstruct/error.py StructError`.
#[derive(Debug, Clone)]
pub struct StructError {
    pub msg: String,
}

impl StructError {
    pub fn new(msg: impl Into<String>) -> Self {
        Self { msg: msg.into() }
    }
}

impl fmt::Display for StructError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.msg)
    }
}

impl std::error::Error for StructError {}

/// `rpython/rlib/rstruct/error.py StructOverflowError`.
#[derive(Debug, Clone)]
pub struct StructOverflowError(pub StructError);

impl fmt::Display for StructOverflowError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

impl std::error::Error for StructOverflowError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.0)
    }
}
