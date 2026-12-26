#![forbid(unused_must_use)]

pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    use super::CRATE_VERSION;

    #[test]
    fn exposes_non_empty_version() {
        assert!(!CRATE_VERSION.is_empty());
    }
}
