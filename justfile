set positional-arguments

poem *args:
    @cargo run --quiet --release -- poem "$@"

verify family *args:
    @cargo run --quiet --release -- verify "$@"

render *args:
    @cargo run --quiet --release -- render "$@"

cache *args:
    @cargo run --quiet --release -- cache "$@"

findings *args:
    @cargo run --quiet --release -- findings "$@"

fmt:
    cargo fmt

check:
    cargo fmt --check
    cargo clippy --all-targets -- -D warnings
    cargo test
    just findings
