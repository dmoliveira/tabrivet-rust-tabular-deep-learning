# Shared, copyable command blocks for the localized mdBook guides.
# ANCHOR: check
git clone https://github.com/dmoliveira/tabrivet-rust-tabular-deep-learning.git tabrivet
cd tabrivet
cargo run --locked --release -- check examples/iris/multiclass.toml
# ANCHOR_END: check

# ANCHOR: train
cargo run --locked --release -- train examples/iris/multiclass.toml --run runs/flowers --max-steps 7
cargo run --locked --release -- resume runs/flowers
# ANCHOR_END: train

# ANCHOR: score
cargo run --locked --release -- evaluate runs/flowers/best.safetensors examples/iris/test.csv
cargo run --locked --release -- predict runs/flowers/best.safetensors examples/iris/test.csv -o runs/flowers/predictions.csv
# ANCHOR_END: score

# ANCHOR: books
cargo run --locked --release -- train examples/shelf/recommend.yaml --run runs/books
cargo run --locked --release -- recommend runs/books/best.safetensors examples/shelf/candidates.csv --group reader --item title --top-k 2 -o runs/books/books.csv
cargo run --locked --release -- embed runs/books/best.safetensors examples/shelf/candidates.csv -o runs/books/vectors.csv
# ANCHOR_END: books
