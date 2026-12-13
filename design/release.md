# First public release checklist

This is a local preparation note. Publication requires the owner's decision.

## Repository identity

- Confirm availability of `tabrivet` on GitHub, crates.io and PyPI. Use the
  same spelling in the CLI, project URLs, package metadata and documentation.
- Suggested description — Native Rust CLI for tabular deep learning with
  PyTorch LibTorch. Train, resume and evaluate neural classifiers and
  regressors on CSV data.
- Suggested topics — `rust`, `machine-learning`, `tabular-deep-learning`,
  `pytorch`, `libtorch`, `cli`, `classification`, `regression`,
  `neural-networks`, `checkpointing`, `safetensors` and `apple-silicon`.
- Keep the README focused on supported workflows. Link to the measured tree
  comparisons for people evaluating alternatives. Add topics for Python,
  ranking or cloud training only after those workflows exist.

## Publication gates

1. Decide the project license. Review dependencies, native redistribution,
   dataset attribution, artwork, security contact and contribution terms.
   Review the entire history for private paths and secrets.
2. Verify a fresh clone on each intended platform, document failures and
   check the exact version of the runtime. Enable private reporting.
3. Confirm the public repository path. Set the matching `site-url` in
   `book.toml`. Set the repository homepage and manual link to the verified
   Pages URL. Keep one page per user task with descriptive headings.
4. Build `make docs`. Check the rendered manual on mobile, keyboard
   navigation, search, page titles and internal links. Run the manual
   Pages workflow only after Pages has been configured for GitHub Actions.
5. Check the public manual and its assets from a logged-out session. Only
   then add a live Pages link and a CI badge for actual passing branches.
   Keep package uploads disabled until the packaging review is complete.
