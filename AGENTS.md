# Working on Composit

Update the affected PromptC files before editing source or tests.
For a change across the graph, a backend and tests, update all related
prompts first. Describe behavior, shapes, dtype rules and failure cases
with concrete Given/Expect examples. Keep the implementation and
specifications in sync as you validate the change.

- Mirror the complete source path under `specs/` and append `.prompt`.
  Use `Script` for implementations and helpers, `Header` for headers and
  `Test` for tests. Keep compound extensions such as `.jinja.cpp`.
  Include package markers, scripts and the application adapter.
- Keep dependencies and build settings in their existing configuration
  files. Configuration and documentation need no companion prompt.
  Keep optional third-party checkouts out of the source inventory.
- For cross-module behavior, maintain executable examples in
  `contracts/composit.prompt` or `contracts/native.prompt`. Use small
  independent expected values. The adapter must report observations
  from Composit or Mosaic. PromptC compares results and computes timing
  metrics. Never substitute the reference implementation for a backend.
- Follow the [development setup](README.md#promptc-contracts).
  Run `promptc coverage`, the relevant audits and affected pytest cases.
  Report any skipped hardware or platform checks separately. Do not
  weaken thresholds to hide a regression.
