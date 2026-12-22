# Changelog

## Unreleased

### Fixed

- The gRPC server picks up edited, added and removed files by itself, as the MCP server does. Before, it kept answering from the index it had loaded until it was restarted.

## 0.7.2

Existing 0.7.1 indexes keep working.

### Changed

- Updating an index after an edit no longer rebuilds the keyword index from scratch, so the first search after an edit is much faster on large repos.

### Fixed

- `node_modules`, `__pycache__` and Python virtual environments are no longer indexed when `.gitignore` doesn't list them. The next `update` removes them from existing indexes.

## 0.7.1

The first release after 0.6.0; 0.7.0 was tagged but never published.

**Upgrade note:** indexes built by earlier versions can't be used any more. Rebuild each one with `veles index . --force`, or call the MCP `update` tool.

### Fixed

- Semantic search returned mostly unrelated results with the default model. The token mapping of `potion-code-16M` was misread by model2vec-rs 0.1; version 0.5 reads it correctly. Hybrid search, the default mode, uses the same embeddings. (#18)
- An interrupted save, or two at the same time, could leave a broken index. Saves now write a new generation and switch to it when it is complete. The previous one is kept, so `.veles/` can take up to twice the space. (based on #16)
- An index is no longer searched or updated with a different model than the one that built it. `--multilingual` indexes now record the right model name.

### Added

- `.velesignore` files, in gitignore syntax, keep paths out of the index on top of `.gitignore`. (#17)
- MCP tools see edited, added and deleted files without a call to `update`. `update` still writes the changes to disk.
- `VELES_MODEL` sets the default model, also for `serve-mcp` and `serve-grpc`. (#20)
- `--include-text-files` also indexes `.txt`, `.text`, `.markdown`, `.rst`, `.jsonl` and `.ndjson`. (#16)
- `status` reports an index in an incompatible format and how to rebuild it.

### Changed for library users

- `veles_core::model::load_model` returns `Model`, which wraps `StaticModel` and knows its name. `VelesIndex`, `IndexCache`, `McpServer` and the gRPC server take `Model` instead of `StaticModel`.
- The files of an index are in `.veles/generations/<n>/`; use `persist::active_index_dir` to find them.

Thanks to @antonio-amore-akiki and @kundeng for their contributions.
