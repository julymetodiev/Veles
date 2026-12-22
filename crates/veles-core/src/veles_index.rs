//! Main `VelesIndex` — the central API for indexing and searching code.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
use rayon::prelude::*;

use crate::chunker;
use crate::index::dense::DenseIndex;
use crate::index::search::{search_bm25, search_hybrid, search_semantic};
use crate::index::sparse::Bm25Index;
use crate::model::{self, Model};
use crate::persist::{self, FileFingerprint, Manifest, UpdateReport};
use crate::symbols::{self, Symbol};
use crate::tokenizer::tokenize_into;
use crate::types::{Chunk, IndexStats, SearchMode, SearchResult};
use crate::walker;

/// Fast local code index with hybrid search.
pub struct VelesIndex {
    model: Model,
    chunks: Vec<Chunk>,
    bm25_index: Bm25Index,
    dense_index: DenseIndex,
    file_mapping: HashMap<String, Vec<usize>>,
    language_mapping: HashMap<String, Vec<usize>>,
    /// Tree-sitter-extracted definitions, one per (file, name).
    /// Empty for files in unsupported languages.
    symbols: Vec<Symbol>,
    /// Per-file fingerprints + model metadata. Populated on `from_path`,
    /// `from_git`, `load`, and `update_from_path`. Used by `save` and
    /// `update_from_path` for incremental rebuilds.
    manifest: Option<Manifest>,
}

impl VelesIndex {
    /// Create a VelesIndex from a directory path.
    ///
    /// Files are chunked, embedded, and indexed for both BM25 and semantic search.
    /// Chunk file paths are stored relative to `path`.
    pub fn from_path(
        path: &Path,
        model: Option<Model>,
        extensions: Option<HashSet<String>>,
        include_text_files: bool,
    ) -> Result<Self> {
        let path = path.canonicalize()?;
        if !path.is_dir() {
            bail!("Path is not a directory: {}", path.display());
        }

        let model = model.map_or_else(|| model::load_model(None), Ok)?;
        let exts = walker::filter_extensions(extensions.as_ref(), include_text_files);
        let (files, chunks, symbols) = collect_chunks_and_symbols(&path, &path, &exts)?;

        if chunks.is_empty() {
            bail!("No supported files found under {}", path.display());
        }

        let (bm25_index, dense_index) = build_indexes(&model, &chunks);
        let (file_mapping, language_mapping) = build_mappings(&chunks);

        let manifest = Some(build_manifest(
            &path,
            model.name(),
            &files,
            &chunks,
            &dense_index,
            include_text_files,
        ));

        Ok(Self {
            model,
            chunks,
            bm25_index,
            dense_index,
            file_mapping,
            language_mapping,
            symbols,
            manifest,
        })
    }

    /// Clone a git repository into a temp directory and index it.
    pub fn from_git(
        url: &str,
        ref_: Option<&str>,
        model: Option<Model>,
        include_text_files: bool,
    ) -> Result<Self> {
        let tmp_dir = tempfile::tempdir()?;
        let tmp_path = tmp_dir.path().to_path_buf();

        // Clone the repository.
        let mut cmd = std::process::Command::new("git");
        cmd.args(["clone", "--depth", "1"]);
        if let Some(ref_val) = ref_ {
            cmd.args(["--branch", ref_val]);
        }
        cmd.args(["--", url]);
        cmd.arg(&tmp_path);
        cmd.stdout(std::process::Stdio::null());
        cmd.stderr(std::process::Stdio::piped());

        let output = cmd.output()?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            bail!("git clone failed for {:?}:\n{}", url, stderr.trim());
        }

        let model = model.map_or_else(|| model::load_model(None), Ok)?;
        let resolved = tmp_path.canonicalize()?;
        let exts = walker::filter_extensions(None, include_text_files);
        let (_, chunks, symbols) = collect_chunks_and_symbols(&resolved, &resolved, &exts)?;

        if chunks.is_empty() {
            bail!("No supported files found in cloned repository");
        }

        let (bm25_index, dense_index) = build_indexes(&model, &chunks);
        let (file_mapping, language_mapping) = build_mappings(&chunks);

        // Manifest is intentionally not populated for git-cloned indexes:
        // the temp directory disappears on drop, so persisting/updating
        // against it would be meaningless.
        Ok(Self {
            model,
            chunks,
            bm25_index,
            dense_index,
            file_mapping,
            language_mapping,
            symbols,
            manifest: None,
        })
    }

    /// Persist the index to `<repo_root>/.veles/`.
    pub fn save(&self, repo_root: &Path) -> Result<()> {
        let manifest = self.manifest.as_ref().ok_or_else(|| {
            anyhow::anyhow!("Index has no manifest — cannot persist (was it built from a git URL?)")
        })?;
        persist::save(
            repo_root,
            manifest,
            &self.chunks,
            &self.bm25_index,
            &self.dense_index,
            &self.symbols,
        )
    }

    /// Load a persisted index from `<repo_root>/.veles/`.
    ///
    /// Fails when the index was built with a model other than `model`: their
    /// vectors are not comparable, so scores would be meaningless.
    pub fn load(repo_root: &Path, model: Model) -> Result<Self> {
        let persisted = persist::load(repo_root)?;
        let built_with = &persisted.manifest.model_name;
        if built_with != model.name() {
            bail!(
                "Index was built with model `{built_with}`, but `{}` is loaded. \
                 Use the same model, or run `veles index --force` to rebuild.",
                model.name()
            );
        }
        let (file_mapping, language_mapping) = build_mappings(&persisted.chunks);
        Ok(Self {
            model,
            chunks: persisted.chunks,
            bm25_index: persisted.bm25,
            dense_index: persisted.dense,
            file_mapping,
            language_mapping,
            symbols: persisted.symbols,
            manifest: Some(persisted.manifest),
        })
    }

    /// Borrow the manifest, if available.
    pub fn manifest(&self) -> Option<&Manifest> {
        self.manifest.as_ref()
    }

    /// All extracted symbols across the index.
    pub fn symbols(&self) -> &[Symbol] {
        &self.symbols
    }

    /// Symbols belonging to a specific file path (matches the path stored in
    /// chunks, i.e. relative to the index root).
    pub fn symbols_for_file(&self, file_path: &str) -> Vec<&Symbol> {
        self.symbols
            .iter()
            .filter(|s| s.file_path == file_path)
            .collect()
    }

    /// Find every symbol with the given exact name (across all files).
    pub fn find_definitions(&self, name: &str) -> Vec<&Symbol> {
        self.symbols.iter().filter(|s| s.name == name).collect()
    }

    /// Incrementally update the index against the current state of `repo_root`.
    ///
    /// Files whose (size, mtime) fingerprint matches the manifest keep their
    /// chunks and embeddings untouched. Modified/added files are re-chunked
    /// and re-embedded. Removed files are dropped. The BM25 and dense indexes
    /// are updated in place.
    pub fn update_from_path(&mut self, repo_root: &Path) -> Result<UpdateReport> {
        let root = repo_root.canonicalize()?;
        if !root.is_dir() {
            bail!("Path is not a directory: {}", root.display());
        }

        let manifest = self.manifest.as_ref().cloned().ok_or_else(|| {
            anyhow::anyhow!("Index has no manifest — call `from_path` or `load` first")
        })?;

        let exts = walker::filter_extensions(None, manifest.include_text_files);

        // Walk the repo and classify every file in one place (§3.3).
        // `classify_disk` lives in `persist` and is shared with the MCP
        // status handler so both sides are guaranteed to agree on what
        // counts as "modified" vs "mtime-only" vs "unchanged".
        let state = persist::classify_disk(&root, &manifest, &exts);

        // Re-derive the per-bucket Vec<String> the rest of this method
        // already works with. Hashes computed during classification are
        // hoisted out so we don't re-read the file when rebuilding the
        // manifest below.
        let mut unchanged: Vec<String> = Vec::new();
        let mut modified: Vec<String> = Vec::new();
        let mut added: Vec<String> = Vec::new();
        let mut computed_hashes: HashMap<String, String> = HashMap::new();
        for (rel, cls) in &state.classification {
            match cls {
                persist::Classification::Unchanged => unchanged.push(rel.clone()),
                persist::Classification::MtimeOnly { hash } => {
                    unchanged.push(rel.clone());
                    computed_hashes.insert(rel.clone(), hash.clone());
                }
                persist::Classification::Modified { hash } => {
                    modified.push(rel.clone());
                    if let Some(h) = hash {
                        computed_hashes.insert(rel.clone(), h.clone());
                    }
                }
                persist::Classification::Added => added.push(rel.clone()),
            }
        }
        let removed = state.removed.clone();
        // Compact alias used below for absolute-path / size / mtime
        // lookups. Built from `state.on_disk` so the rest of the
        // method doesn't have to change.
        let on_disk: HashMap<String, (PathBuf, u64, i64)> = state
            .on_disk
            .iter()
            .map(|(k, e)| (k.clone(), (e.abs_path.clone(), e.size, e.mtime_secs)))
            .collect();

        // Fast path: no chunk-level changes. Two sub-cases:
        //   (a) `(size, mtime)` matched for every file — the manifest is
        //       already accurate; return a true no-op.
        //   (b) some files had mtime drift that we resolved via content_hash —
        //       refresh those entries in the manifest so the next `status` /
        //       `update` doesn't have to re-hash, then signal the caller to
        //       persist (so `veles_version` / `indexed_at` also get bumped).
        if modified.is_empty() && added.is_empty() && removed.is_empty() {
            let mtime_refreshed_files = computed_hashes.len();
            if mtime_refreshed_files == 0 {
                return Ok(UpdateReport {
                    added_files: 0,
                    modified_files: 0,
                    removed_files: 0,
                    mtime_refreshed_files: 0,
                    kept_chunks: self.chunks.len(),
                    new_chunks: 0,
                    total_chunks: self.chunks.len(),
                });
            }

            // Manifest-only refresh: same chunks, same embeddings, fresh
            // metadata. We rebuild from scratch so version / indexed_at pick
            // up the current binary's values via `Manifest::new`.
            let mut new_manifest = Manifest::new(
                &manifest.model_name,
                manifest.embedding_dim,
                manifest.include_text_files,
            );
            new_manifest.total_chunks = manifest.total_chunks;
            for (rel, (abs, size, mtime)) in &on_disk {
                let prev = manifest.files.get(rel);
                let content_hash = computed_hashes
                    .remove(rel)
                    .or_else(|| prev.and_then(|p| p.content_hash.clone()))
                    .or_else(|| persist::content_hash(abs).ok());
                let chunk_count = prev.map(|p| p.chunk_count).unwrap_or(0);
                new_manifest.files.insert(
                    rel.clone(),
                    FileFingerprint {
                        size: *size,
                        mtime_secs: *mtime,
                        chunk_count,
                        content_hash,
                    },
                );
            }
            self.manifest = Some(new_manifest);
            return Ok(UpdateReport {
                added_files: 0,
                modified_files: 0,
                removed_files: 0,
                mtime_refreshed_files,
                kept_chunks: self.chunks.len(),
                new_chunks: 0,
                total_chunks: self.chunks.len(),
            });
        }

        // Build the keep set: indices of chunks belonging to unchanged files.
        // Guaranteed sorted ascending because we iterate `self.chunks` in
        // order — `DenseIndex::compact_and_extend` relies on this.
        let unchanged_set: HashSet<&str> = unchanged.iter().map(|s| s.as_str()).collect();
        let mut keep_indices: Vec<usize> = Vec::new();
        for (i, chunk) in self.chunks.iter().enumerate() {
            if unchanged_set.contains(chunk.file_path.as_str()) {
                keep_indices.push(i);
            }
        }

        // Chunk + extract symbols for modified + added files. We pair both
        // in one pass to amortise the file read.
        let mut to_chunk: Vec<String> = Vec::with_capacity(modified.len() + added.len());
        to_chunk.extend(modified.iter().cloned());
        to_chunk.extend(added.iter().cloned());

        let new_pairs: Vec<(Vec<Chunk>, Vec<Symbol>)> = to_chunk
            .par_iter()
            .map(|rel| {
                let abs = match on_disk.get(rel) {
                    Some((abs, _, _)) => abs.clone(),
                    None => return (Vec::new(), Vec::new()),
                };
                let language = walker::language_for_path(&abs).map(|s| s.to_string());
                let content = match std::fs::read_to_string(&abs) {
                    Ok(c) => c,
                    Err(_) => return (Vec::new(), Vec::new()),
                };
                let chunks = chunker::chunk_source(&content, rel, language.as_deref());
                let syms = match language.as_deref() {
                    Some(lang) if symbols::supports(lang) => {
                        symbols::extract_symbols(&content, rel, lang)
                    }
                    _ => Vec::new(),
                };
                (chunks, syms)
            })
            .collect();

        let mut new_chunks: Vec<Chunk> = Vec::new();
        let mut new_symbols: Vec<Symbol> = Vec::new();
        for (cs, ss) in new_pairs {
            new_chunks.extend(cs);
            new_symbols.extend(ss);
        }

        // Embed only the new chunks (the expensive step we save).
        let new_texts: Vec<String> = new_chunks.iter().map(|c| c.content.clone()).collect();
        let new_embeddings = if new_texts.is_empty() {
            Vec::new()
        } else {
            self.model.encode(&new_texts)
        };

        // Compact the existing dense matrix in place (§2.3): shift kept
        // rows to the front in `keep_indices` order, truncate to that
        // length, then append the freshly-embedded rows and L2-normalise
        // only those. Replaces the previous extract→Vec<Vec>→DenseIndex::new
        // round-trip (two full-corpus allocs + two copies).
        self.dense_index
            .compact_and_extend(&keep_indices, new_embeddings);

        // Same in-place compaction for chunks: drop entries whose
        // file_path is no longer in `unchanged_set`. `Vec::retain` does
        // this without cloning the kept items.
        self.chunks
            .retain(|c| unchanged_set.contains(c.file_path.as_str()));
        let new_chunks_count = new_chunks.len();
        self.chunks.extend(new_chunks);

        self.symbols
            .retain(|s| unchanged_set.contains(s.file_path.as_str()));
        self.symbols.extend(new_symbols);

        // Update BM25 in place too: rebuilding it takes seconds on large
        // repos. The mappings are cheap to rebuild.
        self.bm25_index.compact_and_extend(
            &keep_indices,
            &tokenize_chunks(&self.chunks[keep_indices.len()..]),
        );
        let (file_mapping, language_mapping) = build_mappings(&self.chunks);

        // Build a fresh manifest.
        let mut new_manifest = Manifest::new(
            &manifest.model_name,
            self.dense_index.dim(),
            manifest.include_text_files,
        );
        new_manifest.embedding_dim = self.dense_index.dim();
        new_manifest.total_chunks = self.chunks.len();

        // Per-file chunk counts for the new state.
        let mut chunk_counts: HashMap<&str, usize> = HashMap::new();
        for c in &self.chunks {
            *chunk_counts.entry(c.file_path.as_str()).or_default() += 1;
        }
        for (rel, (abs, size, mtime)) in &on_disk {
            // Resolve a content hash for this file:
            //  - prefer the value we already computed during classification;
            //  - else, for unchanged files, carry over the previous hash if
            //    it was already populated (avoids wasted work);
            //  - else, hash now (modified / added files, or unchanged files
            //    whose previous manifest predates content-hash support).
            let content_hash = if let Some(h) = computed_hashes.remove(rel) {
                Some(h)
            } else if unchanged_set.contains(rel.as_str()) {
                manifest
                    .files
                    .get(rel)
                    .and_then(|p| p.content_hash.clone())
                    .or_else(|| persist::content_hash(abs).ok())
            } else {
                persist::content_hash(abs).ok()
            };

            new_manifest.files.insert(
                rel.clone(),
                FileFingerprint {
                    size: *size,
                    mtime_secs: *mtime,
                    chunk_count: chunk_counts.get(rel.as_str()).copied().unwrap_or(0),
                    content_hash,
                },
            );
        }

        // `mtime_refreshed_files` is only meaningful on the manifest-only
        // refresh fast path; here the manifest is rebuilt from scratch, so
        // any mtime drift on unchanged files is already absorbed into the
        // new fingerprints.
        let report = UpdateReport {
            added_files: added.len(),
            modified_files: modified.len(),
            removed_files: removed.len(),
            mtime_refreshed_files: 0,
            kept_chunks: keep_indices.len(),
            new_chunks: new_chunks_count,
            total_chunks: self.chunks.len(),
        };

        self.file_mapping = file_mapping;
        self.language_mapping = language_mapping;
        self.manifest = Some(new_manifest);

        Ok(report)
    }

    /// Search the index and return the top-k most relevant chunks.
    pub fn search(
        &self,
        query: &str,
        top_k: usize,
        mode: SearchMode,
        alpha: Option<f64>,
        filter_languages: Option<&[String]>,
        filter_paths: Option<&[String]>,
    ) -> Vec<SearchResult> {
        if self.chunks.is_empty() || query.trim().is_empty() {
            return Vec::new();
        }

        let selector = self.get_selector_vector(filter_languages, filter_paths);

        match mode {
            SearchMode::Bm25 => search_bm25(
                query,
                &self.bm25_index,
                &self.chunks,
                top_k,
                selector.as_deref(),
            ),
            SearchMode::Semantic => search_semantic(
                query,
                &self.model,
                &self.dense_index,
                &self.chunks,
                top_k,
                selector.as_deref(),
            ),
            SearchMode::Hybrid => search_hybrid(
                query,
                &self.model,
                &self.dense_index,
                &self.bm25_index,
                &self.chunks,
                top_k,
                alpha,
                selector.as_deref(),
            ),
        }
    }

    /// Return chunks semantically similar to the given chunk.
    ///
    /// When neither `filter_languages` nor `filter_paths` is supplied, the
    /// search is restricted to chunks in the same language as `source` —
    /// the historical default ("show me semantically similar Rust code
    /// given a Rust starting point"). Pass an explicit empty slice
    /// (`Some(&[])`) on either filter to opt out of that default.
    pub fn find_related(
        &self,
        source: &Chunk,
        top_k: usize,
        filter_languages: Option<&[String]>,
        filter_paths: Option<&[String]>,
    ) -> Vec<SearchResult> {
        let selector: Option<Vec<usize>> = if filter_languages.is_none() && filter_paths.is_none() {
            source
                .language
                .as_ref()
                .and_then(|lang| self.language_mapping.get(lang))
                .cloned()
        } else {
            self.get_selector_vector(filter_languages, filter_paths)
        };

        let results = search_semantic(
            &source.content,
            &self.model,
            &self.dense_index,
            &self.chunks,
            top_k + 1,
            selector.as_deref(),
        );

        results
            .into_iter()
            .filter(|r| r.chunk != *source)
            .take(top_k)
            .collect()
    }

    /// Return statistics about the index.
    pub fn stats(&self) -> IndexStats {
        let mut language_counts: HashMap<String, usize> = HashMap::new();
        for chunk in &self.chunks {
            if let Some(ref lang) = chunk.language {
                *language_counts.entry(lang.clone()).or_default() += 1;
            }
        }
        IndexStats {
            indexed_files: self.file_mapping.len(),
            total_chunks: self.chunks.len(),
            languages: language_counts,
        }
    }

    /// Access the chunks in this index.
    pub fn chunks(&self) -> &[Chunk] {
        &self.chunks
    }

    /// Access the model used by this index.
    pub fn model(&self) -> &Model {
        &self.model
    }

    /// Resolve a file path and line number to the containing chunk.
    ///
    /// Uses the pre-built `file_mapping` to scan only the chunks of the
    /// target file rather than the whole corpus (§5.2 of the perf plan).
    /// On a 200K-chunk repo with 5K files this turns an O(N) scan into
    /// roughly O(chunks_per_file) — typically a handful.
    pub fn resolve_chunk(&self, file_path: &str, line: usize) -> Option<&Chunk> {
        let indices = self.file_mapping.get(file_path)?;
        let mut fallback = None;
        for &i in indices {
            let chunk = &self.chunks[i];
            if chunk.start_line <= line && line <= chunk.end_line {
                // The overlap window means a line on the boundary is in
                // two chunks; prefer the one where the line is strictly
                // inside (not the trailing edge).
                if line < chunk.end_line {
                    return Some(chunk);
                }
                if fallback.is_none() {
                    fallback = Some(chunk);
                }
            }
        }
        fallback
    }

    fn get_selector_vector(
        &self,
        filter_languages: Option<&[String]>,
        filter_paths: Option<&[String]>,
    ) -> Option<Vec<usize>> {
        let mut selector = Vec::new();
        if let Some(languages) = filter_languages {
            for lang in languages {
                if let Some(indices) = self.language_mapping.get(lang) {
                    selector.extend(indices);
                }
            }
        }
        if let Some(paths) = filter_paths {
            for path in paths {
                if let Some(indices) = self.file_mapping.get(path) {
                    selector.extend(indices);
                }
            }
        }
        if selector.is_empty() {
            return None;
        }
        selector.sort();
        selector.dedup();
        Some(selector)
    }
}

/// Collect chunks **and tree-sitter symbols** for every file under `root`,
/// storing paths relative to `display_root`. Also returns the files walked.
///
/// File reading, language inference, chunking, and symbol extraction run in
/// parallel across files. Each file is read exactly once.
fn collect_chunks_and_symbols(
    root: &Path,
    display_root: &Path,
    extensions: &HashSet<String>,
) -> Result<(Vec<PathBuf>, Vec<Chunk>, Vec<Symbol>)> {
    let files: Vec<PathBuf> = walker::walk_files(root, extensions).collect();

    let per_file: Vec<(Vec<Chunk>, Vec<Symbol>)> = files
        .par_iter()
        .map(|file_path| {
            let language = walker::language_for_path(file_path).map(|s| s.to_string());
            let content = match std::fs::read_to_string(file_path) {
                Ok(c) => c,
                Err(_) => return (Vec::new(), Vec::new()),
            };
            let chunk_path = file_path.strip_prefix(display_root).unwrap_or(file_path);
            let chunk_path_str = chunk_path.to_string_lossy().into_owned();

            let chunks = chunker::chunk_source(&content, &chunk_path_str, language.as_deref());
            let syms = match language.as_deref() {
                Some(lang) if symbols::supports(lang) => {
                    symbols::extract_symbols(&content, &chunk_path_str, lang)
                }
                _ => Vec::new(),
            };
            (chunks, syms)
        })
        .collect();

    let mut chunks = Vec::new();
    let mut symbols = Vec::new();
    for (cs, ss) in per_file {
        chunks.extend(cs);
        symbols.extend(ss);
    }
    Ok((files, chunks, symbols))
}

/// Build BM25 and dense indexes from chunks.
fn build_indexes(model: &Model, chunks: &[Chunk]) -> (Bm25Index, DenseIndex) {
    let bm25_index = Bm25Index::new(&tokenize_chunks(chunks));

    // Build dense index. Embedding is single-call (`model.encode` batches
    // internally on a thread pool), so we feed it `&str` to avoid cloning.
    let texts: Vec<String> = chunks.iter().map(|c| c.content.clone()).collect();
    let embeddings = model.encode(&texts);
    let dense_index = DenseIndex::new(embeddings);

    (bm25_index, dense_index)
}

/// Tokenize chunks for BM25, with the tokens of their path added.
///
/// Path tokens are computed **once per distinct file** and reused for
/// every chunk of that file (§2.4 of the perf plan). A file with 50
/// chunks used to pay 50× the path-split work — now it's a single
/// tokenisation plus an extend per chunk.
fn tokenize_chunks(chunks: &[Chunk]) -> Vec<Vec<String>> {
    // Pre-compute path tokens per unique file path. Small map relative
    // to chunk count (typically file_count ≈ chunks / 5). Done serially
    // — the work is microseconds per file even on huge repos.
    let mut path_tokens_by_file: HashMap<&str, Vec<String>> = HashMap::new();
    for chunk in chunks {
        path_tokens_by_file
            .entry(chunk.file_path.as_str())
            .or_insert_with(|| {
                let mut tokens = Vec::new();
                append_path_tokens(&chunk.file_path, &mut tokens);
                tokens
            });
    }

    chunks
        .par_iter()
        .map(|chunk| {
            let path_tokens = path_tokens_by_file
                .get(chunk.file_path.as_str())
                .expect("path tokens pre-computed for every chunk's file_path");
            let mut tokens: Vec<String> = Vec::with_capacity(64 + path_tokens.len());
            tokenize_into(&chunk.content, &mut tokens);
            tokens.extend(path_tokens.iter().cloned());
            tokens
        })
        .collect()
}

/// Build a fresh `Manifest` describing a freshly-built index over `repo_root`.
fn build_manifest(
    repo_root: &Path,
    model_name: &str,
    files: &[PathBuf],
    chunks: &[Chunk],
    dense: &DenseIndex,
    include_text_files: bool,
) -> Manifest {
    let mut manifest = Manifest::new(model_name, dense.dim(), include_text_files);
    manifest.total_chunks = chunks.len();

    // Aggregate chunk counts per file.
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for c in chunks {
        *counts.entry(c.file_path.as_str()).or_default() += 1;
    }

    // Files without chunks (empty ones) belong here too, otherwise the next
    // update takes them for new files.
    for abs in files {
        let rel = abs.strip_prefix(repo_root).unwrap_or(abs).to_string_lossy();
        let count = counts.get(rel.as_ref()).copied().unwrap_or(0);
        if let Ok(fp) = FileFingerprint::from_path(abs, count) {
            manifest.files.insert(rel.into_owned(), fp);
        }
    }

    manifest
}

/// Append file path component tokens to a tokenized BM25 document.
///
/// Equivalent to the previous `enrich_for_bm25` but without re-tokenising the
/// chunk content: stems are duplicated (matches the original "stem stem"
/// emphasis) and we take the last three directory parts.
fn append_path_tokens(file_path: &str, tokens: &mut Vec<String>) {
    let path = Path::new(file_path);
    if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
        // Run tokeniser over the stem so split-identifier sub-tokens are added.
        let mut stem_tokens: Vec<String> = Vec::new();
        tokenize_into(stem, &mut stem_tokens);
        // Emphasise: include twice to match prior weighting.
        tokens.extend(stem_tokens.iter().cloned());
        tokens.extend(stem_tokens);
    }
    if let Some(parent) = path.parent().and_then(|p| p.to_str()) {
        let mut count = 0;
        for part in parent.rsplit('/').filter(|p| !p.is_empty() && *p != ".") {
            tokenize_into(part, tokens);
            count += 1;
            if count >= 3 {
                break;
            }
        }
    }
}

/// Build (file → chunk indices) and (language → chunk indices) mappings.
fn build_mappings(chunks: &[Chunk]) -> (HashMap<String, Vec<usize>>, HashMap<String, Vec<usize>>) {
    let mut file_mapping: HashMap<String, Vec<usize>> = HashMap::new();
    let mut language_mapping: HashMap<String, Vec<usize>> = HashMap::new();

    for (i, chunk) in chunks.iter().enumerate() {
        file_mapping
            .entry(chunk.file_path.clone())
            .or_default()
            .push(i);
        if let Some(ref lang) = chunk.language {
            language_mapping.entry(lang.clone()).or_default().push(i);
        }
    }

    (file_mapping, language_mapping)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn update_gives_the_same_results_as_a_fresh_index() {
        let dir = tempfile::tempdir().unwrap();
        let write = |name: &str, text: &str| std::fs::write(dir.path().join(name), text).unwrap();
        write("a.rs", "fn alpha() { shared(); }\n");
        // Longer than d.rs: equal scores are ranked by chunk order, which
        // differs after an update.
        write("b.rs", "fn beta() { shared(); one(); two(); three(); }\n");
        write("c.rs", "fn gamma() {}\n");
        let model = model::load_model(None).unwrap();
        let build = || VelesIndex::from_path(dir.path(), Some(model.clone()), None, false).unwrap();
        let mut updated = build();

        write("a.rs", "fn alpha_renamed() { shared(); other_call(); }\n");
        write("d.rs", "fn delta() { shared(); }\n");
        std::fs::remove_file(dir.path().join("c.rs")).unwrap();
        updated.update_from_path(dir.path()).unwrap();
        let fresh = build();

        let symbols = |index: &VelesIndex| {
            let mut names: Vec<_> = index.symbols().iter().map(|s| s.name.clone()).collect();
            names.sort();
            names
        };
        assert_eq!(symbols(&updated), ["alpha_renamed", "beta", "delta"]);
        assert_eq!(symbols(&updated), symbols(&fresh));
        for mode in [SearchMode::Bm25, SearchMode::Semantic, SearchMode::Hybrid] {
            for query in ["shared", "alpha", "gamma", "other_call", "delta"] {
                let search = |index: &VelesIndex| {
                    let mut hits: Vec<_> = index
                        .search(query, 10, mode, None, None, None)
                        .into_iter()
                        .map(|r| (r.chunk.file_path, format!("{:.6}", r.score)))
                        .collect();
                    hits.sort();
                    hits
                };
                assert_eq!(search(&updated), search(&fresh), "{query} {mode:?}");
            }
        }
    }

    #[test]
    fn manifest_names_the_model_and_load_rejects_another() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.rs"), "fn hello() {}\n").unwrap();
        let loaded = model::load_model(None).unwrap();
        let custom = Model::new((*loaded).clone(), "custom/model");

        let index = VelesIndex::from_path(dir.path(), Some(custom.clone()), None, false).unwrap();
        assert_eq!(index.manifest().unwrap().model_name, "custom/model");
        index.save(dir.path()).unwrap();

        assert!(VelesIndex::load(dir.path(), custom).is_ok());
        let other = Model::new((*loaded).clone(), "other/model");
        let err = VelesIndex::load(dir.path(), other).err().unwrap();
        assert!(err.to_string().contains("custom/model"), "{err}");
    }
}
