//! `veles-grpc` — [tonic]-based gRPC service for [Veles] code search.
//!
//! Wraps [`veles_core::VelesIndex`] in a small process-local cache of
//! indexes (one per `repo`) and exposes the search surface over gRPC.
//!
//! # RPCs
//!
//! - `Index` — build / refresh an index for a repo path or git URL.
//! - `Search` — hybrid / BM25 / semantic search.
//! - `FindRelated` — semantically similar chunks for a `(file, line)`.
//! - `GetStats` — index size and per-language counts.
//!
//! Every RPC first brings the index of a local repo up to date with the
//! files on disk. The changes stay in memory; `veles update` saves them.
//!
//! The on-the-wire schema lives in `proto/veles.proto`. Generated
//! types are re-exported under [`proto`].
//!
//! # Running the server
//!
//! From code:
//!
//! ```no_run
//! # async fn run() -> anyhow::Result<()> {
//! let model = veles_core::model::load_model(None)?;
//! veles_grpc::serve("[::1]:50051", model).await?;
//! # Ok(())
//! # }
//! ```
//!
//! From the CLI:
//!
//! ```sh
//! veles serve-grpc --addr "[::1]:50051"
//! ```
//!
//! [Veles]: https://github.com/julymetodiev/Veles
//! [tonic]: https://github.com/hyperium/tonic

use std::sync::Arc;

use tonic::{Request, Response, Status};

use veles_core::cache::IndexCache;
use veles_core::types::SearchMode;

// Include the generated protobuf code. The generated client returns
// `tonic::Status` by value, which clippy finds too large; not ours to change.
#[allow(clippy::result_large_err)]
pub mod proto {
    tonic::include_proto!("veles");
}

use proto::veles_service_server::{VelesService, VelesServiceServer};
use proto::*;

// ── gRPC Service Implementation ───────────────────────────────────────────

#[derive(Clone)]
pub struct VelesServiceImpl {
    cache: Arc<IndexCache>,
}

impl VelesServiceImpl {
    pub fn new(model: veles_core::model::Model) -> Self {
        Self {
            cache: Arc::new(IndexCache::new(model)),
        }
    }

    /// Create a tonic Server ready to serve.
    pub fn into_server(self) -> VelesServiceServer<Self> {
        VelesServiceServer::new(self)
    }
}

fn convert_stats(stats: veles_core::types::IndexStats) -> Option<proto::IndexStats> {
    Some(proto::IndexStats {
        indexed_files: stats.indexed_files as i32,
        total_chunks: stats.total_chunks as i32,
        languages: stats
            .languages
            .into_iter()
            .map(|(k, v)| (k, v as i32))
            .collect(),
    })
}

fn convert_result(r: veles_core::types::SearchResult) -> proto::SearchResult {
    proto::SearchResult {
        chunk: Some(proto::Chunk {
            content: r.chunk.content,
            file_path: r.chunk.file_path,
            start_line: r.chunk.start_line as i32,
            end_line: r.chunk.end_line as i32,
            language: r.chunk.language,
        }),
        score: r.score,
        source: r.source.to_string(),
    }
}

#[tonic::async_trait]
impl VelesService for VelesServiceImpl {
    async fn index(
        &self,
        request: Request<IndexRequest>,
    ) -> Result<Response<IndexResponse>, Status> {
        let req = request.into_inner();
        let arc = self
            .cache
            .get_fresh(&req.repo, req.include_text_files)
            .await
            .map_err(|e| Status::internal(e.to_string()))?;
        let index = arc.read().await;
        let stats = index.stats();
        Ok(Response::new(IndexResponse {
            stats: convert_stats(stats),
        }))
    }

    async fn search(
        &self,
        request: Request<SearchRequest>,
    ) -> Result<Response<SearchResponse>, Status> {
        let req = request.into_inner();
        let top_k = if req.top_k > 0 { req.top_k as usize } else { 5 };
        let mode = req.mode.parse::<SearchMode>().unwrap_or(SearchMode::Hybrid);

        let arc = self
            .cache
            .get_fresh(&req.repo, req.include_text_files)
            .await
            .map_err(|e| Status::internal(e.to_string()))?;
        let index = arc.read().await;

        let results = index.search(
            &req.query,
            top_k,
            mode,
            req.alpha,
            if req.filter_languages.is_empty() {
                None
            } else {
                Some(req.filter_languages.as_slice())
            },
            if req.filter_paths.is_empty() {
                None
            } else {
                Some(req.filter_paths.as_slice())
            },
        );

        Ok(Response::new(SearchResponse {
            results: results.into_iter().map(convert_result).collect(),
        }))
    }

    async fn find_related(
        &self,
        request: Request<FindRelatedRequest>,
    ) -> Result<Response<FindRelatedResponse>, Status> {
        let req = request.into_inner();
        let top_k = if req.top_k > 0 { req.top_k as usize } else { 5 };

        let arc = self
            .cache
            .get_fresh(&req.repo, req.include_text_files)
            .await
            .map_err(|e| Status::internal(e.to_string()))?;
        let index = arc.read().await;

        let chunk = index
            .resolve_chunk(&req.file_path, req.line as usize)
            .ok_or_else(|| {
                Status::not_found(format!("No chunk found at {}:{}", req.file_path, req.line))
            })?
            .clone();

        let results = index.find_related(&chunk, top_k, None, None);

        Ok(Response::new(FindRelatedResponse {
            results: results.into_iter().map(convert_result).collect(),
        }))
    }

    async fn get_stats(
        &self,
        request: Request<GetStatsRequest>,
    ) -> Result<Response<GetStatsResponse>, Status> {
        let req = request.into_inner();
        // Peek-only: preserves the previous "Repo not indexed" semantic
        // for clients that explicitly bootstrap via `Index` first.
        if self.cache.peek(&req.repo).is_none() {
            return Err(Status::not_found(format!("Repo not indexed: {}", req.repo)));
        }
        let arc = self
            .cache
            .get_fresh(&req.repo, false)
            .await
            .map_err(|e| Status::internal(e.to_string()))?;
        let index = arc.read().await;

        let stats = index.stats();
        Ok(Response::new(GetStatsResponse {
            stats: convert_stats(stats),
        }))
    }
}

/// Run the gRPC server on the given address.
pub async fn serve(addr: &str, model: veles_core::model::Model) -> anyhow::Result<()> {
    let service = VelesServiceImpl::new(model);
    let addr: std::net::SocketAddr = addr.parse()?;

    println!("Veles gRPC server listening on {addr}");

    tonic::transport::Server::builder()
        .add_service(service.into_server())
        .serve(addr)
        .await?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn every_rpc_sees_edited_files() {
        let model = veles_core::model::load_model(None).unwrap();
        let service = VelesServiceImpl::new(model);
        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path().to_string_lossy().into_owned();
        // Add a file, then wait out the pause after a check that found nothing.
        let add = async |name: &str, text: &str| {
            std::fs::write(dir.path().join(name), text).unwrap();
            tokio::time::sleep(std::time::Duration::from_millis(300)).await;
        };
        let stats = async || {
            let repo = repo.clone();
            let request = Request::new(GetStatsRequest { repo });
            service.get_stats(request).await
        };
        let files = |stats: Option<proto::IndexStats>| stats.unwrap().indexed_files;

        add("a.rs", "fn alpha() {}\n").await;
        let missing = stats().await.unwrap_err();
        assert_eq!(missing.code(), tonic::Code::NotFound);

        let index = async || {
            let request = IndexRequest {
                repo: repo.clone(),
                ..Default::default()
            };
            let response = service.index(Request::new(request)).await.unwrap();
            files(response.into_inner().stats)
        };
        assert_eq!(index().await, 1);
        add("b.rs", "fn beta() {}\n").await;
        assert_eq!(index().await, 2);

        add("c.rs", "fn gamma() {}\n").await;
        assert_eq!(files(stats().await.unwrap().into_inner().stats), 3);

        add("d.rs", "fn delta() {}\n").await;
        let request = SearchRequest {
            repo: repo.clone(),
            query: "delta".into(),
            mode: "bm25".into(),
            ..Default::default()
        };
        let found = service.search(Request::new(request)).await.unwrap();
        let found = found.into_inner().results;
        assert_eq!(found[0].chunk.as_ref().unwrap().file_path, "d.rs");

        add("e.rs", "fn epsilon() {}\n").await;
        let request = FindRelatedRequest {
            repo: repo.clone(),
            file_path: "e.rs".into(),
            line: 1,
            ..Default::default()
        };
        let related = service.find_related(Request::new(request)).await.unwrap();
        assert!(!related.into_inner().results.is_empty());
    }
}
