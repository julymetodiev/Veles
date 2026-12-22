//! Model loading wrapper around model2vec-rs.

use std::ops::Deref;
use std::path::Path;
use std::sync::Mutex;

use anyhow::{Context, Result};
pub use model2vec_rs::model::StaticModel;

/// Default model for code search (English-focused, code-specialised, ~16M params).
pub const DEFAULT_MODEL_NAME: &str = "minishlab/potion-code-16M";

/// Multilingual model — larger but covers Cyrillic, CJK, Greek, Arabic, …
/// Use this for codebases or queries with non-English natural language.
pub const MULTILINGUAL_MODEL_NAME: &str = "minishlab/potion-multilingual-128M";

/// Environment variable naming the model `load_model(None)` loads.
pub const MODEL_ENV: &str = "VELES_MODEL";

/// A loaded model together with the name it was loaded by.
///
/// The name goes into the index manifest, so that an index is only ever
/// searched and updated with the model that built it.
#[derive(Clone)]
pub struct Model {
    inner: StaticModel,
    name: String,
}

impl Model {
    /// Wrap an already loaded model. `name` identifies it in the manifest.
    pub fn new(inner: StaticModel, name: impl Into<String>) -> Self {
        Self {
            inner,
            name: name.into(),
        }
    }

    /// HuggingFace model ID, or absolute path of a local model.
    pub fn name(&self) -> &str {
        &self.name
    }
}

impl Deref for Model {
    type Target = StaticModel;

    fn deref(&self) -> &StaticModel {
        &self.inner
    }
}

/// Load a model from a HuggingFace model ID or local path.
///
/// `None` loads the model named by `VELES_MODEL`, or the default one when
/// that is unset or empty.
pub fn load_model(model_path: Option<&str>) -> Result<Model> {
    let env_model = std::env::var(MODEL_ENV).ok();
    let path = pick_model(model_path, env_model.as_deref());
    // One at a time: when a model isn't downloaded yet, hf-hub fails every
    // parallel load that can't get its download lock within a few seconds.
    static LOADING: Mutex<()> = Mutex::new(());
    let _loading = LOADING.lock().unwrap_or_else(|e| e.into_inner());
    let inner = StaticModel::from_pretrained(path, None, None, None)
        .with_context(|| format!("failed to load model `{path}`"))?;
    // A local model has to keep its name whatever directory veles runs from.
    let name = Path::new(path)
        .canonicalize()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|_| path.to_string());
    Ok(Model::new(inner, name))
}

/// Convenience: load the multilingual model.
pub fn load_multilingual_model() -> Result<Model> {
    load_model(Some(MULTILINGUAL_MODEL_NAME))
}

fn pick_model<'a>(explicit: Option<&'a str>, env: Option<&'a str>) -> &'a str {
    explicit
        .or(env.filter(|name| !name.trim().is_empty()))
        .unwrap_or(DEFAULT_MODEL_NAME)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_model_wins_then_env_then_default() {
        assert_eq!(pick_model(Some("a"), Some("b")), "a");
        assert_eq!(pick_model(None, Some("b")), "b");
        assert_eq!(pick_model(None, Some("")), DEFAULT_MODEL_NAME);
        assert_eq!(pick_model(None, None), DEFAULT_MODEL_NAME);
    }
}
