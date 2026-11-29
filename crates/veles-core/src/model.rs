//! Model loading wrapper around model2vec-rs.

use anyhow::Result;
pub use model2vec_rs::model::StaticModel;

/// Default model for code search (English-focused, code-specialised, ~16M params).
pub const DEFAULT_MODEL_NAME: &str = "minishlab/potion-code-16M";

/// Multilingual model — larger but covers Cyrillic, CJK, Greek, Arabic, …
/// Use this for codebases or queries with non-English natural language.
pub const MULTILINGUAL_MODEL_NAME: &str = "minishlab/potion-multilingual-128M";

/// Load a model from a HuggingFace model ID or local path.
pub fn load_model(model_path: Option<&str>) -> Result<StaticModel> {
    let env_model = std::env::var("VELES_MODEL").ok();
    let path = model_path.or(env_model.as_deref()).unwrap_or(DEFAULT_MODEL_NAME);
    let model = StaticModel::from_pretrained(path, None, None, None)?;
    Ok(model)
}

/// Convenience: load the multilingual model.
pub fn load_multilingual_model() -> Result<StaticModel> {
    load_model(Some(MULTILINGUAL_MODEL_NAME))
}

/// The model `load_model(None)` loads: `VELES_MODEL` when set, else the default.
pub fn configured_model_name() -> String {
    std::env::var("VELES_MODEL").unwrap_or_else(|_| DEFAULT_MODEL_NAME.to_string())
}
