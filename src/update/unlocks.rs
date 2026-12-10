//! Which catalog Cargos an update would let this Island run.
//!
//! When a newer release is announced, the Island asks the Coordinator's public
//! catalog (`GET /api/v1/cargos`) for Cargos that need a runtime this Island
//! does not advertise yet, and names a few in the update notice. Any failure
//! just leaves the line out.

use serde::Deserialize;
use std::time::Duration;

/// The public Coordinator, used when the config names none.
pub const DEFAULT_API_URL: &str = "https://app.archipelag.io";

/// How long the catalog may take before the line is left out.
const FETCH_TIMEOUT: Duration = Duration::from_secs(5);

/// How many Cargos the line names.
const MAX_NAMED: usize = 3;

/// The fields of a catalog entry this needs.
#[derive(Debug, Clone, Deserialize)]
pub struct CatalogCargo {
    pub name: String,
    #[serde(default)]
    pub required_ram_mb: Option<u32>,
    #[serde(default)]
    pub required_runtime: Option<String>,
}

#[derive(Debug, Deserialize)]
struct CatalogResponse {
    cargos: Vec<CatalogCargo>,
}

/// Cargos an update would unlock, smallest RAM requirement first.
///
/// A Cargo counts when its `required_runtime` is a newer version of a runtime
/// this Island already runs (`llmcpp-2611` while it advertises `llmcpp` but not
/// `llmcpp-2611`) and its RAM requirement fits. A runtime this build lacks
/// altogether (another feature or build) is not something an update adds.
pub fn unlocked_cargos(
    cargos: Vec<CatalogCargo>,
    advertised: &[String],
    ram_mb: u32,
) -> Vec<CatalogCargo> {
    let has = |r: &str| advertised.iter().any(|a| a == r);
    let mut unlocked: Vec<CatalogCargo> = cargos
        .into_iter()
        .filter(|c| {
            let Some(runtime) = c.required_runtime.as_deref() else {
                return false;
            };
            // A split model needs the "-split" form of its tag
            // ("llmcpp-split", "llmcpp-2611-split"); an update that adds the
            // llama.cpp generation adds that form too.
            let (base, split) = match runtime.strip_suffix("-split") {
                Some(base) => (base, true),
                None => (runtime, false),
            };
            let family = match base.rsplit_once('-') {
                Some((family, _)) => family,
                None if split => base,
                None => return false,
            };
            !has(runtime) && has(family) && c.required_ram_mb.unwrap_or(0) <= ram_mb
        })
        .collect();
    unlocked.sort_by(|a, b| {
        a.required_ram_mb
            .unwrap_or(0)
            .cmp(&b.required_ram_mb.unwrap_or(0))
            .then_with(|| a.name.cmp(&b.name))
    });
    unlocked
}

/// The sentence for the update notice, or `None` when nothing is unlocked.
pub fn unlocks_line(unlocked: &[CatalogCargo]) -> Option<String> {
    let names: Vec<&str> = unlocked
        .iter()
        .take(MAX_NAMED)
        .map(|c| c.name.as_str())
        .collect();
    let listed = match names.as_slice() {
        [] => return None,
        [one] => one.to_string(),
        [init @ .., last] => format!("{} and {}", init.join(", "), last),
    };
    let line = match unlocked.len() {
        1 => format!("The update also lets this Island run 1 more model: {listed}."),
        n if n <= MAX_NAMED => {
            format!("The update also lets this Island run {n} more models: {listed}.")
        }
        n => format!("The update also lets this Island run {n} more models, including {listed}."),
    };
    Some(line)
}

/// Fetch the catalog and build the line. `None` on any error or timeout.
pub async fn fetch_unlocks_line(
    api_url: &str,
    advertised: &[String],
    ram_mb: u32,
) -> Option<String> {
    let client = reqwest::Client::builder()
        .timeout(FETCH_TIMEOUT)
        .user_agent(concat!("island/", env!("CARGO_PKG_VERSION")))
        .build()
        .ok()?;
    let url = format!("{}/api/v1/cargos", api_url.trim_end_matches('/'));
    let request = async {
        let response = client.get(&url).send().await.ok()?;
        if !response.status().is_success() {
            return None;
        }
        response.json::<CatalogResponse>().await.ok()
    };
    let catalog = tokio::time::timeout(FETCH_TIMEOUT, request).await.ok()??;
    unlocks_line(&unlocked_cargos(catalog.cargos, advertised, ram_mb))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cargo(name: &str, ram: Option<u32>, runtime: Option<&str>) -> CatalogCargo {
        CatalogCargo {
            name: name.to_string(),
            required_ram_mb: ram,
            required_runtime: runtime.map(str::to_string),
        }
    }

    fn advertised() -> Vec<String> {
        ["wasm", "llmcpp", "llmcpp-2604"]
            .iter()
            .map(|s| s.to_string())
            .collect()
    }

    fn names(cargos: &[CatalogCargo]) -> Vec<&str> {
        cargos.iter().map(|c| c.name.as_str()).collect()
    }

    #[test]
    fn picks_newer_runtimes_that_fit_smallest_first() {
        let catalog = vec![
            cargo("Big", Some(64_000), Some("llmcpp-2611")),
            cargo("Qwen3.8-27B", Some(20_000), Some("llmcpp-2611")),
            cargo("Nemotron", Some(8_000), Some("llmcpp-2611")),
            cargo("No RAM given", None, Some("llmcpp-2611")),
            cargo("Gemma 4", Some(8_000), Some("llmcpp-2604")), // runs already
            cargo("Plain", Some(1_000), None),                  // no tag
            cargo("Image", Some(1_000), Some("diffusers")),     // other build
            cargo("Exo", Some(1_000), Some("exo-2611")),        // runtime not in this build
        ];
        let unlocked = unlocked_cargos(catalog, &advertised(), 32_000);
        assert_eq!(
            names(&unlocked),
            ["No RAM given", "Nemotron", "Qwen3.8-27B"]
        );
    }

    #[test]
    fn split_models_count_as_unlocked() {
        // A split Cargo routes on the "-split" form of its runtime tag
        let catalog = vec![
            cargo("Split", Some(8_000), Some("llmcpp-split")),
            cargo("Split 2604", Some(8_000), Some("llmcpp-2604-split")),
            cargo("Split 2611", Some(8_000), Some("llmcpp-2611-split")),
            cargo("Split exo", Some(8_000), Some("exo-2611-split")),
        ];
        let unlocked = unlocked_cargos(catalog.clone(), &advertised(), 32_000);
        assert_eq!(names(&unlocked), ["Split", "Split 2604", "Split 2611"]);

        // An Island that loads split models but not the newer generation
        let split_2604: Vec<String> =
            ["llmcpp", "llmcpp-2604", "llmcpp-split", "llmcpp-2604-split"]
                .iter()
                .map(|s| s.to_string())
                .collect();
        let unlocked = unlocked_cargos(catalog, &split_2604, 32_000);
        assert_eq!(names(&unlocked), ["Split 2611"]);
    }

    #[test]
    fn nothing_without_llmcpp() {
        let catalog = vec![cargo("Nemotron", Some(8_000), Some("llmcpp-2611"))];
        let advertised = vec!["wasm".to_string()];
        assert!(unlocked_cargos(catalog, &advertised, 32_000).is_empty());
    }

    #[test]
    fn line_wording() {
        let c = |n: &str| cargo(n, None, Some("llmcpp-2611"));
        assert_eq!(unlocks_line(&[]), None);
        assert_eq!(
            unlocks_line(&[c("A")]).unwrap(),
            "The update also lets this Island run 1 more model: A."
        );
        assert_eq!(
            unlocks_line(&[c("A"), c("B")]).unwrap(),
            "The update also lets this Island run 2 more models: A and B."
        );
        assert_eq!(
            unlocks_line(&[c("A"), c("B"), c("C"), c("D")]).unwrap(),
            "The update also lets this Island run 4 more models, including A, B and C."
        );
    }

    #[test]
    fn parses_catalog_without_required_runtime() {
        let body = r#"{"cargos":[{"name":"A","slug":"a","required_ram_mb":null,
            "runtime_type":"llmcpp"}],"count":1}"#;
        let parsed: CatalogResponse = serde_json::from_str(body).unwrap();
        assert!(unlocked_cargos(parsed.cargos, &advertised(), 32_000).is_empty());
    }
}
