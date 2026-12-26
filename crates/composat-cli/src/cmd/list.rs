use std::path::PathBuf;

use clap::Args;
use composat::{BandKey, RecipeRegistry, SensorKind};

use super::CliResult;

#[derive(Args)]
pub struct ListCompositesArgs {
    /// Sensor family whose built-in composites should be listed (ahi, abi, fci, agri).
    #[arg(long, default_value = "ahi")]
    pub sensor: SensorKind,
    /// Optional external TOML/YAML recipe override file.
    #[arg(long)]
    pub recipe: Option<PathBuf>,
}

#[derive(Args)]
pub struct ListEnhancementsArgs {
    /// Optional external TOML/YAML recipe file defining additional enhancements.
    #[arg(long)]
    pub recipe: Option<PathBuf>,
}

pub fn run_composites(args: ListCompositesArgs) -> CliResult {
    let mut reg = RecipeRegistry::builtin_for(args.sensor)?;
    if let Some(path) = args.recipe {
        reg.load_file(&path)?;
    }
    println!(
        "{:<26} {:>7}  {:<28}  Description",
        "Composite", "Res(m)", "Bands"
    );
    println!("{}", "-".repeat(102));
    for comp in reg.list() {
        let req = comp.required_bands();
        let bands: Vec<&str> = req.iter().map(BandKey::as_str).collect();
        let res_str = comp
            .native_resolution_m
            .map(|r| r.to_string())
            .unwrap_or_else(|| "auto".to_string());
        println!(
            "{:<26} {:>7}  {:<28}  {}",
            comp.name,
            res_str,
            bands.join(","),
            comp.description
        );
    }
    Ok(())
}

pub fn run_enhancements(args: ListEnhancementsArgs) -> CliResult {
    let mut reg = RecipeRegistry::builtin()?;
    if let Some(path) = args.recipe {
        reg.load_file(&path)?;
    }
    println!(
        "{:<24} {:<8} {:<18} Description",
        "Enhancement", "Target", "Kind"
    );
    println!("{}", "-".repeat(102));
    for enh in reg.list_enhancements() {
        println!(
            "{:<24} {:<8} {:<18} {}",
            enh.name,
            enh.preset.target_label(),
            enh.preset.kind_name(),
            enh.description
        );
    }
    Ok(())
}
