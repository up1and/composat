mod cmd;

use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(
    name = "composat",
    version,
    about = "Low-memory geostationary satellite imagery processor in pure Rust (Himawari AHI HSD, GOES ABI NetCDF-4, Meteosat-12 FCI NetCDF-4, FY-4B AGRI HDF5)"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Inspect a satellite dataset file or directory (HSD, GOES ABI, Meteosat-12 FCI NetCDF-4, or FY-4B AGRI HDF5).
    Inspect(cmd::inspect::InspectArgs),
    /// Stream or randomly read and calibrate one band to verify integrity and performance.
    VerifyRead(cmd::verify::VerifyReadArgs),
    /// Verify GEOS projection, observation angles, and tiled resampling on a satellite dataset.
    VerifyGeo(cmd::verify::VerifyGeoArgs),
    /// List all built-in and optional custom recipe composites.
    ListComposites(cmd::list::ListCompositesArgs),
    /// List all built-in and optional custom enhancement presets.
    ListEnhancements(cmd::list::ListEnhancementsArgs),
    /// Render one or more composites or bands to GeoTIFF/COG, PNG, WebP, or NetCDF-4.
    Render(cmd::render::RenderArgs),
}

fn main() -> cmd::CliResult {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .init();

    let cli = Cli::parse();
    match cli.command {
        Commands::Inspect(args) => cmd::inspect::run(args),
        Commands::VerifyRead(args) => cmd::verify::run_read(args),
        Commands::VerifyGeo(args) => cmd::verify::run_geo(args),
        Commands::ListComposites(args) => cmd::list::run_composites(args),
        Commands::ListEnhancements(args) => cmd::list::run_enhancements(args),
        Commands::Render(args) => cmd::render::run(args),
    }
}
