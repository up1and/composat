mod expr;
mod registry;
mod resolve;
mod schema;
mod types;

pub use expr::ChannelExpr;
pub use registry::RecipeRegistry;
pub use types::{
    ChannelSpec, CompositeKind, CompositeRecipe, DayNightSpec, GeoColorNightSpec, ModifierKind,
    NamedEnhancement, NightChannelSpec, NightIrAlphaSpec, NightLayerSpec, SharpenSpec,
    TrueColorBandSpec, TrueColorGreenSpec, TrueColorSpec,
};

pub const BUILTIN_SENSORS_TOML: &str = include_str!("../../recipes/sensors.toml");
pub const BUILTIN_ENHANCEMENTS_TOML: &str = include_str!("../../recipes/enhancements.toml");
pub const BUILTIN_COMPOSITES_TOML: &str = include_str!("../../recipes/composites.toml");
