//! Ports of matplotlib's C++ Agg backend pieces, and the image file codecs.

pub(crate) mod bxp;
pub mod deflate;
pub mod image_codecs;
pub mod image_resample;
pub mod path_converters;
pub mod path_geom;
pub mod png_encode;
pub mod renderer_agg;
pub mod verts;
