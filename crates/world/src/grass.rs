//! Landscape grass: the `GRAS` records an `LTEX` lists in `GNAM`, and the
//! deterministic placement of their instances over a cell's landscape.
//!
//! What is documented (UESP `GRAS`/`LTEX`, xEdit): the `DATA` fields and
//! that a landscape texture scatters its grasses where it is painted. The
//! placement rule itself is not documented; this module's reconstruction,
//! with its unverified parts marked UNVERIFIED:
//!
//! * Each grass has candidates of its own: a tile of [`TILE`] units gets as many
//!   whole steps a side as its `position range` fits into it, at least
//!   [`GrassSettings::spacing`] (the original's `iMinGrassSize`). Measured.
//! * A texture scatters its first [`GrassSettings::max_types_per_texture`]
//!   grasses (the original's `iMaxGrassTypesPerTexure`). All three of the
//!   longest vanilla lists grow: measured.
//! * A candidate counts where the nearest point of the land's 128-unit grid has
//!   any share of the grass's texture, and is kept with probability
//!   `density / 100`, however large the share is. Measured (docs/rendering.md);
//!   UNVERIFIED for shares below a tenth.
//! * It moves by up to `position range` units on X and Y, gets a random
//!   turn of up to half a circle clockwise (measured, see `yaw`), a scale
//!   of `1 ± height range` (all axes with "uniform scaling", else Z only)
//!   and a brightness of `1 - u * color range`. UNVERIFIED (distributions;
//!   the darkening-only colour variation).
//! * It is dropped where the ground's slope is outside `min..=max slope`
//!   degrees or the water rule (`units from water` and its type) fails.
//! * With "fit to slope" it leans to the ground normal.
//! * It is tinted by the landscape's vertex colour under it. UNVERIFIED.
//!
//! Every random draw hashes the cell, the grid point and the grass's form
//! id, so a cell always gets the same grass, whatever thread builds it.

use sky_loadorder::GlobalFormId;
use sky_records::grass::GrassData;
use sky_records::land::{WRLD_NO_GRASS, Wrld};
use sky_records::{Gras, Ltex, RecordView};

use crate::exterior::{CELL_SIZE, Landscape, TextureLayer};
use crate::index::World;
use crate::scene::normalize_model_path;

/// Vertices per landscape row (`VHGT` is 33×33).
const LAND_GRID: usize = 33;
/// Units between landscape vertices.
const VERTEX_SPACING: f32 = CELL_SIZE / 32.0;
/// Points per quadrant row of the alpha layers.
const QUAD_GRID: usize = 17;

/// The original's `iMinGrassSize` default (`Skyrim.ini` `[Grass]`).
pub const DEFAULT_MIN_GRASS_SIZE: f32 = 20.0;
/// `fGrassStartFadeDistance` (`SkyrimPrefs.ini`, high preset).
pub const DEFAULT_GRASS_START_FADE: f32 = 7000.0;
/// `fGrassFadeRange`. UNVERIFIED default.
pub const DEFAULT_GRASS_FADE_RANGE: f32 = 1000.0;

/// How many grasses of a texture grow (`iMaxGrassTypesPerTexure`, `Skyrim.ini`
/// `[Grass]`): three do in the original with its default settings, the longest
/// list there is in vanilla. TODO(unverified): where its limit is.
pub const DEFAULT_MAX_GRASS_TYPES: usize = 3;

/// The side of the squares into which a grass's candidates are fitted.
const TILE: f32 = 256.0;

/// A texture's share below this is a rounding error of the land's data, and
/// grows nothing: Tamriel has some 1,500 such points.
const LEAST_SHARE: f32 = 0.001;

/// Placement settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GrassSettings {
    /// The least spacing of the candidates (`iMinGrassSize`).
    pub spacing: f32,
    /// Grasses one texture scatters (`iMaxGrassTypesPerTexure`).
    pub max_types_per_texture: usize,
}

impl Default for GrassSettings {
    fn default() -> Self {
        GrassSettings {
            spacing: DEFAULT_MIN_GRASS_SIZE,
            max_types_per_texture: DEFAULT_MAX_GRASS_TYPES,
        }
    }
}

/// A resolved `GRAS`.
#[derive(Debug, Clone, PartialEq)]
pub struct GrassType {
    pub id: GlobalFormId,
    pub edid: String,
    /// Normalised `meshes/...nif`.
    pub model: String,
    pub data: GrassData,
}

/// One placed grass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GrassInstance {
    /// Index into [`GrassCell::types`].
    pub grass: u16,
    /// World position on the ground.
    pub position: [f32; 3],
    /// Rotation about the (leaned) up axis, radians.
    pub yaw: f32,
    /// The up axis: the ground normal with "fit to slope", else +Z.
    pub up: [f32; 3],
    /// Scale per model axis.
    pub scale: [f32; 3],
    /// Tint: the landscape vertex colour times the brightness variation.
    pub color: [f32; 3],
    /// Wave phase, radians.
    pub phase: f32,
}

/// The grass of one cell.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct GrassCell {
    pub types: Vec<GrassType>,
    pub instances: Vec<GrassInstance>,
}

/// SplitMix64 finaliser: a well-mixed hash of `x`.
fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Deterministic uniform draws for one candidate.
struct Draws(u64);

impl Draws {
    /// `texture` and `grass` are the stable keys of the landscape texture
    /// and the grass: two textures scattering one grass draw apart.
    fn new(grid: (i32, i32), point: (usize, usize), texture: u64, grass: u64) -> Draws {
        let mut h = mix(u64::from(grid.0 as u32) << 32 | u64::from(grid.1 as u32));
        h = mix(h ^ ((point.0 as u64) << 32 | point.1 as u64));
        h = mix(h ^ texture);
        h = mix(h ^ grass);
        Draws(h)
    }

    /// The next value in `[0, 1)`.
    fn unit(&mut self) -> f32 {
        self.0 = mix(self.0);
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }

    /// The next value in `[-1, 1)`.
    fn signed(&mut self) -> f32 {
        self.unit() * 2.0 - 1.0
    }
}

/// Bilinear sample of an `n`×`n` grid, read through `at(row, col)`, at
/// fractional `(col, row)` (clamped to the grid).
fn bilinear_by(n: usize, col: f32, row: f32, at: impl Fn(usize, usize) -> f32) -> f32 {
    let max = (n - 1) as f32;
    let (c, r) = (col.clamp(0.0, max), row.clamp(0.0, max));
    let (c0, r0) = (
        (c.floor() as usize).min(n - 2),
        (r.floor() as usize).min(n - 2),
    );
    let (fc, fr) = (c - c0 as f32, r - r0 as f32);
    let bottom = at(r0, c0) * (1.0 - fc) + at(r0, c0 + 1) * fc;
    let top = at(r0 + 1, c0) * (1.0 - fc) + at(r0 + 1, c0 + 1) * fc;
    bottom * (1.0 - fr) + top * fr
}

/// [`bilinear_by`] over a slice (`row * n + col`; missing points are 0).
fn bilinear(grid: &[f32], n: usize, col: f32, row: f32) -> f32 {
    bilinear_by(n, col, row, |r, c| {
        grid.get(r * n + c).copied().unwrap_or(0.0)
    })
}

/// The corners `(row, col)` of the drawn triangle at `(col, row)` of an `n`×`n`
/// grid, and how much each one counts there: the squares are split from
/// south-west to north-east and the other way in turn (`sky_render::terrain`).
fn triangle(n: usize, col: f32, row: f32) -> [((usize, usize), f32); 3] {
    let (c, r) = (
        (col.floor() as usize).min(n - 2),
        (row.floor() as usize).min(n - 2),
    );
    let (u, v) = (col - c as f32, row - r as f32);
    let (sw, se, nw, ne) = ((r, c), (r, c + 1), (r + 1, c), (r + 1, c + 1));
    if (r + c).is_multiple_of(2) {
        if u >= v {
            [(sw, 1.0 - u), (se, u - v), (ne, v)]
        } else {
            [(sw, 1.0 - v), (nw, v - u), (ne, u)]
        }
    } else if u + v <= 1.0 {
        [(sw, 1.0 - u - v), (se, u), (nw, v)]
    } else {
        [(ne, u + v - 1.0), (nw, 1.0 - u), (se, 1.0 - v)]
    }
}

/// The turn of a plant for a draw `u` in 0..1, radians counter-clockwise: up to
/// half a circle clockwise. Of 13 plants of Riverwood's field, found one by one
/// in photographs of the original, 12 are turned by 20 to 150 degrees
/// clockwise (docs/rendering.md). TODO(unverified): the ends of the range.
fn yaw(u: f32) -> f32 {
    -u * std::f32::consts::PI
}

/// Height and unit normal of the landscape at cell-local `(x, y)`: the height
/// of the triangle that is drawn there, the normal smooth from one to the next.
pub fn ground(heights: &[f32], x: f32, y: f32) -> (f32, [f32; 3]) {
    let max = (LAND_GRID - 1) as f32;
    let (col, row) = (
        (x / VERTEX_SPACING).clamp(0.0, max),
        (y / VERTEX_SPACING).clamp(0.0, max),
    );
    let z = triangle(LAND_GRID, col, row)
        .into_iter()
        .map(|((r, c), w)| heights[r * LAND_GRID + c] * w)
        .sum();
    // Central differences over one vertex spacing, one-sided at the cell's
    // edges.
    let (c0, c1) = ((col - 0.5).max(0.0), (col + 0.5).min(max));
    let (r0, r1) = ((row - 0.5).max(0.0), (row + 0.5).min(max));
    let dx = (bilinear(heights, LAND_GRID, c1, row) - bilinear(heights, LAND_GRID, c0, row))
        / ((c1 - c0) * VERTEX_SPACING);
    let dy = (bilinear(heights, LAND_GRID, col, r1) - bilinear(heights, LAND_GRID, col, r0))
        / ((r1 - r0) * VERTEX_SPACING);
    let len = (dx * dx + dy * dy + 1.0).sqrt();
    (z, [-dx / len, -dy / len, 1.0 / len])
}

/// Slope of a ground normal, degrees from flat.
pub fn slope_degrees(n: [f32; 3]) -> f32 {
    n[2].clamp(-1.0, 1.0).acos().to_degrees()
}

/// Whether ground at `z` satisfies a grass's water rule against the water
/// plane at `water` (xEdit's "Units From Water Type" 0..=7). Without
/// water, only the "above" and "either ... at least" rules hold.
pub fn water_ok(d: &GrassData, z: f32, water: Option<f32>) -> bool {
    let units = f32::from(d.units_from_water);
    let Some(w) = water else {
        return matches!(d.water_type, 0 | 4) || units == 0.0 && d.water_type != 2;
    };
    let above = z - w;
    match d.water_type {
        0 => above >= units,
        1 => above >= 0.0 && above <= units,
        2 => -above >= units,
        3 => above <= 0.0 && -above <= units,
        4 => above.abs() >= units,
        5 => above.abs() <= units,
        6 => above <= units,
        7 => -above <= units,
        _ => true,
    }
}

/// Steps of a grass's candidates along a [`TILE`].
fn steps(position_range: f32, least: f32) -> usize {
    (TILE / position_range.max(least)).floor().max(1.0) as usize
}

/// Whether the texture `tex` of a quadrant (0 the base, then the layers in
/// order) has a share at the point `(col, row)` of the alpha grid. The base has
/// what the layers leave of 1.
fn grows(layers: &[TextureLayer], tex: usize, col: usize, row: usize) -> bool {
    let share = |l: &TextureLayer| l.opacity.get(row * QUAD_GRID + col).copied().unwrap_or(0.0);
    match tex.checked_sub(1) {
        Some(i) => layers.get(i).is_some_and(|l| share(l) > LEAST_SHARE),
        None => layers.iter().map(share).sum::<f32>() < 1.0 - LEAST_SHARE,
    }
}

/// Places the grass of the landscape `land` of grid cell `grid`.
/// `grasses` lists the grass of a landscape texture (`LTEX`); `water` is
/// the cell's water height, if any.
pub fn place_grass(
    land: &Landscape,
    grid: (i32, i32),
    water: Option<f32>,
    settings: &GrassSettings,
    mut grasses: impl FnMut(GlobalFormId) -> Vec<GrassType>,
    key: impl Fn(GlobalFormId) -> u64,
) -> GrassCell {
    let mut out = GrassCell::default();
    let Some(heights) = land.heights.as_deref() else {
        return out;
    };
    if heights.len() < LAND_GRID * LAND_GRID || settings.spacing <= 0.0 {
        return out;
    }
    // Per quadrant, per texture (base first): indices into `out.types`.
    let mut known: Vec<(GlobalFormId, Vec<u16>)> = Vec::new();
    let mut lookup = |ltex: Option<GlobalFormId>, types: &mut Vec<GrassType>| -> Vec<u16> {
        let Some(ltex) = ltex else {
            return Vec::new();
        };
        if let Some((_, v)) = known.iter().find(|(id, _)| *id == ltex) {
            return v.clone();
        }
        let mut idx = Vec::new();
        for g in grasses(ltex)
            .into_iter()
            .take(settings.max_types_per_texture)
        {
            let i = match types.iter().position(|t| t.id == g.id) {
                Some(i) => i,
                None => {
                    types.push(g);
                    types.len() - 1
                }
            };
            idx.push(i as u16);
        }
        known.push((ltex, idx.clone()));
        idx
    };
    let quads: Vec<Vec<(u64, Vec<u16>)>> = land
        .quadrants
        .iter()
        .map(|q| {
            std::iter::once(q.base.ltex)
                .chain(q.layers.iter().map(|l| l.texture.ltex))
                .map(|t| (t.map_or(0, &key), lookup(t, &mut out.types)))
                .collect()
        })
        .collect();
    if quads.iter().flatten().all(|(_, t)| t.is_empty()) {
        return out;
    }
    let keys: Vec<u64> = out.types.iter().map(|t| key(t.id)).collect();
    // Vertex colours, when the landscape has the whole grid of them.
    let colors = land
        .colors
        .as_deref()
        .filter(|c| c.len() >= LAND_GRID * LAND_GRID);
    let origin = [grid.0 as f32 * CELL_SIZE, grid.1 as f32 * CELL_SIZE];
    let half = CELL_SIZE / 2.0;
    for (q, (quad, textures)) in land.quadrants.iter().zip(&quads).enumerate() {
        if quad.hidden {
            continue;
        }
        let corner = [(q % 2) as f32 * half, (q / 2) as f32 * half];
        for (tex, (texture, types)) in textures.iter().enumerate() {
            for &t in types {
                let d = out.types[usize::from(t)].data;
                let n = steps(d.position_range, settings.spacing);
                let step = TILE / n as f32;
                let side = (half / TILE) as usize * n;
                for (row, col) in (0..side * side).map(|i| (i / side, i % side)) {
                    let (qx, qy) = ((col as f32 + 0.5) * step, (row as f32 + 0.5) * step);
                    let point = |v: f32| (v / VERTEX_SPACING).round() as usize;
                    if !grows(&quad.layers, tex, point(qx), point(qy)) {
                        continue;
                    }
                    let at = (q / 2 * side + row, q % 2 * side + col);
                    let mut r = Draws::new(grid, (at.1, at.0), *texture, keys[usize::from(t)]);
                    if r.unit() >= f32::from(d.density) / 100.0 {
                        continue;
                    }
                    let (x, y) = (corner[0] + qx, corner[1] + qy);
                    let px = x + r.signed() * d.position_range;
                    let py = y + r.signed() * d.position_range;
                    // Jitter past the cell is dropped: clamping would pile
                    // grass up on the border.
                    if !(0.0..=CELL_SIZE).contains(&px) || !(0.0..=CELL_SIZE).contains(&py) {
                        continue;
                    }
                    let (z, normal) = ground(heights, px, py);
                    let slope = slope_degrees(normal);
                    if slope < f32::from(d.min_slope) || slope > f32::from(d.max_slope) {
                        continue;
                    }
                    if !water_ok(&d, z, water) {
                        continue;
                    }
                    let s = (1.0 + r.signed() * d.height_range).max(0.05);
                    let scale = if d.uniform_scaling() {
                        [s; 3]
                    } else {
                        [1.0, 1.0, s]
                    };
                    let yaw = yaw(r.unit());
                    let bright = 1.0 - r.unit() * d.color_range.clamp(0.0, 1.0);
                    let tint = colors.map_or([1.0; 3], |c| {
                        let (col, row) = (px / VERTEX_SPACING, py / VERTEX_SPACING);
                        [0, 1, 2].map(|i| {
                            bilinear_by(LAND_GRID, col, row, |r, k| {
                                f32::from(c[r * LAND_GRID + k][i]) / 255.0
                            })
                        })
                    });
                    out.instances.push(GrassInstance {
                        grass: t,
                        position: [origin[0] + px, origin[1] + py, z],
                        yaw,
                        up: if d.fit_to_slope() {
                            normal
                        } else {
                            [0.0, 0.0, 1.0]
                        },
                        scale,
                        color: tint.map(|c| c * bright),
                        phase: r.unit() * std::f32::consts::TAU,
                    });
                }
            }
        }
    }
    out
}

impl World<'_> {
    /// The grass an `LTEX` scatters (`GNAM`), resolved, in order; empty
    /// when it has none or a record is missing.
    pub fn land_grasses(&self, ltex: GlobalFormId) -> Vec<GrassType> {
        let ids = self.with_record(ltex, |info, body| {
            if info.signature.0 != *b"LTEX" {
                return Vec::new();
            }
            let Ok(l) = Ltex::decode(body, false) else {
                return Vec::new();
            };
            l.grasses
                .iter()
                .filter(|r| !r.is_null())
                .filter_map(|r| self.order.resolve(info.plugin, r.raw()).ok())
                .collect()
        });
        let Some(Ok(ids)) = ids else {
            return Vec::new();
        };
        ids.into_iter()
            .filter_map(|id| self.grass_type(id))
            .collect()
    }

    /// A resolved `GRAS`; `None` without a model or `DATA`.
    pub fn grass_type(&self, id: GlobalFormId) -> Option<GrassType> {
        let (edid, model, data) = self
            .with_record(id, |info, body| {
                if info.signature.0 != *b"GRAS" {
                    return None;
                }
                let g = Gras::decode(body, false).ok()?;
                Some((
                    g.edid.to_string(),
                    g.model.as_deref().map(normalize_model_path),
                    g.data,
                ))
            })?
            .ok()??;
        Some(GrassType {
            id,
            edid,
            model: model.filter(|m| m != "meshes/")?,
            data: data?,
        })
    }

    /// Places the grass of an exterior cell's landscape (see
    /// [`place_grass`]). Runs on any thread.
    pub fn cell_grass(
        &self,
        land: &Landscape,
        grid: (i32, i32),
        water: Option<f32>,
        settings: &GrassSettings,
    ) -> GrassCell {
        place_grass(
            land,
            grid,
            water,
            settings,
            |ltex| self.land_grasses(ltex),
            |id| self.stable_key(id),
        )
    }

    /// A key for form `id` that does not change when its plugin moves in
    /// the load order: a hash of the plugin's name and the local id.
    pub fn stable_key(&self, id: GlobalFormId) -> u64 {
        let name = self
            .order
            .get(id.plugin_index() as usize)
            .map_or("", |p| p.name.as_str());
        // FNV-1a over the lowercase name, then the local id mixed in.
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for b in name.bytes() {
            h = (h ^ u64::from(b.to_ascii_lowercase())).wrapping_mul(0x0100_0000_01b3);
        }
        mix(h ^ u64::from(id.local_id()))
    }

    /// Whether worldspace `world` has the "No Grass" flag (`WRLD` `DATA`).
    pub fn worldspace_no_grass(&self, world: GlobalFormId) -> bool {
        self.with_record(world, |info, body| {
            info.signature.0 == *b"WRLD"
                && Wrld::decode(body, false)
                    .is_ok_and(|w| w.flags.unwrap_or(0) & WRLD_NO_GRASS != 0)
        })
        .and_then(|r| r.ok())
        .unwrap_or(false)
    }
}

#[cfg(test)]
#[path = "grass_tests.rs"]
mod tests;
