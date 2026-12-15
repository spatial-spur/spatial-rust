//! Geographic and Euclidean distances and 0.6.0 unit-diameter geometry.

use crate::contract::{DistanceUnits, RateUnits};
use crate::threads::{collect_mapped, use_parallel};
use crate::{checked_len, CoreError, EARTH_RADIUS_M};
use rayon::prelude::*;
use std::collections::HashMap;
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Metric {
    Euclidean,
    /// Great-circle arc distance in meters on a sphere of radius 6,371,008.8 m.
    /// Input columns are `(lat, lon)` in degrees.
    GreatCircleLatLon,
    /// Great-circle arc distance in meters on a sphere of radius 6,371,008.8 m.
    /// Input columns are `(lon, lat)` in degrees.
    GreatCircleLonLat,
    /// Great-circle distance in the units of `radius`. Input columns are `(lat, lon)` in degrees.
    GreatCircle {
        radius: f64,
    },
}

impl Metric {
    pub fn is_lon_first(self) -> bool {
        matches!(self, Self::GreatCircleLonLat)
    }

    pub fn distance_units(self) -> DistanceUnits {
        match self {
            Self::Euclidean => DistanceUnits::InputUnits,
            Self::GreatCircleLatLon | Self::GreatCircleLonLat => DistanceUnits::Meters,
            Self::GreatCircle { radius } => {
                if (radius - EARTH_RADIUS_M).abs() <= 1e-9 {
                    DistanceUnits::Meters
                } else {
                    DistanceUnits::InputUnits
                }
            }
        }
    }

    pub fn rate_units(self) -> RateUnits {
        match self {
            Self::Euclidean => RateUnits::InverseInputUnits,
            Self::GreatCircleLatLon | Self::GreatCircleLonLat => RateUnits::InverseMeters,
            Self::GreatCircle { radius } => {
                if (radius - EARTH_RADIUS_M).abs() <= 1e-9 {
                    RateUnits::InverseMeters
                } else {
                    RateUnits::InverseInputUnits
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct GeographicPoint {
    lat: f64,
    lon: f64,
    cos_lat: f64,
    x: f64,
    y: f64,
    z: f64,
}

impl GeographicPoint {
    fn new(lat: f64, lon: f64) -> Result<Self, CoreError> {
        if lat.abs() > 90.0 {
            return Err(CoreError::invalid_input(
                "latitude must be between -90 and 90 degrees",
            ));
        }
        let (lat, lon, pole) = (
            positive_zero(lat),
            canonical_longitude(lon),
            lat.abs() == 90.0,
        );
        let (cos_lat, x, y, z) = if pole {
            (0.0, 0.0, 0.0, lat.signum())
        } else {
            let (sin_lat, cos_lat) = lat.to_radians().sin_cos();
            let (sin_lon, cos_lon) = lon.to_radians().sin_cos();
            (cos_lat, cos_lat * cos_lon, cos_lat * sin_lon, sin_lat)
        };
        Ok(Self {
            lat,
            lon: if pole { 0.0 } else { lon },
            cos_lat,
            x,
            y,
            z,
        })
    }

    #[inline]
    fn half_angle(self, other: Self) -> f64 {
        let dx = self.x - other.x;
        let dy = self.y - other.y;
        let dz = self.z - other.z;
        let sq = dx * dx + dy * dy + dz * dz;
        if (1e-4..=2.0).contains(&sq) {
            (0.5 * sq.sqrt()).asin()
        } else {
            self.half_angle_haversine(other)
        }
    }

    fn half_angle_haversine(self, other: Self) -> f64 {
        // Difference in degrees first. Converting positions separately breaks
        // symmetry on grids, and subtracting 360 near the seam loses precision.
        let lo = self.lon.min(other.lon);
        let hi = self.lon.max(other.lon);
        let delta = if hi - lo > 180.0 {
            (180.0 - hi) + (lo + 180.0)
        } else {
            hi - lo
        };
        let cos_lat = (self.cos_lat * other.cos_lat).sqrt();
        let lat = (0.5 * (self.lat - other.lat).abs()).to_radians().sin();
        let lon = (0.5 * delta).to_radians().sin();
        let sin_half = lat.hypot(cos_lat * lon);
        if sin_half <= FRAC_1_SQRT_2 {
            sin_half.asin()
        } else {
            // The sine of the half-angle rounds to one near an antipode.
            // Use the small half-angle to the antipode to retain that separation.
            let lat = (0.5 * (self.lat + other.lat)).to_radians().sin();
            let lon = (0.5 * (180.0 - delta)).to_radians().sin();
            FRAC_PI_2 - lat.hypot(cos_lat * lon).asin()
        }
    }
}

pub(crate) fn positive_zero(value: f64) -> f64 {
    if value == 0.0 {
        0.0
    } else {
        value
    }
}

fn canonical_longitude(lon: f64) -> f64 {
    let lon = lon % 360.0;
    positive_zero(if lon > 180.0 {
        lon - 360.0
    } else if lon <= -180.0 {
        lon + 360.0
    } else {
        lon
    })
}

/// Co-location group assignment computed strictly from canonical coordinate equality.
#[derive(Clone, Debug)]
pub(crate) struct Locations {
    pub ids: Vec<usize>,
    pub representatives: Vec<usize>,
}

impl Locations {
    pub fn pair_fraction(&self) -> f64 {
        let mut counts = vec![0usize; self.representatives.len()];
        let mut matching = 0usize;
        for &g in &self.ids {
            matching += counts[g];
            counts[g] += 1;
        }
        let n = self.ids.len();
        matching as f64 / ((n as f64) * ((n - 1) as f64) * 0.5)
    }

    pub fn distinct_count(&self) -> usize {
        self.representatives.len()
    }
}

pub(crate) struct Distances<'a> {
    coordinates: &'a [f64],
    width: usize,
    geographic: Option<Vec<GeographicPoint>>,
    multiplier: f64,
    metric: Metric,
}

impl<'a> Distances<'a> {
    pub(crate) fn new(
        coordinates: &'a [f64],
        n: usize,
        width: usize,
        metric: Metric,
    ) -> Result<Self, CoreError> {
        if width == 0 || coordinates.len() != checked_len(&[n, width])? {
            return Err(CoreError::invalid_input(
                "coordinate dimensions do not match",
            ));
        }
        if coordinates.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::invalid_input("coordinates must be finite"));
        }
        let geographic = match metric {
            Metric::Euclidean => None,
            _ => {
                if width != 2 {
                    return Err(CoreError::invalid_input(
                        "geographic coordinates require two columns",
                    ));
                }
                let lat_idx = usize::from(metric.is_lon_first());
                Some(
                    coordinates
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|row| GeographicPoint::new(row[lat_idx], row[1 - lat_idx]))
                        .collect::<Result<_, _>>()?,
                )
            }
        };
        let multiplier = match metric {
            Metric::Euclidean => 1.0,
            Metric::GreatCircleLatLon | Metric::GreatCircleLonLat => 2.0 * EARTH_RADIUS_M,
            Metric::GreatCircle { radius } if radius.is_finite() && radius > 0.0 => 2.0 * radius,
            Metric::GreatCircle { .. } => {
                return Err(CoreError::invalid_input(
                    "Earth radius must be finite and positive",
                ))
            }
        };
        Ok(Self {
            coordinates,
            width,
            geographic,
            multiplier,
            metric,
        })
    }

    pub fn n(&self) -> usize {
        self.coordinates.len() / self.width
    }

    pub fn metric(&self) -> Metric {
        self.metric
    }

    pub fn canonical_coordinates(&self) -> Option<Vec<f64>> {
        self.geographic.as_ref().map(|points| {
            let lat_first = !self.metric.is_lon_first();
            points
                .iter()
                .flat_map(|p| {
                    if lat_first {
                        [p.lat, p.lon]
                    } else {
                        [p.lon, p.lat]
                    }
                })
                .collect()
        })
    }

    pub fn coordinate_order(&self) -> Vec<usize> {
        let mut rows: Vec<_> = (0..self.n()).collect();
        rows.sort_by(|&i, &j| {
            if let Some(points) = &self.geographic {
                return points[i]
                    .lat
                    .total_cmp(&points[j].lat)
                    .then(points[i].lon.total_cmp(&points[j].lon));
            }
            self.coordinates[i * self.width..(i + 1) * self.width]
                .iter()
                .zip(&self.coordinates[j * self.width..(j + 1) * self.width])
                .map(|(&a, &b)| positive_zero(a).total_cmp(&positive_zero(b)))
                .find(|ord| !ord.is_eq())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        rows
    }

    pub fn locations(&self) -> Locations {
        let mut ids = Vec::with_capacity(self.n());
        let mut representatives = Vec::new();
        let mut groups = HashMap::new();
        for (i, row) in self.coordinates.chunks_exact(self.width).enumerate() {
            let point;
            let coords = if let Some(geographic) = &self.geographic {
                point = [geographic[i].lat, geographic[i].lon];
                &point[..]
            } else {
                row
            };
            let key: Vec<_> = coords.iter().map(|&v| positive_zero(v).to_bits()).collect();
            let id = groups.entry(key).or_insert_with(|| {
                representatives.push(i);
                representatives.len() - 1
            });
            ids.push(*id);
        }
        Locations {
            ids,
            representatives,
        }
    }

    pub(crate) fn pair(&self, i: usize, j: usize) -> f64 {
        if i == j {
            return 0.0;
        }
        if let Some(points) = &self.geographic {
            self.multiplier * points[i].half_angle(points[j])
        } else {
            let a = &self.coordinates[i * self.width..(i + 1) * self.width];
            let b = &self.coordinates[j * self.width..(j + 1) * self.width];
            let squares = a
                .iter()
                .zip(b)
                .map(|(left, right)| (left - right).powi(2))
                .sum::<f64>();
            if squares.is_finite() && squares >= f64::MIN_POSITIVE {
                squares.sqrt()
            } else {
                // Norms remain representable even when their squares underflow
                // or overflow. Keep the fast path for ordinary coordinates.
                a.iter()
                    .zip(b)
                    .fold(0.0_f64, |norm, (left, right)| norm.hypot(left - right))
            }
        }
    }
}

/// Unit-diameter normalized geometry (`d = D / Delta`) used across SCPC, SPUR, and half-life.
/// Standalone NN/ISO transforms MUST NOT construct this type (no all-pairs diameter work).
pub(crate) struct UnitDiameterGeometry<'a> {
    distances: Distances<'a>,
    locations: Locations,
    n: usize,
    pub diameter: f64,
    pub d_min_norm: f64,
    pub colocation_fraction: f64,
    pair_cache: Option<Vec<f64>>,
}

const PAIR_CACHE_MAX_N: usize = 4096;

impl<'a> UnitDiameterGeometry<'a> {
    pub(crate) fn new(
        coordinates: &'a [f64],
        n: usize,
        width: usize,
        metric: Metric,
        allow_pair_cache: bool,
    ) -> Result<Self, CoreError> {
        if n < 2 {
            return Err(CoreError::invalid_input(
                "at least two spatial sites or observations are required",
            ));
        }
        let distances = Distances::new(coordinates, n, width, metric)?;
        let locations = distances.locations();
        if locations.distinct_count() < 2 {
            return Err(CoreError::calibration("all sites are co-located").with_message(format!(
                "All {n} sites share identical canonical coordinates (1 distinct location, co-located-pair fraction 1.0); spatial contrast requires positive diameter."
            )));
        }

        let scan_row = |i: usize, mut out: Option<&mut [f64]>| -> Result<(f64, f64), CoreError> {
            let mut max_d = 0.0_f64;
            let mut min_pos_d = f64::INFINITY;
            let loc_i = locations.ids[i];
            for j in 0..i {
                if loc_i != locations.ids[j] {
                    let d = distances.pair(i, j);
                    if !d.is_finite() || d < 0.0 {
                        return Err(CoreError::numerical_accuracy(
                            "pairwise distance exceeded floating-point range",
                        ));
                    }
                    if d == 0.0 {
                        return Err(CoreError::numerical_accuracy(
                            "distinct canonical coordinates collapsed to zero working distance",
                        ));
                    }
                    max_d = max_d.max(d);
                    min_pos_d = min_pos_d.min(d);
                    if let Some(ref mut row) = out {
                        row[j] = d;
                    }
                }
            }
            Ok((max_d, min_pos_d))
        };

        let (mut pair_cache, row_bounds) = if allow_pair_cache && n <= PAIR_CACHE_MAX_N {
            let mut cache = crate::zeroed(&[n * (n - 1) / 2], "normalized pair distances")?;
            let mut rest = cache.as_mut_slice();
            let mut slices = Vec::with_capacity(n - 1);
            for i in 1..n {
                let (row, tail) = rest.split_at_mut(i);
                slices.push(row);
                rest = tail;
            }
            let bounds = collect_mapped::<_, _, _, Result<Vec<_>, _>>(
                slices,
                use_parallel() && n >= 64,
                |row| scan_row(row.len(), Some(row)),
            )?;
            (Some(cache), bounds)
        } else {
            let bounds = collect_mapped::<_, _, _, Result<Vec<_>, _>>(
                1..n,
                use_parallel() && n >= 64,
                |i| scan_row(i, None),
            )?;
            (None, bounds)
        };
        let (diameter, min_pos_phys) = row_bounds
            .into_iter()
            .fold((0.0_f64, f64::INFINITY), |acc, (mx, mn)| {
                (acc.0.max(mx), acc.1.min(mn))
            });
        if !diameter.is_finite() || diameter <= 0.0 {
            return Err(CoreError::numerical_accuracy(
                "sample diameter is zero or non-finite",
            ));
        }
        // Every cached distance is zero or between these two positive bounds.
        let d_min_norm = min_pos_phys / diameter;
        if !d_min_norm.is_finite() || d_min_norm <= 0.0 {
            return Err(CoreError::numerical_accuracy(if pair_cache.is_some() {
                "distinct canonical coordinates collapsed to zero normalized distance"
            } else {
                "minimum positive normalized distance collapsed to zero or non-finite after diameter scaling"
            }));
        }
        if let Some(ref mut cache) = pair_cache {
            for val in cache {
                *val /= diameter;
            }
        }

        let colocation_fraction = locations.pair_fraction();

        Ok(Self {
            distances,
            locations,
            n,
            diameter,
            d_min_norm,
            colocation_fraction,
            pair_cache,
        })
    }

    pub(crate) fn n(&self) -> usize {
        self.n
    }

    pub(crate) fn dim(&self) -> usize {
        self.distances.width
    }

    pub(crate) fn coordinates(&self) -> &[f64] {
        self.distances.coordinates
    }

    pub(crate) fn metric(&self) -> Metric {
        self.distances.metric()
    }

    pub(crate) fn locations(&self) -> &Locations {
        &self.locations
    }

    pub(crate) fn pair_cache(&self) -> Option<&[f64]> {
        self.pair_cache.as_deref()
    }

    pub(crate) fn distinct_locations(&self) -> usize {
        self.locations.distinct_count()
    }

    pub(crate) fn rate_to_physical(&self, c_norm: f64) -> f64 {
        c_norm / self.diameter
    }

    #[inline]
    pub(crate) fn coordinate_order(&self) -> Vec<usize> {
        self.distances.coordinate_order()
    }

    pub(crate) fn dist_norm(&self, i: usize, j: usize) -> f64 {
        if i == j || self.locations.ids[i] == self.locations.ids[j] {
            return 0.0;
        }
        if let Some(cache) = &self.pair_cache {
            let (hi, lo) = if i > j { (i, j) } else { (j, i) };
            return cache[hi * (hi - 1) / 2 + lo];
        }
        self.distances.pair(i, j) / self.diameter
    }

    pub(crate) fn fill_tile_norm(
        &self,
        i: usize,
        j: usize,
        ni: usize,
        nj: usize,
        tile: &mut [f64],
    ) {
        let ids = &self.locations.ids;
        let has_coloc = self.locations.distinct_count() < self.n;
        #[inline]
        fn fill_with(
            tile: &mut [f64],
            ids: &[usize],
            has_coloc: bool,
            (i, j): (usize, usize),
            (ni, nj): (usize, usize),
            mut eval: impl FnMut(usize, usize) -> f64,
        ) {
            for r in 0..ni {
                let row = &mut tile[r * nj..(r + 1) * nj];
                let gi = i + r;
                let loc_i = ids[gi];
                for (c, slot) in row.iter_mut().enumerate() {
                    let gj = j + c;
                    *slot = if gi == gj || (has_coloc && loc_i == ids[gj]) {
                        0.0
                    } else {
                        eval(gi, gj)
                    };
                }
            }
        }
        if let Some(cache) = &self.pair_cache {
            fill_with(tile, ids, has_coloc, (i, j), (ni, nj), |gi, gj| {
                let (hi, lo) = if gi > gj { (gi, gj) } else { (gj, gi) };
                cache[hi * (hi - 1) / 2 + lo]
            });
        } else if let Some(points) = &self.distances.geographic {
            let scale = self.distances.multiplier / self.diameter;
            if scale.is_finite() {
                fill_with(tile, ids, has_coloc, (i, j), (ni, nj), |gi, gj| {
                    points[gi].half_angle(points[gj]) * scale
                });
            } else {
                let inv_scale = self.diameter / self.distances.multiplier;
                fill_with(tile, ids, has_coloc, (i, j), (ni, nj), |gi, gj| {
                    points[gi].half_angle(points[gj]) / inv_scale
                });
            }
        } else {
            fill_with(tile, ids, has_coloc, (i, j), (ni, nj), |gi, gj| {
                self.distances.pair(gi, gj) / self.diameter
            });
        }
    }

    pub(crate) fn dense_norm_matrix(&self) -> Result<Vec<f64>, CoreError> {
        symmetric_distances(self.n, "normalized dense distance matrix", false, |i, j| {
            self.dist_norm(i, j)
        })
    }

    pub(crate) fn dense_brownian(&self) -> Result<Vec<f64>, CoreError> {
        let mut mat = crate::zeroed(&[self.n, self.n], "Brownian distance kernel")?;
        let fill_row = |(i, row): (usize, &mut [f64])| {
            for (j, val) in row.iter_mut().enumerate() {
                *val = -0.5 * self.dist_norm(i, j);
            }
        };
        if !use_parallel() || self.n < 64 {
            mat.chunks_exact_mut(self.n).enumerate().for_each(fill_row);
        } else {
            mat.par_chunks_exact_mut(self.n)
                .enumerate()
                .for_each(fill_row);
        }
        Ok(mat)
    }
}

/// Canonical coordinate encoding used for exact co-location checks.
pub fn canonical_coordinates(
    coordinates: &[f64],
    n: usize,
    width: usize,
    metric: Metric,
) -> Result<Vec<f64>, CoreError> {
    let distances = Distances::new(coordinates, n, width, metric)?;
    Ok(distances
        .canonical_coordinates()
        .unwrap_or_else(|| coordinates.iter().copied().map(positive_zero).collect()))
}

/// The full symmetric distance matrix in row-major order.
pub fn distance_matrix(
    coordinates: &[f64],
    n: usize,
    width: usize,
    metric: Metric,
) -> Result<Vec<f64>, CoreError> {
    let distances = Distances::new(coordinates, n, width, metric)?;
    let matrix = symmetric_distances(n, "dense distance matrix", true, |i, j| {
        distances.pair(i, j)
    })?;
    if matrix.iter().any(|d| !d.is_finite()) {
        return Err(CoreError::invalid_input(
            "pairwise distance exceeds the floating-point range",
        ));
    }
    Ok(matrix)
}

pub(crate) fn symmetric_distances(
    n: usize,
    name: &str,
    allow_parallel: bool,
    distance: impl Fn(usize, usize) -> f64 + Sync,
) -> Result<Vec<f64>, CoreError> {
    let mut matrix = crate::zeroed(&[n, n], name)?;
    let parallel = allow_parallel && n != 0 && use_parallel() && n >= 64;
    if parallel {
        matrix
            .par_chunks_exact_mut(n)
            .enumerate()
            .for_each(|(i, row)| {
                for (j, value) in row[..i].iter_mut().enumerate() {
                    *value = distance(i, j);
                }
            });
    }
    for i in 0..n {
        for j in 0..i {
            if !parallel {
                matrix[i * n + j] = distance(i, j);
            }
            matrix[j * n + i] = matrix[i * n + j];
        }
    }
    Ok(matrix)
}

/// Extract strict lower triangle from a symmetric `n x n` matrix.
#[cfg(test)]
pub(crate) fn lower_triangle(distances: &[f64], n: usize) -> Vec<f64> {
    let pairs = n.saturating_mul(n.saturating_sub(1)) / 2;
    let mut out = Vec::with_capacity(pairs);
    for (i, row) in distances.chunks_exact(n).enumerate() {
        out.extend_from_slice(&row[..i]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn euclidean_distance_handles_extreme_units() {
        for scale in [1e-200, 1e-163, 1.0, 1e200] {
            let coords = [0.0, 0.0, 3.0 * scale, 4.0 * scale];
            let distances = distance_matrix(&coords, 2, 2, Metric::Euclidean).unwrap();
            assert!((distances[1] / scale - 5.0).abs() < 2e-15);
            assert_eq!(distances[1], distances[2]);
        }
        assert!(distance_matrix(&[f64::MAX, -f64::MAX], 2, 1, Metric::Euclidean).is_err());
    }

    #[test]
    fn geographic_meters_and_longitude_wrapping() {
        // 1 degree along equator is ~111,195.08 m on R=6,371,008.8 m
        let coords = [0.0, 180.0, 0.0, -179.0];
        let d = distance_matrix(&coords, 2, 2, Metric::GreatCircleLatLon).unwrap();
        let expected = EARTH_RADIUS_M * 1.0_f64.to_radians();
        assert!((d[1] - expected).abs() < 1e-7);

        // Canonical longitude wraps +180 and -180 to +180, poles map lon to 0
        let canon = canonical_coordinates(
            &[-90.0, 123.0, 0.0, -180.0],
            2,
            2,
            Metric::GreatCircleLatLon,
        )
        .unwrap();
        assert_eq!(canon, [-90.0, 0.0, 0.0, 180.0]);
    }

    #[test]
    fn unit_diameter_rejects_distinct_coordinate_collapse() {
        // Distinct Euclidean coordinates whose positive pair distance underflows relative to diameter.
        let coords = [0.0, 1e-310, 1e200];
        let err = UnitDiameterGeometry::new(&coords, 3, 1, Metric::Euclidean, true)
            .err()
            .expect("distinct collapsing coordinates must fail cleanly");
        assert_eq!(err.kind(), crate::ErrorKind::NumericalAccuracy);

        // Distinct geographic coordinates whose haversine arc collapses to 0.0 in float64.
        let geo = [0.0, 0.0, 0.0, 1e-322, 1.0, 0.0];
        let err_geo = UnitDiameterGeometry::new(&geo, 3, 2, Metric::GreatCircleLatLon, true)
            .err()
            .expect("distinct collapsing geographic coordinates must fail cleanly");
        assert_eq!(err_geo.kind(), crate::ErrorKind::NumericalAccuracy);
    }

    #[test]
    fn geographic_nn_rounding_preserves_decimal_grid_ties_without_merging_distinct_sites() {
        let coords = [
            0.0,
            -120.0,
            0.0,
            -120.0 + 0.1,
            0.0,
            -120.0 + 0.2,
            0.0,
            -120.0 + 0.3,
        ];
        let distances = Distances::new(&coords, 4, 2, Metric::GreatCircleLatLon).unwrap();
        let index = crate::neighbors::NeighborIndex::new(distances).unwrap();
        let mut nn = Vec::new();
        index.nearest(1, &mut nn).unwrap();
        assert_eq!(nn, vec![0, 2]);

        let distinct = [0.0, -120.0, 0.0, -120.0001, 0.0, -120.000101];
        let distances = Distances::new(&distinct, 3, 2, Metric::GreatCircleLatLon).unwrap();
        let index = crate::neighbors::NeighborIndex::new(distances).unwrap();
        nn.clear();
        index.nearest(0, &mut nn).unwrap();
        assert_eq!(nn, vec![1]);
    }

    #[test]
    fn geographic_chord_fast_path_matches_haversine_globally() {
        use rand::{Rng, SeedableRng};
        use rand_chacha::ChaCha20Rng;

        let special_pairs = [
            ((0.0, 0.0), (0.0, 0.001)),
            ((0.0, -120.0), (0.0, -120.1)),
            ((89.99, 10.0), (90.0, 123.0)),
            ((-90.0, 0.0), (89.9999, 170.0)),
            ((12.345, 179.999), (12.345, -179.999)),
            ((0.0, 0.0), (0.0, 179.9999)),
            ((-45.0, -60.0), (45.0, 119.999)),
            ((35.0, -110.0), (42.0, -75.0)),
        ];
        for &((lat1, lon1), (lat2, lon2)) in &special_pairs {
            let p1 = GeographicPoint::new(lat1, lon1).unwrap();
            let p2 = GeographicPoint::new(lat2, lon2).unwrap();
            let fast = p1.half_angle(p2);
            assert_eq!(fast, p2.half_angle(p1));
            let exact = p1.half_angle_haversine(p2);
            let rel = (fast - exact).abs() / exact.max(f64::MIN_POSITIVE);
            assert!(
                rel < 1e-13,
                "pair ({lat1},{lon1})-({lat2},{lon2}) rel={rel}"
            );
        }

        let mut rng = ChaCha20Rng::seed_from_u64(314159);
        let n = 40usize;
        let mut coords = Vec::with_capacity(n * 2);
        for i in 0..n {
            if i < 4 {
                // Include exact duplicate site coordinates to test co-location gating in tiles.
                coords.push(35.0);
                coords.push(-100.0);
            } else {
                coords.push(rng.gen_range(-89.9..89.9));
                coords.push(rng.gen_range(-180.0..180.0));
            }
        }
        let points: Vec<_> = coords
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| GeographicPoint::new(c[0], c[1]).unwrap())
            .collect();
        for i in 0..points.len() {
            for j in i..points.len() {
                let fast = points[i].half_angle(points[j]);
                assert_eq!(fast, points[j].half_angle(points[i]));
                let exact = points[i].half_angle_haversine(points[j]);
                if exact > 0.0 {
                    let rel = (fast - exact).abs() / exact;
                    assert!(rel < 1e-13, "random pair ({i},{j}) rel={rel}");
                } else {
                    assert_eq!(fast, 0.0);
                }
            }
        }

        for allow_cache in [true, false] {
            let geom_geo =
                UnitDiameterGeometry::new(&coords, n, 2, Metric::GreatCircleLatLon, allow_cache)
                    .unwrap();
            let mut tile = vec![0.0; 15 * 17];
            geom_geo.fill_tile_norm(5, 11, 15, 17, &mut tile);
            for r in 0..15 {
                for c in 0..17 {
                    let diff = (tile[r * 17 + c] - geom_geo.dist_norm(5 + r, 11 + c)).abs();
                    assert!(diff < 1e-15, "geo tile diff={diff}");
                }
            }

            let geom_euc =
                UnitDiameterGeometry::new(&coords, n, 2, Metric::Euclidean, allow_cache).unwrap();
            geom_euc.fill_tile_norm(5, 11, 15, 17, &mut tile);
            for r in 0..15 {
                for c in 0..17 {
                    let diff = (tile[r * 17 + c] - geom_euc.dist_norm(5 + r, 11 + c)).abs();
                    assert!(diff < 1e-15, "euc tile diff={diff}");
                }
            }
        }

        // Tiny-diameter geographic coordinates where `multiplier / diameter` overflows f64::MAX
        // must still produce finite normalized tiles matching `dist_norm`.
        let tiny_geo = [0.0, 0.0, 1e-307, 0.0, 0.0, 1e-307];
        let geom_tiny =
            UnitDiameterGeometry::new(&tiny_geo, 3, 2, Metric::GreatCircleLatLon, false).unwrap();
        let mut tiny_tile = vec![0.0; 9];
        geom_tiny.fill_tile_norm(0, 0, 3, 3, &mut tiny_tile);
        assert!(tiny_tile.iter().all(|v| v.is_finite()));
        assert!((tiny_tile[1] - geom_tiny.dist_norm(0, 1)).abs() < 1e-15);
        assert!((tiny_tile[5] - 1.0).abs() < 1e-12);
    }
}
