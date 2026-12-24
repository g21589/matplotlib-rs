//! The integration of the streamlines of `streamplot` (`_get_integrator`,
//! `_integrate_rk12`, `StreamMask` and `_gen_starting_points` of
//! matplotlib's `streamplot.py`), with the same floating-point operations in
//! the same order, so that the vertices are the same to the last bit.

use std::hint::black_box;

/// The velocities (in grid coordinates) and the speed (in axes coordinates)
/// at the points of a (`ny`, `nx`) grid, row by row; `mask`: whether they are
/// masked (empty: none is).
pub struct Field<'a> {
    pub u: &'a [f64],
    pub v: &'a [f64],
    pub speed: &'a [f64],
    pub mask: &'a [bool],
    pub nx: usize,
    pub ny: usize,
}

/// The arguments of `streamplot` for the integration.
pub struct Options {
    /// the size of the `StreamMask`
    pub mask_nx: usize,
    pub mask_ny: usize,
    pub minlength: f64,
    pub maxlength: f64,
    pub backward: bool,
    pub forward: bool,
    pub broken: bool,
    pub step_scale: f64,
    pub error_scale: f64,
}

/// Why the velocity isn't known at a point.
enum Stop {
    OutOfBounds,
    /// the field vanishes or is masked
    Terminate,
}

impl Field<'_> {
    fn within(&self, x: f64, y: f64) -> bool {
        0.0 <= x && x <= (self.nx - 1) as f64 && 0.0 <= y && y <= (self.ny - 1) as f64
    }

    /// `forward_time` (or `backward_time`) at a point.
    fn direction(&self, xi: f64, yi: f64, backward: bool) -> Result<(f64, f64), Stop> {
        if !self.within(xi, yi) {
            return Err(Stop::OutOfBounds);
        }
        // (interpgrid)
        let (x, y) = (xi as usize, yi as usize);
        let xn = if x == self.nx - 1 { x } else { x + 1 };
        let yn = if y == self.ny - 1 { y } else { y + 1 };
        let at = [y * self.nx + x, y * self.nx + xn, yn * self.nx + x, yn * self.nx + xn];
        if !self.mask.is_empty() && at.iter().any(|&i| self.mask[i]) {
            return Err(Stop::Terminate);
        }
        let (xt, yt) = (xi - x as f64, yi - y as f64);
        let interpolate = |a: &[f64]| {
            let a0 = a[at[0]] * (1.0 - xt) + a[at[1]] * xt;
            let a1 = a[at[2]] * (1.0 - xt) + a[at[3]] * xt;
            a0 * (1.0 - yt) + a1 * yt
        };
        let ds_dt = interpolate(self.speed);
        if ds_dt == 0.0 {
            return Err(Stop::Terminate);
        }
        let dt_ds = 1.0 / ds_dt;
        let (dx, dy) = (interpolate(self.u) * dt_ds, interpolate(self.v) * dt_ds);
        Ok(if backward { (-dx, -dy) } else { (dx, dy) })
    }
}

/// The cells crossed by streamlines (`StreamMask`), with the conversion from
/// the grid of the field to these.
struct Cells {
    filled: Vec<bool>,
    nx: usize,
    x_grid2mask: f64,
    y_grid2mask: f64,
    current: Option<(usize, usize)>,
    /// the cells the current streamline filled
    trajectory: Vec<usize>,
}

impl Cells {
    fn cell(&self, x: f64, y: f64) -> (usize, usize) {
        ((x * self.x_grid2mask).round_ties_even() as usize, (y * self.y_grid2mask).round_ties_even() as usize)
    }

    /// `_update_trajectory`: whether the streamline may go on.
    fn enter(&mut self, x: f64, y: f64, broken: bool) -> bool {
        let cell = self.cell(x, y);
        if self.current != Some(cell) {
            let i = cell.1 * self.nx + cell.0;
            if !self.filled[i] {
                self.trajectory.push(i);
                self.filled[i] = true;
                self.current = Some(cell);
            } else if broken {
                return false;
            }
        }
        true
    }
}

/// `min(a, b)` of Python.
fn py_min(a: f64, b: f64) -> f64 {
    if b < a {
        b
    } else {
        a
    }
}

/// `_integrate_rk12`: the length, with the points in *out*.
fn integrate_rk12(field: &Field, cells: &mut Cells, x0: f64, y0: f64, backward: bool, o: &Options, out: &mut Vec<[f64; 2]>) -> f64 {
    let maxerror = 0.003 * o.error_scale;
    let maxds = py_min(py_min(1.0 / o.mask_nx as f64, 1.0 / o.mask_ny as f64), 0.1) * o.step_scale;
    let (last_x, last_y) = ((field.nx - 1) as f64, (field.ny - 1) as f64);
    let mut ds = maxds;
    let mut total = 0.0;
    let (mut xi, mut yi) = (x0, y0);
    loop {
        let inside = field.within(xi, yi);
        if inside {
            out.push([xi, yi]);
        }
        let step = if inside {
            field.direction(xi, yi, backward).and_then(|(x, y)| {
                let (x2, y2) = field.direction(xi + ds * x, yi + ds * y, backward)?;
                Ok((x, y, x2, y2))
            })
        } else {
            Err(Stop::OutOfBounds)
        };
        let (k1x, k1y, k2x, k2y) = match step {
            Ok(k) => k,
            Err(Stop::Terminate) => break,
            Err(Stop::OutOfBounds) => {
                // (_euler_step: to the boundary)
                if let Some(&[xi, yi]) = out.last() {
                    let Ok((cx, cy)) = field.direction(xi, yi, backward) else { break };
                    let distance = |c: f64, at: f64, last: f64| {
                        if c == 0.0 {
                            f64::INFINITY
                        } else if c < 0.0 {
                            at / -c
                        } else {
                            (last - at) / c
                        }
                    };
                    let ds = py_min(distance(cx, xi, last_x), distance(cy, yi, last_y));
                    out.push([xi + cx * ds, yi + cy * ds]);
                    total += ds;
                }
                break;
            }
        };
        let (dx1, dy1) = (ds * k1x, ds * k1y);
        let (dx2, dy2) = (ds * 0.5 * (k1x + k2x), ds * 0.5 * (k1y + k2y));
        let error = ((dx2 - dx1) / last_x).hypot((dy2 - dy1) / last_y);
        if error < maxerror {
            xi += dx2;
            yi += dy2;
            if !field.within(xi, yi) || !cells.enter(xi, yi, o.broken) {
                break;
            }
            if total + ds > o.maxlength {
                break;
            }
            total += ds;
        }
        ds = if error == 0.0 {
            maxds
        } else {
            // (with `pow`, as NumPy: the compiler would make a constant power
            // of 0.5 a square root, which can differ in the last bit)
            py_min(maxds, 0.85 * ds * (maxerror / error).powf(black_box(0.5)))
        };
    }
    total
}

/// `_gen_starting_points`: a spiral from a corner inwards.
fn starting_points(nx: usize, ny: usize) -> Vec<(usize, usize)> {
    let (mut xfirst, mut yfirst, mut xlast, mut ylast) = (0i64, 1i64, nx as i64 - 1, ny as i64 - 1);
    let (mut x, mut y) = (0i64, 0i64);
    let mut direction = 0;
    let mut out = Vec::with_capacity(nx * ny);
    for _ in 0..nx * ny {
        out.push((x as usize, y as usize));
        match direction {
            0 => {
                x += 1;
                if x >= xlast {
                    xlast -= 1;
                    direction = 1;
                }
            }
            1 => {
                y += 1;
                if y >= ylast {
                    ylast -= 1;
                    direction = 2;
                }
            }
            2 => {
                x -= 1;
                if x <= xfirst {
                    xfirst += 1;
                    direction = 3;
                }
            }
            _ => {
                y -= 1;
                if y <= yfirst {
                    yfirst += 1;
                    direction = 0;
                }
            }
        }
    }
    out
}

/// The streamlines from the points *starts* of the grid, or, without these,
/// from every cell of the mask no streamline has crossed: their points, one
/// after the other, and where each ends.
pub fn streamlines(field: &Field, starts: Option<&[[f64; 2]]>, o: &Options) -> (Vec<[f64; 2]>, Vec<usize>) {
    let mut cells = Cells {
        filled: vec![false; o.mask_nx * o.mask_ny],
        nx: o.mask_nx,
        x_grid2mask: (o.mask_nx - 1) as f64 / (field.nx - 1) as f64,
        y_grid2mask: (o.mask_ny - 1) as f64 / (field.ny - 1) as f64,
        current: None,
        trajectory: Vec::new(),
    };
    let (mut points, mut ends) = (Vec::new(), Vec::new());
    let (mut before, mut after) = (Vec::new(), Vec::new());
    let mut add = |cells: &mut Cells, x0: f64, y0: f64| {
        cells.trajectory.clear();
        if !cells.enter(x0, y0, o.broken) {
            return;
        }
        let mut total = 0.0;
        before.clear();
        after.clear();
        if o.backward {
            total += integrate_rk12(field, cells, x0, y0, true, o, &mut before);
        }
        if o.forward {
            cells.current = Some(cells.cell(x0, y0));
            total += integrate_rk12(field, cells, x0, y0, false, o, &mut after);
        }
        if total > o.minlength {
            points.extend(before.iter().rev());
            points.extend(after.iter().skip(1));
            ends.push(points.len());
        } else {
            for &i in &cells.trajectory {
                cells.filled[i] = false;
            }
        }
    };
    match starts {
        Some(starts) => {
            for &[x, y] in starts {
                add(&mut cells, x, y);
            }
        }
        None => {
            let (x_mask2grid, y_mask2grid) = (1.0 / cells.x_grid2mask, 1.0 / cells.y_grid2mask);
            for (x, y) in starting_points(o.mask_nx, o.mask_ny) {
                if !cells.filled[y * o.mask_nx + x] {
                    add(&mut cells, x as f64 * x_mask2grid, y as f64 * y_mask2grid);
                }
            }
        }
    }
    (points, ends)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn starting_points_visit_every_cell_once() {
        for (nx, ny) in [(2, 2), (3, 5), (30, 30), (7, 4)] {
            let mut p = starting_points(nx, ny);
            assert_eq!(p[0], (0, 0));
            p.sort();
            p.dedup();
            assert_eq!(p.len(), nx * ny);
        }
    }

    #[test]
    fn a_uniform_field_gives_straight_lines() {
        let (nx, ny) = (11, 11);
        let (u, v) = (vec![1.0; nx * ny], vec![0.0; nx * ny]);
        let speed = vec![0.1; nx * ny];
        let field = Field { u: &u, v: &v, speed: &speed, mask: &[], nx, ny };
        let o = Options {
            mask_nx: 11,
            mask_ny: 11,
            minlength: 0.1,
            maxlength: 2.0,
            backward: true,
            forward: true,
            broken: true,
            step_scale: 1.0,
            error_scale: 1.0,
        };
        let (points, ends) = streamlines(&field, None, &o);
        assert_eq!(ends.len(), 11);
        assert_eq!(*ends.last().unwrap(), points.len());
        let mut first = 0;
        for &end in &ends {
            let line = &points[first..end];
            assert!(line.iter().all(|p| p[1] == line[0][1]));
            assert!(line.windows(2).all(|p| p[0][0] <= p[1][0]));
            assert_eq!((line[0][0], line[line.len() - 1][0]), (0.0, 10.0));
            first = end;
        }
    }
}
