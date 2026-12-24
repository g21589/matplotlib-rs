//! The path of a `FancyArrowPatch` between two points, for the connection
//! style "arc3" and the arrow styles made of a line with heads ("-", "->",
//! "<|-|>", ...), without patches to clip to: what
//! `ConnectionStyle._Base.__call__` and `ArrowStyle._Curve.transmute` of
//! matplotlib's `patches.py` compute, with the same floating-point operations.

const MOVETO: u8 = 1;
const LINETO: u8 = 2;
const CURVE3: u8 = 3;
const CLOSEPOLY: u8 = 79;

/// The tolerance of `split_bezier_intersecting_with_closedpath`.
const TOLERANCE: f64 = 0.01;

type Point = [f64; 2];

pub struct Arrow {
    pub from: Point,
    pub to: Point,
    /// `Arc3.rad`
    pub rad: f64,
    pub shrink: [f64; 2],
    /// `_Curve.head_length` and `head_width`
    pub head: [f64; 2],
    pub mutation_size: f64,
    pub linewidth: f64,
    pub aspect: f64,
    /// the heads at the start and the end, and whether they are filled
    pub heads: [Option<bool>; 2],
}

/// A path with its codes, and whether it is to be filled.
pub struct Part {
    pub vertices: Vec<Point>,
    pub codes: Vec<u8>,
    pub filled: bool,
}

/// A circle to shrink the path by.  Matplotlib evaluates the points it looks
/// at with BLAS and `pow`, so they may differ from ours in the last bits:
/// `None` is returned where that might matter.
struct Circle {
    center: Point,
    r: f64,
    margin: f64,
}

impl Circle {
    fn contains(&self, p: Point) -> Option<bool> {
        let d = (p[0] - self.center[0]).hypot(p[1] - self.center[1]);
        ((d - self.r).abs() > self.margin).then_some(d < self.r)
    }
}

fn curve_point(c: &[Point; 3], t: f64) -> Point {
    let s = 1.0 - t;
    std::array::from_fn(|k| s * s * c[0][k] + 2.0 * s * t * c[1][k] + t * t * c[2][k])
}

/// `split_de_casteljau`
fn split(c: &[Point; 3], t: f64) -> ([Point; 3], [Point; 3]) {
    let mix = |a: Point, b: Point| -> Point { std::array::from_fn(|k| a[k] * (1.0 - t) + b[k] * t) };
    let (a, b) = (mix(c[0], c[1]), mix(c[1], c[2]));
    let m = mix(a, b);
    ([c[0], a, m], [m, b, c[2]])
}

/// `split_path_inout`: the two parts of the curve, divided where it crosses
/// the circle; `Some(None)` if it doesn't.
#[allow(clippy::type_complexity)]
fn split_at(c: &[Point; 3], circle: &Circle) -> Option<Option<([Point; 3], [Point; 3])>> {
    let start_inside = circle.contains(c[0])?;
    if circle.contains(c[2])? == start_inside {
        return Some(None);
    }
    // (find_bezier_t_intersecting_with_closedpath)
    let (mut t0, mut t1) = (0.0, 1.0);
    let (mut start, mut end) = (c[0], c[2]);
    loop {
        let distance = (start[0] - end[0]).hypot(start[1] - end[1]);
        if (distance - TOLERANCE).abs() <= circle.margin {
            return None;
        }
        if distance < TOLERANCE {
            break;
        }
        let middle_t = 0.5 * (t0 + t1);
        let middle = curve_point(c, middle_t);
        if circle.contains(middle)? != start_inside {
            t1 = middle_t;
            end = middle;
        } else {
            t0 = middle_t;
            start = middle;
        }
    }
    Some(Some(split(c, (t0 + t1) / 2.0)))
}

/// `_get_arrow_wedge`: the head at (x1, y1) of a line from (x0, y0), and how
/// far to move the end of the line.
fn wedge([x0, y0]: Point, [x1, y1]: Point, head_dist: f64, cos_t: f64, sin_t: f64, linewidth: f64) -> ([Point; 3], Point) {
    let (dx, dy) = (x0 - x1, y0 - y1);
    let mut distance = dx.hypot(dy);
    let pad = 0.5 * linewidth / sin_t;
    if distance == 0.0 {
        distance = 1.0;
    }
    let (ddx, ddy) = (pad * dx / distance, pad * dy / distance);
    let (dx, dy) = (dx / distance * head_dist, dy / distance * head_dist);
    let (dx1, dy1) = (cos_t * dx + sin_t * dy, -sin_t * dx + cos_t * dy);
    let (dx2, dy2) = (cos_t * dx - sin_t * dy, sin_t * dx + cos_t * dy);
    let points = [[x1 + ddx + dx1, y1 + ddy + dy1], [x1 + ddx, y1 + ddy], [x1 + ddx + dx2, y1 + ddy + dy2]];
    (points, [ddx, ddy])
}

/// The paths of the line and of the heads; None where the result isn't sure
/// to be that of matplotlib.
pub fn arrow_parts(a: &Arrow) -> Option<Vec<Part>> {
    // Arc3.connect
    let ([x1, y1], [x2, y2]) = (a.from, a.to);
    let (x12, y12) = ((x1 + x2) / 2.0, (y1 + y2) / 2.0);
    let (dx, dy) = (x2 - x1, y2 - y1);
    let mut curve = [a.from, [x12 + a.rad * dy, y12 - a.rad * dx], a.to];
    let largest = curve.iter().flatten().fold(0.0f64, |m, v| m.max(v.abs()));
    if !(curve.iter().flatten().all(|v| v.is_finite()) && largest < 1e6 && a.aspect.is_finite() && a.aspect != 0.0) {
        return None;
    }

    // _clip, by the circles around the ends
    let margin = 1e-10 * (largest + 1.0);
    let circles = [0, 1].map(|i| Circle { center: curve[2 * i], r: a.shrink[i], margin });
    for (i, circle) in circles.iter().enumerate() {
        if circle.r != 0.0 {
            if circle.r < 0.0 {
                return None;
            }
            if let Some((before, after)) = split_at(&curve, circle)? {
                curve = if i == 0 { after } else { before };
            }
        }
    }

    // ArrowStyle._Base.__call__ and _Curve.transmute
    let squeezed = curve.map(|[x, y]| [x / 1.0, y / a.aspect]);
    let [p0, p1, p2] = squeezed;
    let (length, width) = (a.head[0] * a.mutation_size, a.head[1] * a.mutation_size);
    let head_dist = length.hypot(width);
    let (cos_t, sin_t) = (length / head_dist, width / head_dist);
    let ends = [(p1, p0), (p1, p2)];
    let mut heads: [Option<([Point; 3], bool)>; 2] = [None, None];
    let mut moved = [[0.0; 2]; 2];
    for i in 0..2 {
        // (without room for an arrow and a line, there is no arrow)
        if let (Some(filled), true) = (a.heads[i], ends[i].0 != ends[i].1) {
            if !(sin_t != 0.0 && cos_t.is_finite() && sin_t.is_finite()) {
                return None;
            }
            let (points, by) = wedge(ends[i].0, ends[i].1, head_dist, cos_t, sin_t, a.linewidth);
            heads[i] = Some((points, filled));
            moved[i] = by;
        }
    }
    let line = vec![[p0[0] + moved[0][0], p0[1] + moved[0][1]], p1, [p2[0] + moved[1][0], p2[1] + moved[1][1]]];
    let mut parts = vec![Part { vertices: line, codes: vec![MOVETO, CURVE3, CURVE3], filled: false }];
    for (points, filled) in heads.into_iter().flatten() {
        let (mut vertices, mut codes) = (points.to_vec(), vec![MOVETO, LINETO, LINETO]);
        if filled {
            vertices.push([0.0, 0.0]);
            codes.push(CLOSEPOLY);
        }
        parts.push(Part { vertices, codes, filled });
    }
    for part in &mut parts {
        for v in &mut part.vertices {
            v[1] *= a.aspect;
        }
    }
    Some(parts)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arrow() -> Arrow {
        Arrow {
            from: [10.0, 20.0],
            to: [110.0, 20.0],
            rad: 0.0,
            shrink: [2.0, 3.0],
            head: [0.4, 0.2],
            mutation_size: 10.0,
            linewidth: 0.0,
            aspect: 1.0,
            heads: [None, Some(true)],
        }
    }

    #[test]
    fn the_line_is_shrunk_and_has_a_head() {
        let parts = arrow_parts(&arrow()).unwrap();
        assert_eq!(parts.len(), 2);
        let line = &parts[0].vertices;
        assert!((line[0][0] - 12.0).abs() < TOLERANCE && (line[2][0] - 107.0).abs() < TOLERANCE);
        assert_eq!(parts[1].codes, [MOVETO, LINETO, LINETO, CLOSEPOLY]);
        assert!(parts[1].filled && !parts[0].filled);
        assert_eq!(parts[1].vertices[1], line[2]);
    }

    #[test]
    fn doubtful_cases_are_left_to_the_caller() {
        // (the end is on the circle around the start)
        assert!(arrow_parts(&Arrow { to: [12.0, 20.0], ..arrow() }).is_none());
        assert!(arrow_parts(&Arrow { to: [f64::NAN, 20.0], ..arrow() }).is_none());
        assert!(arrow_parts(&Arrow { head: [0.4, 0.0], ..arrow() }).is_none());
        // no room for shrinking: the line is kept
        let parts = arrow_parts(&Arrow { to: [11.0, 20.0], heads: [None; 2], ..arrow() }).unwrap();
        assert_eq!(parts[0].vertices, [[10.0, 20.0], [10.5, 20.0], [11.0, 20.0]]);
    }
}
