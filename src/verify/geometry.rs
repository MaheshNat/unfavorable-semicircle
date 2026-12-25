//! Three-coordinate operations shared by the mesh verifiers.

pub(super) type Point = [f64; 3];

pub(super) fn add(a: Point, b: Point) -> Point {
    std::array::from_fn(|k| a[k] + b[k])
}

pub(super) fn sub(a: Point, b: Point) -> Point {
    std::array::from_fn(|k| a[k] - b[k])
}

pub(super) fn scale(a: Point, w: f64) -> Point {
    a.map(|x| x * w)
}

pub(super) fn dot(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(super) fn norm(a: Point) -> f64 {
    dot(a, a).sqrt()
}

pub(super) fn unit(a: Point) -> Point {
    let n = norm(a);
    if n == 0. {
        a
    } else {
        scale(a, n.recip())
    }
}
