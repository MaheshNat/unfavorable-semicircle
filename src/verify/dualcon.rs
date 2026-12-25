//! Visit indices of interior octree edges. A crossing emits a quad joining
//! the four incident cells. Only their componentwise lowest cell is stored.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Edge {
    pub axis: usize,
    pub low: [usize; 3],
}

impl Edge {
    /// Corner offsets cycle around the edge. The Y case uses (Z, X),
    /// preserving the handedness of the X and Z cases.
    pub fn ring(self) -> [[f64; 3]; 4] {
        let a = (self.axis + 1) % 3;
        let b = (self.axis + 2) % 3;
        let mut point = self.low.map(|i| i as f64 + 0.5);
        let first = point;
        point[b] += 1.;
        let second = point;
        point[a] += 1.;
        let third = point;
        point[b] -= 1.;
        [first, second, third, point]
    }

    pub fn center(self) -> [f64; 3] {
        let mut c = self.low.map(|x| x as f64 + 1.);
        c[self.axis] -= 0.5;
        c
    }

    pub fn morton(self) -> u32 {
        let mut code = 0;
        for bit in 0..7 {
            for (k, x) in self.low.iter().enumerate() {
                code |= ((x >> bit) & 1) << (3 * bit + 2 - k);
            }
        }
        (code * 3 + self.axis) as u32
    }
}

pub(super) struct Order {
    side: usize,
    ranks: Vec<u32>,
    count: u32,
}

impl Order {
    pub fn new(depth: usize) -> Self {
        let side = 1_usize << depth;
        let mut order = Self {
            side,
            ranks: vec![u32::MAX; 3 * side.pow(3)],
            count: 0,
        };
        order.cell([0; 3], side);
        order
    }

    fn index(
        &self,
        Edge {
            axis,
            low: [x, y, z],
        }: Edge,
    ) -> usize {
        ((axis * self.side + x) * self.side + y) * self.side + z
    }

    pub fn rank(&self, edge: Edge) -> Option<u32> {
        if edge.low.iter().any(|&x| x >= self.side) {
            return None;
        }
        let r = self.ranks[self.index(edge)];
        (r != u32::MAX).then_some(r)
    }

    // Children first, then the twelve internal quadrant faces, then
    // the three full axes through the center of this cube.
    fn cell(&mut self, origin: [usize; 3], s: usize) {
        if s == 1 {
            return;
        }
        let h = s / 2;
        for i in 0..8 {
            let child = std::array::from_fn(|k| origin[k] + ((i >> (2 - k)) & 1) * h);
            self.cell(child, h);
        }
        for axis in 0..3 {
            self.quadrants(origin, axis, h);
        }
        for axis in 0..3 {
            let mut low = origin.map(|x| x + h - 1);
            low[axis] = origin[axis];
            self.line(low, axis, s);
        }
    }

    fn quadrants(&mut self, origin: [usize; 3], axis: usize, h: usize) {
        for i in 0..4 {
            let mut low = origin;
            low[(axis + 1) % 3] += (i / 2) * h;
            low[(axis + 2) % 3] += (i % 2) * h;
            self.face(low, axis, h);
        }
    }

    // The plane divides two neighboring size-s cells along the normal.
    fn face(&mut self, mut origin: [usize; 3], normal: usize, s: usize) {
        if s == 1 {
            return;
        }
        let h = s / 2;
        origin[normal] += h;
        self.quadrants(origin, normal, h);
        for axis in 0..3 {
            if axis != normal {
                let mut low = origin;
                low[normal] += h - 1;
                low[3 - normal - axis] += h - 1;
                self.line(low, axis, s);
            }
        }
    }

    fn line(&mut self, mut low: [usize; 3], axis: usize, n: usize) {
        for _ in 0..n {
            let i = self.index(Edge { axis, low });
            self.ranks[i] = self.count;
            self.count += 1;
            low[axis] += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_interior_edge_has_one_rank() {
        for depth in [1, 2, 5, 6, 7] {
            let n = 1_usize << depth;
            let grid = Order::new(depth);
            let mut seen = vec![false; 3 * n * (n - 1) * (n - 1)];
            for axis in 0..3 {
                for i in 0..n {
                    for j in 0..n - 1 {
                        for k in 0..n - 1 {
                            let mut low = [i, j, k];
                            low.swap(0, axis);
                            if let Some(rank) = grid.rank(Edge { axis, low }) {
                                assert!(!seen[rank as usize]);
                                seen[rank as usize] = true;
                            }
                        }
                    }
                }
                assert!(grid
                    .rank(Edge {
                        axis,
                        low: [n - 1; 3]
                    })
                    .is_none());
            }
            assert!(seen.into_iter().all(|x| x));
        }
    }

    #[test]
    fn visit_children_before_shared_faces_and_center_lines() {
        let order = Order::new(2);
        let get = |axis, low| order.rank(Edge { axis, low });
        assert_eq!(get(0, [0, 0, 0]), Some(0));
        assert_eq!(get(0, [0, 0, 2]), Some(6));
        assert_eq!(get(1, [1, 0, 0]), Some(48));
        assert_eq!(get(2, [1, 1, 3]), Some(107));
    }
}
