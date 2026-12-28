pub const NODE_NAMES: [&str; 17] = [
    "S", "A", "B", "C", "D", "E", "F", "G", "H", "I", "T", "J", "K", "Z", "U", "V", "W",
];
pub const SOURCE: usize = 0;
pub const TARGET: usize = 10;
pub const DISTRACTORS: [usize; 4] = [13, 14, 15, 16];

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Graph {
    pub edges: Vec<(usize, usize)>,
    pub matrix_1_mask: u16,
    pub matrix_2_mask: u16,
    pub detour_source: usize,
}

impl Graph {
    pub fn new(matrix_1_mask: u16, matrix_2_mask: u16, detour_source: usize) -> Self {
        let mut edges = Vec::with_capacity(23);
        for node in 1..=3 {
            edges.push((SOURCE, node));
        }
        for bit in 0..9 {
            if matrix_1_mask & (1 << bit) != 0 {
                edges.push((1 + bit / 3, 4 + bit % 3));
            }
            if matrix_2_mask & (1 << bit) != 0 {
                edges.push((4 + bit / 3, 7 + bit % 3));
            }
        }
        for node in 7..=9 {
            edges.push((node, TARGET));
        }
        edges.extend([
            (detour_source, 11),
            (11, 12),
            (12, TARGET),
            (1, 13),
            (13, 14),
            (2, 16),
            (3, 15),
        ]);
        edges.sort_unstable();
        Self {
            edges,
            matrix_1_mask,
            matrix_2_mask,
            detour_source,
        }
    }

    pub fn canonical_bytes(&self) -> Vec<u8> {
        let mut output = String::new();
        for (from, to) in &self.edges {
            output.push_str(NODE_NAMES[*from]);
            output.push_str("->");
            output.push_str(NODE_NAMES[*to]);
            output.push('\n');
        }
        output.into_bytes()
    }

    pub fn edge_text(&self) -> Vec<String> {
        self.edges
            .iter()
            .map(|(from, to)| format!("{} -> {}", NODE_NAMES[*from], NODE_NAMES[*to]))
            .collect()
    }

    pub fn topological_order(&self) -> Vec<&'static str> {
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 10, 13, 14, 15, 16]
            .into_iter()
            .map(|index| NODE_NAMES[index])
            .collect()
    }

    pub fn matrix_masks() -> Vec<u16> {
        (0u16..(1 << 9))
            .filter(|mask| mask.count_ones() == 5 && rows_and_columns_nonempty(*mask))
            .collect()
    }

    pub fn is_dag(&self) -> bool {
        let mut indegree = [0usize; NODE_NAMES.len()];
        for (_, to) in &self.edges {
            indegree[*to] += 1;
        }
        let mut ready = (0..NODE_NAMES.len())
            .filter(|node| indegree[*node] == 0)
            .collect::<Vec<_>>();
        let mut visited = 0;
        while let Some(node) = ready.pop() {
            visited += 1;
            for (from, to) in &self.edges {
                if *from == node {
                    indegree[*to] -= 1;
                    if indegree[*to] == 0 {
                        ready.push(*to);
                    }
                }
            }
        }
        visited == NODE_NAMES.len()
    }
}

fn rows_and_columns_nonempty(mask: u16) -> bool {
    (0..3).all(|row| (0..3).any(|column| mask & (1 << (row * 3 + column)) != 0))
        && (0..3).all(|column| (0..3).any(|row| mask & (1 << (row * 3 + column)) != 0))
}
