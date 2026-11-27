use crate::types::{Particles, Vec3};

/// Sentinel value representing an absent octree child.
pub const NO_CHILD: u32 = u32::MAX;

/// Default maximum octree depth (prevents infinite recursion on coincident particles).
pub const DEFAULT_MAX_DEPTH: u32 = 32;

/// Single node in a flat, DFS pre-order 3D octree.
///
/// Because nodes are stored in DFS pre-order:
/// - All descendants of node `idx` lie in the contiguous slice `nodes[idx..node.subtree_end]`.
/// - All particles in node `idx` lie in the contiguous range `node.start..node.end` of the
///   reordered SoA particle arrays (`Octree::x`, `y`, `z`, `mass`).
#[derive(Debug, Clone)]
pub struct OctreeNode {
    /// Geometric center of this cubic cell.
    pub center: Vec3,
    /// Half of the cell's side length (full side length = `2 * half_size`).
    pub half_size: f64,
    /// Depth from root (`0` at root).
    pub depth: u32,
    /// Inclusive start index of this node's particles in tree-reordered arrays.
    pub start: usize,
    /// Exclusive end index of this node's particles in tree-reordered arrays.
    pub end: usize,
    /// Exclusive end index of this node's DFS subtree in `Octree::nodes`.
    pub subtree_end: usize,
    /// Child node indices for octants `0..8`, or `NO_CHILD` if empty.
    pub children: [u32; 8],
    /// Whether this node is a leaf.
    pub is_leaf: bool,
    /// Total mass of all particles contained in this node.
    pub total_mass: f64,
    /// Center of mass of all particles contained in this node (used by Barnes-Hut).
    pub com: Vec3,
    /// Tight bounding radius: `max_{i in start..end} |r_i - center|` (used by FMM MAC).
    pub max_radius: f64,
}

impl OctreeNode {
    #[inline]
    pub fn count(&self) -> usize {
        self.end - self.start
    }

    #[inline]
    pub fn size(&self) -> f64 {
        2.0 * self.half_size
    }
}

/// Cache-friendly, flat-array adaptive 3D octree shared by Barnes-Hut and FMM.
#[derive(Debug, Clone)]
pub struct Octree {
    pub nodes: Vec<OctreeNode>,
    /// Node indices grouped by tree depth (`levels[d]` contains all nodes at depth `d`).
    pub levels: Vec<Vec<u32>>,
    /// Indices of all leaf nodes.
    pub leaves: Vec<u32>,
    /// Mapping from tree-ordered particle index -> original particle index.
    pub perm: Vec<usize>,
    /// Tree-ordered SoA particle positions and masses.
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub z: Vec<f64>,
    pub mass: Vec<f64>,
}

impl Octree {
    /// Build an adaptive 3D octree from `particles`.
    ///
    /// Cells with more than `max_leaf_size` particles are recursively subdivided up to
    /// `DEFAULT_MAX_DEPTH`.
    pub fn build(particles: &Particles, max_leaf_size: usize) -> Self {
        let n = particles.len();
        let max_leaf_size = max_leaf_size.max(1);

        if n == 0 {
            return Self {
                nodes: Vec::new(),
                levels: Vec::new(),
                leaves: Vec::new(),
                perm: Vec::new(),
                x: Vec::new(),
                y: Vec::new(),
                z: Vec::new(),
                mass: Vec::new(),
            };
        }

        // Compute cubic bounding box enclosing all particles.
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut min_z = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        let mut max_z = f64::NEG_INFINITY;

        for i in 0..n {
            min_x = min_x.min(particles.x[i]);
            min_y = min_y.min(particles.y[i]);
            min_z = min_z.min(particles.z[i]);
            max_x = max_x.max(particles.x[i]);
            max_y = max_y.max(particles.y[i]);
            max_z = max_z.max(particles.z[i]);
        }

        let center = Vec3::new(
            0.5 * (min_x + max_x),
            0.5 * (min_y + max_y),
            0.5 * (min_z + max_z),
        );
        let span = (max_x - min_x)
            .max(max_y - min_y)
            .max(max_z - min_z);
        // Pad slightly so boundary particles fall cleanly inside the root cube.
        let half_size = (0.5 * span).max(1e-12) * (1.0 + 1e-6);

        let mut perm: Vec<usize> = (0..n).collect();
        let mut scratch = vec![0usize; n];
        let mut nodes = Vec::with_capacity((n / max_leaf_size).max(1) * 2 + 8);

        build_node(
            &mut nodes,
            &mut perm,
            &mut scratch,
            particles,
            0,
            n,
            center,
            half_size,
            0,
            max_leaf_size,
            DEFAULT_MAX_DEPTH,
        );

        // Reorder particle positions and masses into contiguous tree order.
        let mut x = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        let mut z = Vec::with_capacity(n);
        let mut mass = Vec::with_capacity(n);
        for &orig_idx in &perm {
            x.push(particles.x[orig_idx]);
            y.push(particles.y[orig_idx]);
            z.push(particles.z[orig_idx]);
            mass.push(particles.mass[orig_idx]);
        }

        // Index nodes by depth and collect leaves.
        let max_depth = nodes.iter().map(|node| node.depth as usize).max().unwrap_or(0);
        let mut levels = vec![Vec::new(); max_depth + 1];
        let mut leaves = Vec::new();
        for (idx, node) in nodes.iter().enumerate() {
            let idx_u32 = idx as u32;
            levels[node.depth as usize].push(idx_u32);
            if node.is_leaf {
                leaves.push(idx_u32);
            }
        }

        Self {
            nodes,
            levels,
            leaves,
            perm,
            x,
            y,
            z,
            mass,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }
}

#[allow(clippy::too_many_arguments)]
fn build_node(
    nodes: &mut Vec<OctreeNode>,
    perm: &mut [usize],
    scratch: &mut [usize],
    particles: &Particles,
    start: usize,
    end: usize,
    center: Vec3,
    half_size: f64,
    depth: u32,
    max_leaf_size: usize,
    max_depth: u32,
) -> u32 {
    let node_idx = nodes.len();
    let count = end - start;
    let is_leaf = count <= max_leaf_size || depth >= max_depth;

    nodes.push(OctreeNode {
        center,
        half_size,
        depth,
        start,
        end,
        subtree_end: node_idx + 1,
        children: [NO_CHILD; 8],
        is_leaf,
        total_mass: 0.0,
        com: center,
        max_radius: 0.0,
    });

    if is_leaf {
        let mut total_m = 0.0;
        let mut cx = 0.0;
        let mut cy = 0.0;
        let mut cz = 0.0;
        let mut max_r2 = 0.0_f64;

        for &orig_idx in &perm[start..end] {
            let px = particles.x[orig_idx];
            let py = particles.y[orig_idx];
            let pz = particles.z[orig_idx];
            let m = particles.mass[orig_idx];

            total_m += m;
            cx += m * px;
            cy += m * py;
            cz += m * pz;

            let dx = px - center.x;
            let dy = py - center.y;
            let dz = pz - center.z;
            max_r2 = max_r2.max(dx * dx + dy * dy + dz * dz);
        }

        let subtree_end = nodes.len();
        let node = &mut nodes[node_idx];
        node.total_mass = total_m;
        if total_m > 0.0 {
            let inv_m = 1.0 / total_m;
            node.com = Vec3::new(cx * inv_m, cy * inv_m, cz * inv_m);
        }
        node.max_radius = max_r2.sqrt();
        node.subtree_end = subtree_end;
        return node_idx as u32;
    }

    // Counting sort particles into 8 octants and simultaneously compute tight `max_radius`.
    let mut counts = [0usize; 8];
    let mut max_r2 = 0.0_f64;
    for &orig_idx in &perm[start..end] {
        let px = particles.x[orig_idx];
        let py = particles.y[orig_idx];
        let pz = particles.z[orig_idx];

        let dx = px - center.x;
        let dy = py - center.y;
        let dz = pz - center.z;
        max_r2 = max_r2.max(dx * dx + dy * dy + dz * dz);

        let oct = ((px >= center.x) as usize)
            | (((py >= center.y) as usize) << 1)
            | (((pz >= center.z) as usize) << 2);
        counts[oct] += 1;
    }

    let mut offsets = [0usize; 8];
    let mut acc = start;
    for oct in 0..8 {
        offsets[oct] = acc;
        acc += counts[oct];
    }

    let mut write_pos = offsets;
    for &orig_idx in &perm[start..end] {
        let px = particles.x[orig_idx];
        let py = particles.y[orig_idx];
        let pz = particles.z[orig_idx];
        let oct = ((px >= center.x) as usize)
            | (((py >= center.y) as usize) << 1)
            | (((pz >= center.z) as usize) << 2);
        scratch[write_pos[oct]] = orig_idx;
        write_pos[oct] += 1;
    }
    perm[start..end].copy_from_slice(&scratch[start..end]);

    // Recursively construct non-empty children in DFS pre-order.
    let child_half = 0.5 * half_size;
    let mut children = [NO_CHILD; 8];
    let mut total_m = 0.0;
    let mut com_num = Vec3::ZERO;

    for oct in 0..8 {
        let c = counts[oct];
        if c == 0 {
            continue;
        }
        let child_start = offsets[oct];
        let child_end = child_start + c;
        let child_center = Vec3::new(
            center.x + if (oct & 1) != 0 { child_half } else { -child_half },
            center.y + if (oct & 2) != 0 { child_half } else { -child_half },
            center.z + if (oct & 4) != 0 { child_half } else { -child_half },
        );

        let child_idx = build_node(
            nodes,
            perm,
            scratch,
            particles,
            child_start,
            child_end,
            child_center,
            child_half,
            depth + 1,
            max_leaf_size,
            max_depth,
        );
        children[oct] = child_idx;

        let child = &nodes[child_idx as usize];
        total_m += child.total_mass;
        com_num += child.com * child.total_mass;
    }

    let subtree_end = nodes.len();
    let node = &mut nodes[node_idx];
    node.children = children;
    node.total_mass = total_m;
    if total_m > 0.0 {
        node.com = com_num / total_m;
    }
    node.max_radius = max_r2.sqrt();
    node.subtree_end = subtree_end;

    node_idx as u32
}
