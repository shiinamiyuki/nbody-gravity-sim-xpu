use rayon::prelude::*;

use crate::types::{Particles, Vec3};

/// Sentinel value representing an absent octree child.
pub const NO_CHILD: u32 = u32::MAX;

/// Default maximum octree depth (prevents infinite recursion on coincident particles).
pub const DEFAULT_MAX_DEPTH: u32 = 32;

/// Worst-case DFS traversal stack capacity for `DEFAULT_MAX_DEPTH`
/// (`7 * (DEFAULT_MAX_DEPTH - 1) + 8`, rounded up with margin).
pub const MAX_TRAVERSAL_STACK: usize = 7 * DEFAULT_MAX_DEPTH as usize + 8;

/// Threshold above which `Octree::build` uses Rayon parallelism.
const PARALLEL_BUILD_THRESHOLD: usize = 16_384;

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
        let (min_x, min_y, min_z, max_x, max_y, max_z) = if n >= PARALLEL_BUILD_THRESHOLD {
            (0..n)
                .into_par_iter()
                .chunks(4096)
                .map(|chunk| {
                    let mut lx0 = f64::INFINITY;
                    let mut ly0 = f64::INFINITY;
                    let mut lz0 = f64::INFINITY;
                    let mut lx1 = f64::NEG_INFINITY;
                    let mut ly1 = f64::NEG_INFINITY;
                    let mut lz1 = f64::NEG_INFINITY;
                    for i in chunk {
                        lx0 = lx0.min(particles.x[i]);
                        ly0 = ly0.min(particles.y[i]);
                        lz0 = lz0.min(particles.z[i]);
                        lx1 = lx1.max(particles.x[i]);
                        ly1 = ly1.max(particles.y[i]);
                        lz1 = lz1.max(particles.z[i]);
                    }
                    (lx0, ly0, lz0, lx1, ly1, lz1)
                })
                .reduce(
                    || {
                        (
                            f64::INFINITY,
                            f64::INFINITY,
                            f64::INFINITY,
                            f64::NEG_INFINITY,
                            f64::NEG_INFINITY,
                            f64::NEG_INFINITY,
                        )
                    },
                    |a, b| {
                        (
                            a.0.min(b.0),
                            a.1.min(b.1),
                            a.2.min(b.2),
                            a.3.max(b.3),
                            a.4.max(b.4),
                            a.5.max(b.5),
                        )
                    },
                )
        } else {
            let mut lx0 = f64::INFINITY;
            let mut ly0 = f64::INFINITY;
            let mut lz0 = f64::INFINITY;
            let mut lx1 = f64::NEG_INFINITY;
            let mut ly1 = f64::NEG_INFINITY;
            let mut lz1 = f64::NEG_INFINITY;
            for i in 0..n {
                lx0 = lx0.min(particles.x[i]);
                ly0 = ly0.min(particles.y[i]);
                lz0 = lz0.min(particles.z[i]);
                lx1 = lx1.max(particles.x[i]);
                ly1 = ly1.max(particles.y[i]);
                lz1 = lz1.max(particles.z[i]);
            }
            (lx0, ly0, lz0, lx1, ly1, lz1)
        };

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

        if n >= PARALLEL_BUILD_THRESHOLD && n > max_leaf_size {
            build_root_parallel(
                &mut nodes,
                &mut perm,
                &mut scratch,
                particles,
                center,
                half_size,
                max_leaf_size,
                DEFAULT_MAX_DEPTH,
            );
        } else {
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
        }

        // Reorder particle positions and masses into contiguous tree order.
        let (x, y, z, mass) = if n >= PARALLEL_BUILD_THRESHOLD {
            let mut x = vec![0.0; n];
            let mut y = vec![0.0; n];
            let mut z = vec![0.0; n];
            let mut mass = vec![0.0; n];
            x.par_iter_mut()
                .zip(y.par_iter_mut())
                .zip(z.par_iter_mut())
                .zip(mass.par_iter_mut())
                .zip(perm.par_iter())
                .for_each(|((((ox, oy), oz), om), &orig_idx)| {
                    *ox = particles.x[orig_idx];
                    *oy = particles.y[orig_idx];
                    *oz = particles.z[orig_idx];
                    *om = particles.mass[orig_idx];
                });
            (x, y, z, mass)
        } else {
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
            (x, y, z, mass)
        };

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

/// Partition the root cell into octants and build each non-empty subtree in parallel,
/// preserving exact DFS pre-order node layout.
#[allow(clippy::too_many_arguments)]
fn build_root_parallel(
    nodes: &mut Vec<OctreeNode>,
    perm: &mut [usize],
    scratch: &mut [usize],
    particles: &Particles,
    center: Vec3,
    half_size: f64,
    max_leaf_size: usize,
    max_depth: u32,
) {
    let n = perm.len();
    nodes.push(OctreeNode {
        center,
        half_size,
        depth: 0,
        start: 0,
        end: n,
        subtree_end: 1,
        children: [NO_CHILD; 8],
        is_leaf: false,
        total_mass: 0.0,
        com: center,
        max_radius: 0.0,
    });

    let mut counts = [0usize; 8];
    let mut max_r2 = 0.0_f64;
    for &orig_idx in perm.iter() {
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
    let mut acc = 0usize;
    for oct in 0..8 {
        offsets[oct] = acc;
        acc += counts[oct];
    }

    let mut write_pos = offsets;
    for &orig_idx in perm.iter() {
        let px = particles.x[orig_idx];
        let py = particles.y[orig_idx];
        let pz = particles.z[orig_idx];
        let oct = ((px >= center.x) as usize)
            | (((py >= center.y) as usize) << 1)
            | (((pz >= center.z) as usize) << 2);
        scratch[write_pos[oct]] = orig_idx;
        write_pos[oct] += 1;
    }
    perm.copy_from_slice(scratch);

    struct OctantTask<'a> {
        oct: usize,
        start: usize,
        end: usize,
        child_center: Vec3,
        perm_slice: &'a mut [usize],
        scratch_slice: &'a mut [usize],
        sub_nodes: Vec<OctreeNode>,
    }

    let child_half = 0.5 * half_size;
    let mut tasks = Vec::with_capacity(8);
    let mut rest_perm = perm;
    let mut rest_scratch = scratch;
    let mut cursor = 0usize;

    for oct in 0..8 {
        let c = counts[oct];
        if c == 0 {
            continue;
        }
        let child_start = offsets[oct];
        let child_end = child_start + c;
        let skip = child_start - cursor;
        let (_, p_after) = rest_perm.split_at_mut(skip);
        let (p_mine, p_rem) = p_after.split_at_mut(c);
        rest_perm = p_rem;

        let (_, s_after) = rest_scratch.split_at_mut(skip);
        let (s_mine, s_rem) = s_after.split_at_mut(c);
        rest_scratch = s_rem;
        cursor = child_end;

        let child_center = Vec3::new(
            center.x + if (oct & 1) != 0 { child_half } else { -child_half },
            center.y + if (oct & 2) != 0 { child_half } else { -child_half },
            center.z + if (oct & 4) != 0 { child_half } else { -child_half },
        );
        tasks.push(OctantTask {
            oct,
            start: child_start,
            end: child_end,
            child_center,
            perm_slice: p_mine,
            scratch_slice: s_mine,
            sub_nodes: Vec::with_capacity((c / max_leaf_size).max(1) * 2 + 4),
        });
    }

    tasks.par_iter_mut().for_each(|task| {
        build_node_offset(
            &mut task.sub_nodes,
            task.perm_slice,
            task.scratch_slice,
            particles,
            task.start,
            task.end,
            task.child_center,
            child_half,
            1,
            max_leaf_size,
            max_depth,
        );
    });

    let mut children = [NO_CHILD; 8];
    let mut total_m = 0.0;
    let mut com_num = Vec3::ZERO;

    for mut task in tasks {
        let node_offset = nodes.len();
        children[task.oct] = node_offset as u32;

        let root_child = &task.sub_nodes[0];
        total_m += root_child.total_mass;
        com_num += root_child.com * root_child.total_mass;

        for node in &mut task.sub_nodes {
            node.subtree_end += node_offset;
            for c in &mut node.children {
                if *c != NO_CHILD {
                    *c += node_offset as u32;
                }
            }
        }
        nodes.append(&mut task.sub_nodes);
    }

    let subtree_end = nodes.len();
    let root = &mut nodes[0];
    root.children = children;
    root.total_mass = total_m;
    if total_m > 0.0 {
        root.com = com_num / total_m;
    }
    root.max_radius = max_r2.sqrt();
    root.subtree_end = subtree_end;
}

/// Wrapper around `build_node` where `perm` and `scratch` slices start at `global_start`.
#[allow(clippy::too_many_arguments)]
fn build_node_offset(
    nodes: &mut Vec<OctreeNode>,
    perm: &mut [usize],
    scratch: &mut [usize],
    particles: &Particles,
    global_start: usize,
    global_end: usize,
    center: Vec3,
    half_size: f64,
    depth: u32,
    max_leaf_size: usize,
    max_depth: u32,
) -> u32 {
    let node_idx = nodes.len();
    let count = global_end - global_start;
    let is_leaf = count <= max_leaf_size || depth >= max_depth;

    nodes.push(OctreeNode {
        center,
        half_size,
        depth,
        start: global_start,
        end: global_end,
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

        for &orig_idx in perm.iter() {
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

    let mut counts = [0usize; 8];
    let mut max_r2 = 0.0_f64;
    for &orig_idx in perm.iter() {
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

    let mut local_offsets = [0usize; 8];
    let mut acc = 0usize;
    for oct in 0..8 {
        local_offsets[oct] = acc;
        acc += counts[oct];
    }

    let mut write_pos = local_offsets;
    for &orig_idx in perm.iter() {
        let px = particles.x[orig_idx];
        let py = particles.y[orig_idx];
        let pz = particles.z[orig_idx];
        let oct = ((px >= center.x) as usize)
            | (((py >= center.y) as usize) << 1)
            | (((pz >= center.z) as usize) << 2);
        scratch[write_pos[oct]] = orig_idx;
        write_pos[oct] += 1;
    }
    perm.copy_from_slice(scratch);

    let child_half = 0.5 * half_size;
    let mut children = [NO_CHILD; 8];
    let mut total_m = 0.0;
    let mut com_num = Vec3::ZERO;

    for oct in 0..8 {
        let c = counts[oct];
        if c == 0 {
            continue;
        }
        let loc_start = local_offsets[oct];
        let loc_end = loc_start + c;
        let child_center = Vec3::new(
            center.x + if (oct & 1) != 0 { child_half } else { -child_half },
            center.y + if (oct & 2) != 0 { child_half } else { -child_half },
            center.z + if (oct & 4) != 0 { child_half } else { -child_half },
        );

        let child_idx = build_node_offset(
            nodes,
            &mut perm[loc_start..loc_end],
            &mut scratch[loc_start..loc_end],
            particles,
            global_start + loc_start,
            global_start + loc_end,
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
