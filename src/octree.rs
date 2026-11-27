use rayon::prelude::*;

use crate::types::{Particles, Vec3};

/// Sentinel value representing an absent octree child.
pub const NO_CHILD: u32 = u32::MAX;

/// Default maximum octree depth (prevents infinite recursion on coincident particles).
pub const DEFAULT_MAX_DEPTH: u32 = 32;

/// Maximum depth encoded by 63-bit 3D Morton codes (`3 * 21 = 63` bits).
const MORTON_MAX_DEPTH: u32 = 21;

/// Worst-case DFS traversal stack capacity for `DEFAULT_MAX_DEPTH`
/// (`7 * (DEFAULT_MAX_DEPTH - 1) + 8`, rounded up with margin).
pub const MAX_TRAVERSAL_STACK: usize = 7 * DEFAULT_MAX_DEPTH as usize + 8;

/// Threshold above which `Octree::build` uses parallel Morton-code construction.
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
    /// Tight bounding radius: `>= max_{i in start..end} |r_i - center|` (used by FMM MAC).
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

/// Spread lower 21 bits of `v` so each bit occupies positions `0, 3, 6, ..., 60`.
#[inline]
fn split_by_3(v: u32) -> u64 {
    let mut x = (v as u64) & 0x1f_ffff;
    x = (x | (x << 32)) & 0x001f_0000_0000_ffff;
    x = (x | (x << 16)) & 0x001f_0000_ff00_00ff;
    x = (x | (x << 8)) & 0x100f_00f0_0f00_f00f;
    x = (x | (x << 4)) & 0x10c3_0c30_c30c_30c3;
    x = (x | (x << 2)) & 0x1249_2492_4924_9249;
    x
}

/// Compute 63-bit 3D Morton (Z-order) code where bit-triplets from MSB to LSB match
/// exact octree octant indices `((x >= cx) | ((y >= cy) << 1) | ((z >= cz) << 2))`.
#[inline]
fn morton_3d(x: f64, y: f64, z: f64, min_x: f64, min_y: f64, min_z: f64, inv_size: f64) -> u64 {
    const MAX_COORD: f64 = ((1u32 << MORTON_MAX_DEPTH) - 1) as f64;
    const SCALE: f64 = (1u32 << MORTON_MAX_DEPTH) as f64;
    let ix = (((x - min_x) * inv_size) * SCALE).clamp(0.0, MAX_COORD) as u32;
    let iy = (((y - min_y) * inv_size) * SCALE).clamp(0.0, MAX_COORD) as u32;
    let iz = (((z - min_z) * inv_size) * SCALE).clamp(0.0, MAX_COORD) as u32;
    split_by_3(ix) | (split_by_3(iy) << 1) | (split_by_3(iz) << 2)
}

#[derive(Clone, Copy)]
struct Aabb {
    min: Vec3,
    max: Vec3,
}

impl Aabb {
    const EMPTY: Self = Self {
        min: Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY),
        max: Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY),
    };

    #[inline]
    fn include_point(&mut self, x: f64, y: f64, z: f64) {
        self.min.x = self.min.x.min(x);
        self.min.y = self.min.y.min(y);
        self.min.z = self.min.z.min(z);
        self.max.x = self.max.x.max(x);
        self.max.y = self.max.y.max(y);
        self.max.z = self.max.z.max(z);
    }

    #[inline]
    fn merge(&mut self, other: Self) {
        self.min.x = self.min.x.min(other.min.x);
        self.min.y = self.min.y.min(other.min.y);
        self.min.z = self.min.z.min(other.min.z);
        self.max.x = self.max.x.max(other.max.x);
        self.max.y = self.max.y.max(other.max.y);
        self.max.z = self.max.z.max(other.max.z);
    }

    #[inline]
    fn max_dist_from(&self, c: Vec3) -> f64 {
        let dx = (c.x - self.min.x).abs().max((self.max.x - c.x).abs());
        let dy = (c.y - self.min.y).abs().max((self.max.y - c.y).abs());
        let dz = (c.z - self.min.z).abs().max((self.max.z - c.z).abs());
        (dx * dx + dy * dy + dz * dz).sqrt()
    }
}

impl Octree {
    /// Build an adaptive 3D octree from `particles`.
    ///
    /// Cells with more than `max_leaf_size` particles are recursively subdivided up to
    /// `DEFAULT_MAX_DEPTH`. Large inputs (`N >= 16_384`) use parallel 63-bit Morton-code
    /// sorting to eliminate random memory traffic across tree levels.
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
        let span = (max_x - min_x).max(max_y - min_y).max(max_z - min_z);
        // Pad slightly so boundary particles fall cleanly inside the root cube.
        let half_size = (0.5 * span).max(1e-12) * (1.0 + 1e-6);

        if n >= PARALLEL_BUILD_THRESHOLD && n > max_leaf_size {
            return build_morton_parallel(particles, center, half_size, max_leaf_size);
        }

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

        finalize_octree(nodes, perm, x, y, z, mass)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }
}

fn finalize_octree(
    nodes: Vec<OctreeNode>,
    perm: Vec<usize>,
    x: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
    mass: Vec<f64>,
) -> Octree {
    let max_depth = nodes.iter().map(|node| node.depth as usize).max().unwrap_or(0);
    let mut levels = vec![Vec::new(); max_depth + 1];
    let mut leaves = Vec::with_capacity(nodes.len() / 2 + 1);
    for (idx, node) in nodes.iter().enumerate() {
        let idx_u32 = idx as u32;
        levels[node.depth as usize].push(idx_u32);
        if node.is_leaf {
            leaves.push(idx_u32);
        }
    }

    Octree {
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

/// Parallel 63-bit Morton-code octree construction:
/// 1. Encode all particles to 63-bit Z-order keys in parallel.
/// 2. Parallel 64-way MSD radix bucketing + per-bucket sort (O(N) cache-friendly).
/// 3. Single parallel gather into contiguous tree-ordered SoA arrays.
/// 4. Multi-level parallel recursive tree construction via binary search on sorted codes.
fn build_morton_parallel(
    particles: &Particles,
    center: Vec3,
    half_size: f64,
    max_leaf_size: usize,
) -> Octree {
    let n = particles.len();
    let root_min_x = center.x - half_size;
    let root_min_y = center.y - half_size;
    let root_min_z = center.z - half_size;
    let inv_size = 1.0 / (2.0 * half_size);

    // 1. Parallel 64-way MSD radix bucketing on top 6 Morton bits (levels 0 & 1).
    const NUM_BUCKETS: usize = 64;
    let chunk_size = (n / (rayon::current_num_threads() * 2).max(1)).clamp(4096, 32_768);
    let chunk_buckets: Vec<Vec<Vec<(u64, u32)>>> = (0..n)
        .into_par_iter()
        .chunks(chunk_size)
        .map(|chunk| {
            let mut local: Vec<Vec<(u64, u32)>> = (0..NUM_BUCKETS)
                .map(|_| Vec::with_capacity((chunk.len() / NUM_BUCKETS).max(4) * 2))
                .collect();
            for i in chunk {
                let code = morton_3d(
                    particles.x[i],
                    particles.y[i],
                    particles.z[i],
                    root_min_x,
                    root_min_y,
                    root_min_z,
                    inv_size,
                );
                let b = (code >> 57) as usize;
                local[b].push((code, i as u32));
            }
            local
        })
        .collect();

    // Merge and sort each of the 64 buckets in parallel.
    let mut bucket_counts = [0usize; NUM_BUCKETS];
    for cb in &chunk_buckets {
        for b in 0..NUM_BUCKETS {
            bucket_counts[b] += cb[b].len();
        }
    }

    let sorted_buckets: Vec<Vec<(u64, u32)>> = (0..NUM_BUCKETS)
        .into_par_iter()
        .map(|b| {
            let mut buf = Vec::with_capacity(bucket_counts[b]);
            for cb in &chunk_buckets {
                buf.extend_from_slice(&cb[b]);
            }
            if buf.len() >= 65_536 {
                buf.par_sort_unstable_by_key(|&(code, _)| code);
            } else {
                buf.sort_unstable_by_key(|&(code, _)| code);
            }
            buf
        })
        .collect();

    let mut bucket_offsets = [0usize; NUM_BUCKETS];
    let mut acc = 0usize;
    for b in 0..NUM_BUCKETS {
        bucket_offsets[b] = acc;
        acc += bucket_counts[b];
    }

    // 2. Single parallel gather into contiguous tree-ordered arrays + flat Morton codes.
    let mut codes = vec![0u64; n];
    let mut perm = vec![0usize; n];
    let mut x = vec![0.0; n];
    let mut y = vec![0.0; n];
    let mut z = vec![0.0; n];
    let mut mass = vec![0.0; n];

    // Split output arrays by bucket so all 64 buckets gather lock-free in parallel.
    {
        let mut c_slices = Vec::with_capacity(NUM_BUCKETS);
        let mut p_slices = Vec::with_capacity(NUM_BUCKETS);
        let mut x_slices = Vec::with_capacity(NUM_BUCKETS);
        let mut y_slices = Vec::with_capacity(NUM_BUCKETS);
        let mut z_slices = Vec::with_capacity(NUM_BUCKETS);
        let mut m_slices = Vec::with_capacity(NUM_BUCKETS);

        let mut rc = &mut codes[..];
        let mut rp = &mut perm[..];
        let mut rx = &mut x[..];
        let mut ry = &mut y[..];
        let mut rz = &mut z[..];
        let mut rm = &mut mass[..];

        for &cnt in &bucket_counts {
            let (mc, remc) = rc.split_at_mut(cnt);
            rc = remc;
            c_slices.push(mc);
            let (mp, remp) = rp.split_at_mut(cnt);
            rp = remp;
            p_slices.push(mp);
            let (mx, remx) = rx.split_at_mut(cnt);
            rx = remx;
            x_slices.push(mx);
            let (my, remy) = ry.split_at_mut(cnt);
            ry = remy;
            y_slices.push(my);
            let (mz, remz) = rz.split_at_mut(cnt);
            rz = remz;
            z_slices.push(mz);
            let (mm, remm) = rm.split_at_mut(cnt);
            rm = remm;
            m_slices.push(mm);
        }

        sorted_buckets
            .par_iter()
            .zip(c_slices.into_par_iter())
            .zip(p_slices.into_par_iter())
            .zip(x_slices.into_par_iter())
            .zip(y_slices.into_par_iter())
            .zip(z_slices.into_par_iter())
            .zip(m_slices.into_par_iter())
            .for_each(|((((((bucket, cs), ps), xs), ys), zs), ms)| {
                for (j, &(code, orig_u32)) in bucket.iter().enumerate() {
                    let orig = orig_u32 as usize;
                    cs[j] = code;
                    ps[j] = orig;
                    xs[j] = particles.x[orig];
                    ys[j] = particles.y[orig];
                    zs[j] = particles.z[orig];
                    ms[j] = particles.mass[orig];
                }
            });
    }

    // 3. Build octree nodes recursively in parallel from sorted Morton codes.
    let mut nodes = Vec::with_capacity((n / max_leaf_size).max(1) * 2 + 8);
    build_morton_node_parallel(
        &mut nodes,
        &codes,
        &mut perm,
        &mut x,
        &mut y,
        &mut z,
        &mut mass,
        0,
        n,
        center,
        half_size,
        0,
        max_leaf_size,
    );

    finalize_octree(nodes, perm, x, y, z, mass)
}

#[allow(clippy::too_many_arguments)]
fn build_morton_node_parallel(
    nodes: &mut Vec<OctreeNode>,
    codes: &[u64],
    perm: &mut [usize],
    x: &mut [f64],
    y: &mut [f64],
    z: &mut [f64],
    mass: &mut [f64],
    global_start: usize,
    global_end: usize,
    center: Vec3,
    half_size: f64,
    depth: u32,
    max_leaf_size: usize,
) -> Aabb {
    let count = global_end - global_start;
    if count < 8_192 || count <= max_leaf_size || depth >= 2 {
        return build_morton_node_seq(
            nodes,
            codes,
            perm,
            x,
            y,
            z,
            mass,
            global_start,
            global_end,
            center,
            half_size,
            depth,
            max_leaf_size,
        );
    }

    let node_idx = nodes.len();
    nodes.push(OctreeNode {
        center,
        half_size,
        depth,
        start: global_start,
        end: global_end,
        subtree_end: node_idx + 1,
        children: [NO_CHILD; 8],
        is_leaf: false,
        total_mass: 0.0,
        com: center,
        max_radius: 0.0,
    });

    let shift = 60 - 3 * depth;
    let bounds = find_octant_bounds(codes, shift);

    struct MortonTask<'a> {
        oct: usize,
        start: usize,
        end: usize,
        child_center: Vec3,
        codes: &'a [u64],
        perm: &'a mut [usize],
        x: &'a mut [f64],
        y: &'a mut [f64],
        z: &'a mut [f64],
        mass: &'a mut [f64],
        sub_nodes: Vec<OctreeNode>,
        aabb: Aabb,
    }

    let child_half = 0.5 * half_size;
    let mut tasks = Vec::with_capacity(8);
    let mut rp = perm;
    let mut rx = x;
    let mut ry = y;
    let mut rz = z;
    let mut rm = mass;
    let mut cursor = 0usize;

    for oct in 0..8 {
        let loc_start = bounds[oct];
        let loc_end = bounds[oct + 1];
        let c = loc_end - loc_start;
        if c == 0 {
            continue;
        }
        let skip = loc_start - cursor;
        let (_, p_after) = rp.split_at_mut(skip);
        let (p_mine, p_rem) = p_after.split_at_mut(c);
        rp = p_rem;
        let (_, x_after) = rx.split_at_mut(skip);
        let (x_mine, x_rem) = x_after.split_at_mut(c);
        rx = x_rem;
        let (_, y_after) = ry.split_at_mut(skip);
        let (y_mine, y_rem) = y_after.split_at_mut(c);
        ry = y_rem;
        let (_, z_after) = rz.split_at_mut(skip);
        let (z_mine, z_rem) = z_after.split_at_mut(c);
        rz = z_rem;
        let (_, m_after) = rm.split_at_mut(skip);
        let (m_mine, m_rem) = m_after.split_at_mut(c);
        rm = m_rem;
        cursor = loc_end;

        let child_center = Vec3::new(
            center.x + if (oct & 1) != 0 { child_half } else { -child_half },
            center.y + if (oct & 2) != 0 { child_half } else { -child_half },
            center.z + if (oct & 4) != 0 { child_half } else { -child_half },
        );
        tasks.push(MortonTask {
            oct,
            start: global_start + loc_start,
            end: global_start + loc_end,
            child_center,
            codes: &codes[loc_start..loc_end],
            perm: p_mine,
            x: x_mine,
            y: y_mine,
            z: z_mine,
            mass: m_mine,
            sub_nodes: Vec::with_capacity((c / max_leaf_size).max(1) * 2 + 4),
            aabb: Aabb::EMPTY,
        });
    }

    tasks.par_iter_mut().for_each(|task| {
        task.aabb = build_morton_node_parallel(
            &mut task.sub_nodes,
            task.codes,
            task.perm,
            task.x,
            task.y,
            task.z,
            task.mass,
            task.start,
            task.end,
            task.child_center,
            child_half,
            depth + 1,
            max_leaf_size,
        );
    });

    let mut children = [NO_CHILD; 8];
    let mut total_m = 0.0;
    let mut com_num = Vec3::ZERO;
    let mut aabb = Aabb::EMPTY;

    for mut task in tasks {
        let node_offset = nodes.len();
        children[task.oct] = node_offset as u32;
        aabb.merge(task.aabb);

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
    let root = &mut nodes[node_idx];
    root.children = children;
    root.total_mass = total_m;
    if total_m > 0.0 {
        root.com = com_num / total_m;
    }
    root.max_radius = aabb.max_dist_from(center);
    root.subtree_end = subtree_end;
    aabb
}

/// Find the 9 partition boundaries for octants `0..8` inside a sorted Morton-code slice.
#[inline]
fn find_octant_bounds(codes: &[u64], shift: u32) -> [usize; 9] {
    let mut bounds = [0usize; 9];
    let n = codes.len();
    bounds[8] = n;
    let mut lo = 0usize;
    for oct in 0..7u64 {
        let slice = &codes[lo..n];
        let step = slice.partition_point(|&c| ((c >> shift) & 7) <= oct);
        lo += step;
        bounds[oct as usize + 1] = lo;
    }
    bounds
}

#[allow(clippy::too_many_arguments)]
fn build_morton_node_seq(
    nodes: &mut Vec<OctreeNode>,
    codes: &[u64],
    perm: &mut [usize],
    x: &mut [f64],
    y: &mut [f64],
    z: &mut [f64],
    mass: &mut [f64],
    global_start: usize,
    global_end: usize,
    center: Vec3,
    half_size: f64,
    depth: u32,
    max_leaf_size: usize,
) -> Aabb {
    let node_idx = nodes.len();
    let count = global_end - global_start;
    let is_leaf = count <= max_leaf_size || depth >= DEFAULT_MAX_DEPTH;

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
        let mut aabb = Aabb::EMPTY;

        for i in 0..count {
            let px = x[i];
            let py = y[i];
            let pz = z[i];
            let m = mass[i];
            total_m += m;
            cx += m * px;
            cy += m * py;
            cz += m * pz;
            aabb.include_point(px, py, pz);
            let dx = px - center.x;
            let dy = py - center.y;
            let dz = pz - center.z;
            max_r2 = max_r2.max(dx * dx + dy * dy + dz * dz);
        }

        let node = &mut nodes[node_idx];
        node.total_mass = total_m;
        if total_m > 0.0 {
            let inv_m = 1.0 / total_m;
            node.com = Vec3::new(cx * inv_m, cy * inv_m, cz * inv_m);
        }
        node.max_radius = max_r2.sqrt();
        node.subtree_end = node_idx + 1;
        return aabb;
    }

    // Beyond 21 levels (only for extreme clusters / coincident particles), partition by exact f64.
    if depth >= MORTON_MAX_DEPTH {
        return build_deep_float_node(
            nodes,
            node_idx,
            perm,
            x,
            y,
            z,
            mass,
            global_start,
            center,
            half_size,
            depth,
            max_leaf_size,
        );
    }

    let shift = 60 - 3 * depth;
    let bounds = find_octant_bounds(codes, shift);

    let child_half = 0.5 * half_size;
    let mut children = [NO_CHILD; 8];
    let mut total_m = 0.0;
    let mut com_num = Vec3::ZERO;
    let mut aabb = Aabb::EMPTY;

    for oct in 0..8 {
        let loc_start = bounds[oct];
        let loc_end = bounds[oct + 1];
        if loc_start == loc_end {
            continue;
        }
        let child_center = Vec3::new(
            center.x + if (oct & 1) != 0 { child_half } else { -child_half },
            center.y + if (oct & 2) != 0 { child_half } else { -child_half },
            center.z + if (oct & 4) != 0 { child_half } else { -child_half },
        );
        let child_idx = nodes.len() as u32;
        let child_aabb = build_morton_node_seq(
            nodes,
            &codes[loc_start..loc_end],
            &mut perm[loc_start..loc_end],
            &mut x[loc_start..loc_end],
            &mut y[loc_start..loc_end],
            &mut z[loc_start..loc_end],
            &mut mass[loc_start..loc_end],
            global_start + loc_start,
            global_start + loc_end,
            child_center,
            child_half,
            depth + 1,
            max_leaf_size,
        );
        children[oct] = child_idx;
        aabb.merge(child_aabb);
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
    node.max_radius = aabb.max_dist_from(center);
    node.subtree_end = subtree_end;
    aabb
}

/// Exact f64 fallback for rare clusters deeper than 21 Morton levels (`depth = 21..32`).
#[allow(clippy::too_many_arguments)]
fn build_deep_float_node(
    nodes: &mut Vec<OctreeNode>,
    node_idx: usize,
    perm: &mut [usize],
    x: &mut [f64],
    y: &mut [f64],
    z: &mut [f64],
    mass: &mut [f64],
    global_start: usize,
    center: Vec3,
    half_size: f64,
    depth: u32,
    max_leaf_size: usize,
) -> Aabb {
    let count = perm.len();
    let mut counts = [0usize; 8];
    for i in 0..count {
        let oct = ((x[i] >= center.x) as usize)
            | (((y[i] >= center.y) as usize) << 1)
            | (((z[i] >= center.z) as usize) << 2);
        counts[oct] += 1;
    }
    let mut offsets = [0usize; 8];
    let mut acc = 0usize;
    for oct in 0..8 {
        offsets[oct] = acc;
        acc += counts[oct];
    }
    let mut sp = vec![0usize; count];
    let mut sx = vec![0.0; count];
    let mut sy = vec![0.0; count];
    let mut sz = vec![0.0; count];
    let mut sm = vec![0.0; count];
    let mut wp = offsets;
    for i in 0..count {
        let oct = ((x[i] >= center.x) as usize)
            | (((y[i] >= center.y) as usize) << 1)
            | (((z[i] >= center.z) as usize) << 2);
        let dst = wp[oct];
        sp[dst] = perm[i];
        sx[dst] = x[i];
        sy[dst] = y[i];
        sz[dst] = z[i];
        sm[dst] = mass[i];
        wp[oct] += 1;
    }
    perm.copy_from_slice(&sp);
    x.copy_from_slice(&sx);
    y.copy_from_slice(&sy);
    z.copy_from_slice(&sz);
    mass.copy_from_slice(&sm);

    let child_half = 0.5 * half_size;
    let mut children = [NO_CHILD; 8];
    let mut total_m = 0.0;
    let mut com_num = Vec3::ZERO;
    let mut aabb = Aabb::EMPTY;

    for oct in 0..8 {
        let c = counts[oct];
        if c == 0 {
            continue;
        }
        let loc_start = offsets[oct];
        let loc_end = loc_start + c;
        let child_center = Vec3::new(
            center.x + if (oct & 1) != 0 { child_half } else { -child_half },
            center.y + if (oct & 2) != 0 { child_half } else { -child_half },
            center.z + if (oct & 4) != 0 { child_half } else { -child_half },
        );
        let child_idx = nodes.len() as u32;
        let child_aabb = build_morton_node_seq(
            nodes,
            &[],
            &mut perm[loc_start..loc_end],
            &mut x[loc_start..loc_end],
            &mut y[loc_start..loc_end],
            &mut z[loc_start..loc_end],
            &mut mass[loc_start..loc_end],
            global_start + loc_start,
            global_start + loc_end,
            child_center,
            child_half,
            depth + 1,
            max_leaf_size,
        );
        children[oct] = child_idx;
        aabb.merge(child_aabb);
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
    node.max_radius = aabb.max_dist_from(center);
    node.subtree_end = subtree_end;
    aabb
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
