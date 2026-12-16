//! Bakes small hand-built scenes on the GPU and checks what the light must show: a box's shadow on
//! the ground where the sun puts it, darker corners at its foot, a red wall's colour bounced onto the
//! ground beside it, and a second bake of a scene changed in one place baking only the tiles it reaches.

use glam::Vec3;
use lightbaker::layout::Layout;
use lightbaker::scene::*;
use lightbaker::{Gpu, Options, Scene, bake};

fn quad(a: Vec3, b: Vec3, c: Vec3, d: Vec3) -> Vec<Vec3> {
    vec![a, b, c, a, c, d]
}

/// A closed box (faces outward, counter-clockwise seen from outside).
fn cube(min: Vec3, max: Vec3) -> Vec<Vec3> {
    let p = |x: f32, y: f32, z: f32| Vec3::new(if x > 0.0 { max.x } else { min.x }, if y > 0.0 { max.y } else { min.y }, if z > 0.0 { max.z } else { min.z });
    [
        quad(p(0., 1., 0.), p(0., 1., 1.), p(1., 1., 1.), p(1., 1., 0.)),
        quad(p(0., 0., 0.), p(1., 0., 0.), p(1., 0., 1.), p(0., 0., 1.)),
        quad(p(0., 0., 1.), p(1., 0., 1.), p(1., 1., 1.), p(0., 1., 1.)),
        quad(p(1., 0., 0.), p(0., 0., 0.), p(0., 1., 0.), p(1., 1., 0.)),
        quad(p(1., 0., 1.), p(1., 0., 0.), p(1., 1., 0.), p(1., 1., 1.)),
        quad(p(0., 0., 0.), p(0., 0., 1.), p(0., 1., 1.), p(0., 1., 0.)),
    ]
    .concat()
}

/// Ground 64 x 64 m in a grid of 4 m quads, a grey box at (`bx`, 0, 10), a red wall along x = 40.
fn scene(bx: f32) -> Scene {
    let mut ground = Vec::new();
    for i in 0..16 {
        for j in 0..16 {
            let (x, z) = (i as f32 * 4.0, j as f32 * 4.0);
            ground.extend(quad(Vec3::new(x, 0., z), Vec3::new(x, 0., z + 4.), Vec3::new(x + 4., 0., z + 4.), Vec3::new(x + 4., 0., z)));
        }
    }
    let boxes = cube(Vec3::new(bx, 0., 10.), Vec3::new(bx + 2., 2., 12.));
    let wall = cube(Vec3::new(40., 0., 30.), Vec3::new(40.5, 4., 50.));
    // a strip narrower than a texel standing in the open (a sheet's fold, a plank's edge), facing -x
    let strip = quad(Vec3::new(30., 0.2, 20.), Vec3::new(30., 2.6, 20.), Vec3::new(30., 2.6, 20.05), Vec3::new(30., 0.2, 20.05));
    let meshes = [("ground", 0, &ground), ("box", 1, &boxes), ("wall", 2, &wall), ("strip", 1, &strip)];
    let header = SceneHeader {
        lamps: Vec::new(),
        // low in the west (-x), so a box's shadow falls to its east
        sun: Sun { direction: [-1.0, 0.8, 0.0], radius_deg: 0.5, irradiance: [3.0, 3.0, 3.0] },
        sky: Sky { zenith: [0.2, 0.25, 0.35], horizon: [0.3, 0.3, 0.32], ground: [0.1, 0.1, 0.1] },
        materials: vec![
            Material { name: "ground".into(), albedo: [0.5, 0.5, 0.5], emission: [0.0; 3], receives: true, casts: true, opacity: 1.0 },
            Material { name: "grey".into(), albedo: [0.5, 0.5, 0.5], emission: [0.0; 3], receives: true, casts: true, opacity: 1.0 },
            Material { name: "red".into(), albedo: [0.9, 0.05, 0.05], emission: [0.0; 3], receives: true, casts: true, opacity: 1.0 },
        ],
        meshes: meshes.iter().map(|(n, m, p)| MeshInfo { name: n.to_string(), material: *m, triangles: (p.len() / 3) as u32 }).collect(),
        lightmap: LightmapSettings { texels_per_meter: 4.0, tile_size: 16.0, chart_angle_deg: 40.0, padding: 2, atlas_width: 1024, indirect_downscale: 2 },
        bake: BakeSettings {
            sun_samples: 16,
            ao_rays: 64,
            ao_reach: 0.8,
            ao_strength: 1.0,
            ao_floor: 0.25,
            ao_contrast: 1.0,
            sdf_radius: 2.0,
            gi_rays: 256,
            gi_bounces: 3,
            gi_reach: 12.0,
            inside_share: 0.25,
            gi_filter: 1,
        },
        volume: Some(VolumeSettings { min: [0., 0.5, 0.], max: [64., 4.5, 64.], step: 2.0, rays: 128 }),
        user: serde_json::json!({ "test": true }),
    };
    let positions: Vec<Vec<Vec3>> = meshes.iter().map(|(_, _, p)| (*p).clone()).collect();
    Scene::read(&Scene::write(&header, &positions).unwrap()).unwrap()
}

/// The atlas texel a ground point falls in.
fn ground_texel(s: &Scene, l: &Layout, x: f32, z: f32) -> usize {
    let tri = (0..s.positions[0].len() / 3)
        .find(|&t| {
            let p = &s.positions[0][t * 3..t * 3 + 3];
            let (lo, hi) = (p[0].min(p[1]).min(p[2]), p[0].max(p[1]).max(p[2]));
            x >= lo.x && x <= hi.x && z >= lo.z && z <= hi.z
        })
        .unwrap();
    let c = l.tri_chart[0][tri] as usize;
    let tile = &l.tiles[l.chart_tile()[c] as usize];
    let a = l.charts[c].affine(tile, l.density, l.padding);
    let p = [x, 0.0, z, 1.0];
    let dot = |r: [f32; 4]| r.iter().zip(p).map(|(a, b)| a * b).sum::<f32>();
    dot(a[1]).floor() as usize * l.width as usize + dot(a[0]).floor() as usize
}

fn gpu() -> Option<Gpu> {
    Gpu::new().map_err(|e| eprintln!("no GPU, skipped: {e}")).ok()
}

#[test]
fn shadows_occlusion_bounces_and_reuse() {
    let Some(gpu) = gpu() else { return };
    let dir = std::env::temp_dir().join(format!("lightbaker-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let log = |s: &str| eprintln!("{s}");
    let opts = Options { cache: Some(&dir), log: &log };
    let s = scene(8.0);
    let b = bake(&s, &gpu, &opts).unwrap();
    let l = &b.layout;
    assert_eq!(b.stats.tiles_baked, b.stats.tiles);

    // the box (x 8 … 10, z 10 … 12) shades the ground east of it; west of it is lit
    let shade = b.direct[ground_texel(&s, l, 11.0, 11.0)];
    let open = b.direct[ground_texel(&s, l, 4.0, 11.0)];
    assert!(shade[0] < 0.4, "in the box's shadow: field {}", shade[0]);
    assert!(open[0] > 0.6, "in the sun: field {}", open[0]);
    // its foot is darker than the open ground
    let foot = b.direct[ground_texel(&s, l, 7.85, 11.0)];
    let sky = |x, z| {
        let i = ground_texel(&s, l, x, z);
        b.sky_visibility[(i / l.width as usize / 2) * b.indirect_size.0 as usize + (i % l.width as usize) / 2]
    };
    assert!(sky(4.0, 11.0) > 220);
    assert!(sky(7.85, 11.0) < sky(4.0, 11.0) - 25);
    assert!(foot[1] < open[1] - 0.1, "occlusion at the box's foot {} vs open {}", foot[1], open[1]);

    // the red wall (x 40 … 40.5, sunlit on its west face) reddens the ground west of it
    let small = |i: usize| (i / l.width as usize / 2) * b.indirect_size.0 as usize + (i % l.width as usize) / 2;
    let near = b.indirect[small(ground_texel(&s, l, 38.5, 40.0))];
    let far = b.indirect[small(ground_texel(&s, l, 20.0, 40.0))];
    assert!(near[0] / near[1] > far[0] / far[1] * 1.15, "bounced red near the wall {near:?} vs far {far:?}");
    assert!(far[2] > 0.0, "the sky lights the open ground {far:?}");

    // the volume: above the open ground it sees the sun, beside the wall's east face (in its shadow) less of it
    let v = b.volume.as_ref().unwrap();
    let probe = |x: f32, y: f32, z: f32| {
        let [nx, _, nz] = v.size.map(|n| n as usize);
        let (i, j, k) = (((x - v.origin[0]) / v.step) as usize, ((y - v.origin[1]) / v.step) as usize, ((z - v.origin[2]) / v.step) as usize);
        v.probes[(j * nz + k) * nx + i]
    };
    assert!(probe(20.0, 0.5, 40.0)[0][3] > 0.9);
    assert!(probe(42.0, 0.5, 40.0)[0][3] < 0.1);
    let toward_wall = (probe(42.0, 0.5, 40.0)[2][3] as u32 >> 4) & 15;
    assert_eq!(toward_wall, 11);
    assert_eq!(probe(20.0, 0.5, 40.0)[2][3] as u32 & 255, 0);

    // the narrow strip has light of its own all along it, not only near where its light was gathered
    let ds = l.width as usize / b.indirect_size.0 as usize;
    for k in 0..12 {
        let y = 0.3 + k as f32 * 0.19;
        let c = l.tri_chart[3][0] as usize;
        let a = l.charts[c].affine(&l.tiles[l.chart_tile()[c] as usize], l.density, l.padding);
        let p = [30.0, y, 20.025, 1.0];
        let dot = |r: [f32; 4]| r.iter().zip(p).map(|(a, b)| a * b).sum::<f32>();
        let (x, yy) = (dot(a[0]).floor() as usize / ds, dot(a[1]).floor() as usize / ds);
        let e = b.indirect[yy * b.indirect_size.0 as usize + x];
        assert!(e[0] + e[1] + e[2] > 0.1, "strip at {y} m: {e:?}");
    }

    // baked again unchanged: nothing to bake; with the box moved, only the tiles it reaches
    let again = bake(&s, &gpu, &opts).unwrap();
    assert_eq!(again.stats.tiles_baked, 0);
    assert_eq!(again.stats.chunks_baked, 0);
    assert_eq!(again.direct, b.direct);
    // the same light gives the same file, byte for byte: a pipeline that hashes it publishes nothing new
    assert!(lightbaker::output::write(&s, &again).unwrap() == lightbaker::output::write(&s, &b).unwrap(), "the .lbake differs between a bake and its cached rerun");
    let mut resampled = scene(8.0);
    resampled.header.volume.as_mut().unwrap().rays *= 2;
    let resampled = Scene::read(&Scene::write(&resampled.header, &resampled.positions).unwrap()).unwrap();
    let changed = bake(&resampled, &gpu, &opts).unwrap();
    assert_eq!(changed.stats.tiles_baked, 0);
    assert_eq!(changed.stats.chunks_baked, changed.stats.chunks);
    let reference = bake(&resampled, &gpu, &Options { cache: None, log: &log }).unwrap();
    assert!(lightbaker::output::write(&resampled, &changed).unwrap() == lightbaker::output::write(&resampled, &reference).unwrap());
    let broken = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.path())
        .find(|f| f.file_name().unwrap().to_string_lossy().starts_with("bounce-")).unwrap();
    std::fs::write(broken, b"truncated").unwrap();
    let recovered = bake(&s, &gpu, &opts).unwrap();
    assert_eq!(recovered.stats.tiles_baked, 1);
    assert!(recovered.indirect == b.indirect);
    assert!(recovered.sky_visibility == b.sky_visibility);
    let edited = scene(6.0);
    let moved = bake(&edited, &gpu, &opts).unwrap();
    assert!(moved.stats.tiles_baked > 0 && moved.stats.tiles_baked < moved.stats.tiles, "{} of {}", moved.stats.tiles_baked, moved.stats.tiles);
    let clean = bake(&edited, &gpu, &Options { cache: None, log: &log }).unwrap();
    assert!(moved.direct == clean.direct, "direct differs after a partial bake");
    assert!(moved.indirect == clean.indirect, "indirect differs after a partial bake");
    assert!(moved.volume.as_ref().unwrap().probes == clean.volume.as_ref().unwrap().probes, "probes differ after a partial bake");
    assert!(lightbaker::output::write(&edited, &moved).unwrap() == lightbaker::output::write(&edited, &clean).unwrap(), "encoded output differs after a partial bake");
    let _ = std::fs::remove_dir_all(&dir);
}

fn room(roof: bool, emission: [f32; 3]) -> Scene {
    let mut h = scene(8.0).header;
    let mut shell = cube(Vec3::ZERO, Vec3::splat(4.0));
    for triangle in shell.as_chunks_mut::<3>().0 {
        triangle.swap(1, 2);
    }
    let ceiling = shell.drain(..6).collect::<Vec<_>>();
    h.materials.truncate(2);
    h.materials[1].emission = emission;
    h.meshes.truncate(1);
    h.meshes[0].triangles = (shell.len() / 3) as u32;
    let mut positions = vec![shell];
    if roof {
        h.meshes.push(MeshInfo { name: "ceiling".into(), material: 1, triangles: 2 });
        positions.push(ceiling);
    }
    h.lightmap.atlas_width = 128;
    h.volume = Some(VolumeSettings { min: [0.5; 3], max: [3.5; 3], step: 1.0, rays: 512 });
    Scene::read(&Scene::write(&h, &positions).unwrap()).unwrap()
}

#[test]
fn switchable_lamps_are_sparse_occluded_and_independent_of_the_base() {
    let Some(gpu) = gpu() else { return };
    let options = Options { cache: None, log: &|_| {} };
    let mut scene = room(true, [0.0; 3]);
    let base = bake(&scene, &gpu, &options).unwrap();
    let lamp = Lamp { id: "inside".into(), position: [2., 3., 2.], axis: [1., 0., 0.], range: 8., intensity: [2., 1., 0.5] };
    scene.header.lamps = vec![lamp.clone(), Lamp { id: "above".into(), position: [2., 5., 2.], ..lamp.clone() }];
    let with_lamps = Scene::read(&Scene::write(&scene.header, &scene.positions).unwrap()).unwrap();
    let lit = bake(&with_lamps, &gpu, &options).unwrap();
    assert_eq!(base.indirect, lit.indirect);
    assert_eq!(base.direct, lit.direct);
    assert_eq!(lit.lamp_layers.len(), 2);
    assert!(lit.lamp_layers[1].is_empty());
    let layer = &lit.lamp_layers[0];
    assert!(layer.iter().any(|entry| entry[0] >= lit.indirect_size.0 * lit.indirect_size.1));
    assert!(layer.windows(2).all(|p| p[0][0] < p[1][0]));
    let i = ground_texel(&scene, &lit.layout, 2., 2.);
    let width = lit.layout.width as usize;
    let pixel = i / width / 2 * lit.indirect_size.0 as usize + i % width / 2;
    let sample = layer.iter().find(|p| p[0] as usize == pixel).unwrap();
    assert_ne!(sample[1], 0);
    let c = lit.layout.tri_chart[1][0] as usize;
    let tile = &lit.layout.tiles[lit.layout.chart_tile()[c] as usize];
    let [x, y] = lit.layout.charts[c].affine(tile, lit.layout.density, lit.layout.padding).map(|row| {
        row.iter().zip([2., 4., 2., 1.]).map(|(a, b)| a * b).sum::<f32>().floor() as u32 / 2
    });
    let ceiling = y * lit.indirect_size.0 + x;
    assert!(layer.iter().any(|entry| entry[0] == ceiling && entry[1] != 0), "the ceiling above a downward lamp needs bounced light");
    scene.header.lamps.push(lamp);
    assert!(Scene::read(&Scene::write(&scene.header, &scene.positions).unwrap()).is_err());
}

#[test]
fn lamp_cache_reuses_unchanged_layers_and_recovers_truncated_entries() {
    let Some(gpu) = gpu() else { return };
    let dir = std::env::temp_dir().join(format!("lightbaker-lamps-{}-{:?}", std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
    let mut scene = room(true, [0.; 3]);
    for (id, x) in [("left", 1.), ("right", 3.)] {
        scene.header.lamps.push(Lamp { id: id.into(), position: [x, 3., 2.], axis: [1., 0., 0.], range: 8., intensity: [2.; 3] });
    }
    let run = |s: &Scene, hits: usize| {
        let log = std::sync::Mutex::new(Vec::new());
        let b = bake(s, &gpu, &Options { cache: Some(&dir), log: &|line| log.lock().unwrap().push(line.to_owned()) }).unwrap();
        assert!(log.into_inner().unwrap().contains(&format!("lamps: {hits} of 2 reused")));
        b.lamp_layers
    };
    let first = run(&scene, 0);
    assert_eq!(first, run(&scene, 2));
    let file = std::fs::read_dir(&dir).unwrap().flatten().find(|f| f.file_name().to_string_lossy().starts_with("lamp-")).unwrap();
    std::fs::write(file.path(), b"broken").unwrap();
    assert_eq!(first, run(&scene, 1));
    scene.header.lamps[0].intensity = [4.; 3];
    let changed = run(&scene, 1);
    assert_ne!(first[0], changed[0]);
    assert_eq!(first[1], changed[1]);
    scene.header.volume = None;
    let without_probes = run(&scene, 0);
    assert!(without_probes[0].len() < changed[0].len());
    for v in &mut scene.positions[1] {
        v.y += 0.1;
    }
    let moved = run(&scene, 0);
    let fresh = bake(&scene, &gpu, &Options { cache: None, log: &|_| {} }).unwrap();
    assert_eq!(moved, fresh.lamp_layers);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn an_unmapped_ceiling_blocks_sky_without_becoming_a_light_source() {
    let Some(gpu) = gpu() else { return };
    for emission in [0.0, 2.0] {
        let mut s = room(true, [emission, 0.0, 0.0]);
        s.header.materials[1].receives = false;
        let b = bake(&s, &gpu, &Options { cache: None, log: &|_| {} }).unwrap();
        let i = ground_texel(&s, &b.layout, 2.0, 2.0);
        let width = b.layout.width as usize;
        let at = i / width / 2 * b.indirect_size.0 as usize + i % width / 2;
        let (ambient, _) = b.volume.unwrap().irradiance(Vec3::splat(2.0), Vec3::Y);
        assert_eq!(b.sky_visibility[at], 0);
        for rgb in [b.indirect[at], ambient] {
            assert!(rgb[1] < 0.001 && rgb[2] < 0.001, "{rgb:?}");
            assert_eq!(rgb[0] > 0.1, emission > 0.0);
        }
    }
}

#[test]
fn a_sealed_room_blocks_the_environment_but_receives_emission() {
    let Some(gpu) = gpu() else { return };
    let measure = |roof, emission| {
        let s = room(roof, emission);
        let b = bake(&s, &gpu, &Options { cache: None, log: &|_| {} }).unwrap();
        let i = ground_texel(&s, &b.layout, 2.0, 2.0);
        let x = i % b.layout.width as usize / 2;
        let y = i / b.layout.width as usize / 2;
        let at = y * b.indirect_size.0 as usize + x;
        let (ambient, sun) = b.volume.unwrap().irradiance(Vec3::splat(2.0), Vec3::Y);
        (b.sky_visibility[at], b.indirect[at], ambient, sun)
    };
    let dark = measure(true, [0.0; 3]);
    assert_eq!(dark.0, 0);
    assert_eq!(dark.3, 0.0);
    assert!(dark.1.iter().chain(&dark.2).all(|&v| v < 0.001), "{dark:?}");
    let lit = measure(true, [2.0, 0.1, 0.05]);
    assert_eq!(lit.0, 0);
    assert_eq!(lit.3, 0.0);
    for rgb in [lit.1, lit.2] {
        assert!(rgb[0] > 0.1 && rgb[0] > 10.0 * rgb[1], "{rgb:?}");
    }
    let open = measure(false, [0.0; 3]);
    assert!(open.0 > 20 && open.1[2] > 0.05, "{open:?}");
}
