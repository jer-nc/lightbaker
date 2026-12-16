use anyhow::Result;
use glam::Vec3;

use crate::deps::Aabb;
use crate::gpu::{Gpu, Params, Pass, SceneBuffers};
use crate::raster::Texel;
use crate::scene::Lamp;
use crate::volume::Volume;

struct Emitter {
    center: Vec3,
    radius2: f32,
    dx: [f32; 4],
    dy: [f32; 4],
    intensity: [f32; 3],
}

pub struct LampPass<'a> {
    gpu: &'a Gpu,
    buffers: &'a SceneBuffers,
    params: Params,
    emitters: Vec<Emitter>,
    layers: Vec<Vec<[u32; 2]>>,
    batch: Vec<Texel>,
    targets: Vec<(usize, u32)>,
}

impl<'a> LampPass<'a> {
    pub fn new(gpu: &'a Gpu, buffers: &'a SceneBuffers, params: Params, lamps: &[Lamp]) -> Self {
        let emitters = lamps.iter().map(|lamp| {
            let center = Vec3::from(lamp.position);
            let axis = Vec3::from(lamp.axis);
            Emitter {
                center,
                radius2: (lamp.range + axis.length() * 0.5).powi(2),
                dx: center.extend(lamp.range).to_array(),
                dy: axis.extend(0.).to_array(),
                intensity: lamp.intensity,
            }
        }).collect();
        Self { gpu, buffers, params, emitters, layers: vec![Vec::new(); lamps.len()], batch: Vec::new(), targets: Vec::new() }
    }

    pub fn candidates(&self, bounds: Aabb) -> Vec<usize> {
        self.emitters.iter().enumerate().filter_map(|(id, e)| {
            let nearest = e.center.max(bounds.min).min(bounds.max);
            (e.center.distance_squared(nearest) <= e.radius2).then_some(id)
        }).collect()
    }

    pub fn receiver(&mut self, t: Texel, pixel: u32, candidates: &[usize]) -> Result<()> {
        let p = Vec3::from_slice(&t.pos);
        for &id in candidates {
            let e = &self.emitters[id];
            if p.distance_squared(e.center) >= e.radius2 { continue; }
            if p.y >= e.center.y && (!t.covered() || self.params.counts[2] == 0) { continue; }
            self.batch.push(Texel { dx: e.dx, dy: e.dy, ..t });
            self.targets.push((id, pixel));
            if self.batch.len() == 65536 { self.flush()?; }
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<()> {
        let result = self.gpu.run(Pass::Lamp, self.buffers, self.params, &self.batch, &[])?;
        for ((id, pixel), v) in self.targets.drain(..).zip(result) {
            if v[0].max(v[1]).max(v[2]) < 0.0005 { continue; }
            let rgb = std::array::from_fn(|c| self.emitters[id].intensity[c] * v[c]);
            self.layers[id].push([pixel, crate::encode::rgb9e5(rgb)]);
        }
        self.batch.clear();
        Ok(())
    }

    pub fn finish(mut self, volume: Option<&Volume>, offset: u32) -> Result<Vec<Vec<[u32; 2]>>> {
        if let Some(v) = volume.filter(|_| !self.emitters.is_empty()) {
            let ids = (0..self.emitters.len()).collect::<Vec<_>>();
            for (i, probe) in v.probes.iter().enumerate() {
                if probe[2][3] as u32 == 0x00ff_ffff { continue; }
                let t = Texel { pos: v.position(i).extend(0.).to_array(), ..Texel::default() };
                self.receiver(t, offset + i as u32, &ids)?;
            }
        }
        self.flush()?;
        for layer in &mut self.layers {
            layer.sort_unstable();
            layer.dedup_by_key(|entry| entry[0]);
        }
        Ok(self.layers)
    }
}
