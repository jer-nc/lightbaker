# How it bakes

1. **Layout** (`layout.rs`): receiving triangles are grown into flat charts (neighbours within the
   chart angle, all in one tile of the ground plan, a quad's two halves always together), each
   projected on its own plane. Each tile packs its charts (skyline, quarter turns); tiles are shelved
   into the atlas on a 4-texel grid. Each tile uses local texel coordinates for sampling.
2. **Hashes** (`deps.rs`): a tile's hash covers its own surfaces, every casting triangle within the
   bounces' reach of it or between that and the sun, every setting and `BAKER_VERSION`.
   Direct light, bounce passes and probe chunks are cached separately. Each gather key includes
   the preceding pass's irradiance and validity in reachable tiles. Sample seeds use tile coordinates
   and local texel indices. Volume fallback is applied after caching so a change to the probe grid
   cannot leave stale values in the atlas.
   Each lamp caches its sorted atlas and probe contributions together with a BLAKE3 checksum.
   Editing a lamp invalidates only its layer. All layers depend on the bake settings, materials,
   probe grid and complete geometry because atlas packing can move distant pixels.
3. **Texels** (`raster.rs`): every texel a triangle covers, then, conservatively, every texel a
   triangle only touches, so faces thinner than a texel (a sheet's folds, a plank's edge) get light.
   Barycentric gradients bound the sampling square inside the receiving triangle. This keeps rays
   at a wall or roof edge from starting on the opposite side.
4. **Rays** (`gpu/trace.wgsl`, BVH from `bvh.rs`): per texel, a 4 x 4 grid of hard sun rays (the
   distance field) and soft ones to the sun's disc, and cosine-weighted occlusion rays. A texel whose
   rays meet back faces close by lies inside a solid: it is sampled again across the texel, then
   pushed off the surface (thin geometry), else filled from its chart.
5. **CPU passes** (`filter.rs`): smoothing stays within a chart and facing. The indirect filter
   checks the full-resolution receiver mask between sparse samples so a row of invalid texels
   under a wall interrupts the kernel. A gap in the sampling grid alone lets light through.
   The sun field and padding use separate passes. Walls thinner than a texel can escape this test.
6. **Bounces**: gathered at least once in every texel of the smaller indirect atlas each chart covers,
   each pass reading the light every tile left in the atlas; rays that escape take the sky.
   A front-face hit adds the material's emitted radiance to its reflected light. If the
   surface has no chart or the texel has no lighting sample, only emission contributes.
   This keeps unlit occluders from importing sky light into enclosed spaces. The fraction
   of rays that escape within the configured range is stored separately for specular shading.
   The switchable pass traces up to 64 cosine-weighted rays per nearby surface receiver.
   At each front-face hit it samples the strip, tests visibility and multiplies by the
   hit material's albedo. Both segments are limited by the strip range. The sum stays
   in the lamp's layer so an outage removes direct and reflected light together.
7. **Volume** (`volume.rs`): probes in chunks by tile, the same rays over the sphere projected on L1
   harmonics, plus the sun's share. A texel left with no light of its own anywhere takes the
   volume's where there are visible probes. Six axial distances restrict the trilinear weights
   on both CPU and client. A sample with no visible corner returns zero.
8. **Output** (`output.rs`, `encode.rs`): BC5 and RGB9E5 KTX2 (zstd), deflated arrays, and how each
   texel got its light (`validity`) for debugging tools.

References: Unreal's Lightmass and GPU Lightmass (stationary light shadowmask with distance field
shadows, ambient occlusion fractions, volumetric lightmap), Unity's Progressive Lightmapper
(distance shadowmask), Bakery (texel validity, conservative rasterisation, seams).
