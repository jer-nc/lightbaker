# lightbaker

> **Experimental.** Built for our own browser game (three.js, WebGPU and WebGL) and used there every
> day, but young: the file formats, settings and API may still change without notice. Feel free to
> use it or borrow from it; expect to read the code.

A GPU light baker for games, independent of any engine. It reads a neutral scene (triangles,
diffuse and emissive materials, a sun and a sky) and writes what a renderer needs to light it:

- a **lightmap atlas**: the sun's shadow as a **signed distance field** (sharp edges at a low texel
  density, so static geometry can leave the cascaded shadow maps), ambient occlusion, and light
  **bounced** between surfaces and from the sky (colour bleeding, several bounces);
- each chart's projection into the atlas (an affine map per chart, the chart of each triangle): the
  engine computes lightmap UVs from its own vertices, nothing per vertex ships;
- an **irradiance volume** (L1 spherical harmonics and sun visibility on a grid) for moving objects.

Rays run in WGSL compute shaders (`wgpu`: Vulkan, DX12, Metal) over a BVH built on the CPU; no
hardware ray tracing needed. The ground plan is cut into **tiles**, each cached by the hash of
everything that can light it, so a change only rebakes the tiles it reaches.

## Reference scenes

![Cornell-style box with red and green walls and two white blocks](docs/images/cornell.webp)

**Colour transfer.** One emissive ceiling panel lights this Cornell-style box. Look at the
floor beside each block. The red and green walls tint the light that reaches the floor after
four diffuse bounces. This is a qualitative scene with original dimensions and materials.

| Courtyard in sunlight | Baked ambient occlusion |
|---|---|
| ![Slatted roof casting diagonal shadows](docs/images/courtyard.webp) | ![Occlusion at the foot of the columns, bench and stairs](docs/images/courtyard-ao.webp) |

**Contact detail.** The left view samples the sun distance field and the indirect atlas.
The right view isolates the green channel of the BC5 texture. The 48 cm occlusion radius
makes the junctions between steps easy to inspect. This channel is independent of sun direction.

| Rear panel only | All three circuits |
|---|---|
| ![Dark foreground with light coming through the doorway](docs/images/threshold-outage.webp) | ![Warm and cool strips switched on](docs/images/threshold-restored.webp) |

**Switchable lights.** Each emitter has its own bake with the same geometry and a black sky.
The example adds the selected irradiance layers in linear RGB before exposure and switches
the visible emitter surfaces with them. It checks the sum against a [single bake with all
lights on](docs/images/threshold.webp). The gallery uses full atlases to test the idea.
Shipping one full atlas per light would be expensive.

For in-game switching, the optional `lamps` pass stores sparse contributions to
surfaces and probes in a single bake. Four visibility rays sample each downward strip.
When indirect lighting is enabled, surfaces also receive one diffuse bounce per strip.
Probes retain the direct contribution. The base atlas keeps the sky, sunlight and
static bounces. See the [format guide](docs/FORMAT.md) for layer composition.

| Direct strips | Strips with one diffuse bounce |
|---|---|
| ![Direct light from three strips](docs/images/direct.webp) | ![Diffuse light reaches the ceiling and shadowed surfaces](docs/images/switchable.webp) |

Both views approximate each rectangular emitter with a strip of the same integrated
intensity. The gallery compares their visible RGB pixels with the four-bounce reference
above and checks that adding the bounce reduces mean absolute error. Differences remain
near wide emitters, on the ceiling and in deep shadow.

### Reproduce the gallery

From the repository root, with Rust, a compute-capable GPU, Node.js 24+ and ImageMagick 7
(`magick` on PATH), run

```sh
node examples/gallery.mjs
```

Open `target/gallery/circuits.html` locally to compare all eight combinations at a fixed exposure.
The page embeds the rendered views and works offline. The [scene generator](examples/scenes.mjs)
writes neutral scenes to `target/gallery/`. The [preview renderer](examples/gallery.mjs) reads
the CLI output with the TypeScript package and regenerates the WebP files above.

Run `cargo test --release --workspace --locked` for the baker tests and
`node --test js/test/lamps.test.mjs` for the sparse layer decoder and RGB9E5 arithmetic.

The gallery checks relative L1 error across the indirect atlas against a 1.5% budget.
It also closes the 12 cm partition with the rear panel on and checks the brightest visible
foreground pixel against 0.1% linear display intensity. Small residual leaks remain possible,
particularly where a continuous floor crosses a wall.

## Use

```
cargo run --release -p lightbaker-cli -- scene.lbscene --out baked/ --cache .lbcache/
```

- `js/`: a dependency-free TypeScript package to write scenes and read bakes (UVs, the volume, a
  BC5 decoder for GPUs without it). It works with three.js but does not depend on it.
- [docs/FORMAT.md](docs/FORMAT.md): the scene and bake files.
- [docs/DESIGN.md](docs/DESIGN.md): how it bakes, and the engines it learns from.

Bake time depends on receiver area, atlas density, ray count and bounce count.
The CLI reports the number of tiles recomputed and elapsed time for each scene.

MIT licence.
