# Rigged Models Library

Phone-ready CC0 models curated from [Grab3D](https://grab3d.com), decimated
from ~300k–800k triangles to ~24k with 1024px base-color / 512px
normal+roughness textures, so other repos can pull them straight in.

**Live viewer:** https://sabertoothlyon.github.io/rigged-models/

## What's inside (70 models, ~105 MB total, all rigged)

| Group | Count | Notes |
| --- | ---: | --- |
| Animals | 15 | Rigged, 5 clips each — Arabian horse, wild boar, wolf, jaguar, snow leopard, grizzly, hyena, deer, camel, otter, Labrador, dachshund, hamster, Maine Coon, alpaca |
| Characters | 11 | Rigged walk/run — jungle explorer, fisherman, hooded rogue, dwarf, dragonkin, Krampus, yeti, troll, space marine, chef, medieval villager |
| Dinosaurs | 8 | Auto-rigged in-repo, idle/walk/run/roar (plesiosaur swim) — realistic T. rex, velociraptor, triceratops, stegosaurus, brachiosaurus, spinosaurus, pterodactyl, plesiosaur |
| Hawaiian Ocean | 14 | Auto-rigged in-repo, swim/pulse/snap/sway clips — humpback, dolphin, sea turtle (honu), great white, octopus, jellyfish, clownfish, crab, lobster, seal, kraken, corals |
| Pirate | 22 | Pirate captain + skeleton warrior rigged; parrot auto-rigged (idle/walk/fly/squawk); ships, hideout, treasure, cannon, cutlass, wheel, anchor, compass, map, rum barrel, tropical island, palm, lighthouse have functional prop rigs (sail/bob, open, fire, swing, steer, beacon, curl, sway…) |

All 70 models are rigged. 28 keep their Grab3D skeleton + clips through
decimation; the other 42 (dinosaurs, ocean animals, corals, parrot, and
pirate props — Grab3D offers no rigged variants of these) were auto-rigged
in-repo with [`tools/rig_static.py`](tools/rig_static.py): per-body-plan
skeletons placed from measured proportions, region-masked smoothed skin
weights, and procedural clips (idle/walk/run/roar, swim, fly, snap, sail,
open, fire, …). Forward is +Z, up is +Y. Manifest entries for these carry
a `rigging` field.

## Pull a model into another project

Every entry in [`manifest.json`](manifest.json) has a `pullUrl`:

```js
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
const gltf = await new GLTFLoader().loadAsync(
  'https://sabertoothlyon.github.io/rigged-models/models/arabian-horse.glb');
const mixer = new THREE.AnimationMixer(gltf.scene);
// clips: walk, run, idle, canter, jump
```

Or fetch the manifest and pick by slug/group:

```js
const lib = await (await fetch(
  'https://sabertoothlyon.github.io/rigged-models/manifest.json')).json();
const dinos = lib.models.filter(m => m.group === 'dinosaurs');
```

Manifest fields: `slug, name, group, file, thumb, bytes, sha256, triangles,
vertices, sourceTriangles, rigged, joints, animations, dimensionsMeters,
license, sourcePage, sourceFile, sourceBytes, origin, decimation, pullUrl`.

Deep-link the viewer: `?model=realistic-t-rex`, `?model=pirate`, …

## Decimation

Meshoptimizer simplification via glTF-Transform (weld → simplify to ~24k
triangles → resample animations → texture resize), with a cluster-merge
fallback (skin weights averaged per cluster) for furry shells whose topology
blocks edge-collapse simplification (wolf, grizzly, snow leopard, hyena,
Maine Coon, troll, wild boar). Skeletons and clips are untouched.

## License

All models are **CC0 1.0** (public domain) from Grab3D — no attribution
required, commercial use and redistribution allowed. Each manifest entry
links its Grab3D source page and carries the origin/AI disclosure Grab3D
publishes for that model. Viewer code is Andy's; Three.js is vendored
under `lib/`.
