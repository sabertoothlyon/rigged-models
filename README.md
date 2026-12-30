# Rigged Models Library

Phone-ready models other repos can pull straight in: CC0 models curated
from [Grab3D](https://grab3d.com) decimated from ~300k–800k triangles to
~24k, plus 9 rigged dinosaurs from dinosaur-game-mint (Mint.gg CC0
meshes auto-rigged with Idle/Walk/Run/Roar; Tyrannosaurus is BlendSwap
CC BY 3.0, Fan Art / non-commercial).

**Live viewer:** https://sabertoothlyon.github.io/rigged-models/

**Rigged showcase:** https://sabertoothlyon.github.io/rigged-models/showcase.html — gallery of the procedural rig families (prehistoric, flora-test wildlife, Paleo Seas, Blender 20-bone raptor GLB viewer, Kualoa herds) with rig types and 15-term animation checklists, plus this library.

## What's inside (79 models, all rigged)

| Group | Count | Notes |
| --- | ---: | --- |
| Animals | 15 | Rigged, 5 clips each — Arabian horse, wild boar, wolf, jaguar, snow leopard, grizzly, hyena, deer, camel, otter, Labrador, dachshund, hamster, Maine Coon, alpaca |
| Characters | 11 | Rigged walk/run — jungle explorer, fisherman, hooded rogue, dwarf, dragonkin, Krampus, yeti, troll, space marine, chef, medieval villager |
| Dinosaurs | 17 | 9 rigged Mint (velociraptor, triceratops, stegosaurus, spinosaurus, parasaurolophus, brachiosaurus, ankylosaurus, allosaurus, tyrannosaurus — Idle/Walk/Run/Roar) + 8 auto-rigged Grab3D:  Auto-rigged in-repo, idle/walk/run/roar (plesiosaur swim) — realistic T. rex, velociraptor, triceratops, stegosaurus, brachiosaurus, spinosaurus, pterodactyl, plesiosaur |
| Hawaiian Ocean | 14 | Auto-rigged in-repo, swim/pulse/snap/sway clips — humpback, dolphin, sea turtle (honu), great white, octopus, jellyfish, clownfish, crab, lobster, seal, kraken, corals |
| Pirate | 22 | Pirate captain + skeleton warrior rigged; parrot auto-rigged (idle/walk/fly/squawk); ships, hideout, treasure, cannon, cutlass, wheel, anchor, compass, map, rum barrel, tropical island, palm, lighthouse have functional prop rigs (sail/bob, open, fire, swing, steer, beacon, curl, sway…) |

All 79 models are rigged. 28 keep their Grab3D skeleton + clips through
decimation and 9 Mint dinosaurs bring their runner rigs; the other 42 (dinosaurs, ocean animals, corals, parrot, and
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

Grab3D and Mint models are **CC0 1.0** (public domain) — no attribution
required, commercial use and redistribution allowed. Exception:
`mint-tyrannosaurus` is BlendSwap "low-poly t-rex" #87231 under
**CC BY 3.0, Fan Art / non-commercial** — credit it and keep it
non-commercial. Each manifest entry carries its own `license`, source
page and origin disclosure. Viewer code is Andy's; Three.js is vendored
under `lib/`.
