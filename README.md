# Rigged Models Library

Phone-ready CC0 models curated from [Grab3D](https://grab3d.com), decimated
from ~300k–800k triangles to ~24k with 1024px base-color / 512px
normal+roughness textures, so other repos can pull them straight in.

**Live viewer:** https://sabertoothlyon.github.io/rigged-models/

## What's inside (70 models, ~90 MB total)

| Group | Count | Notes |
| --- | ---: | --- |
| Animals | 15 | Rigged, 5 clips each — Arabian horse, wild boar, wolf, jaguar, snow leopard, grizzly, hyena, deer, camel, otter, Labrador, dachshund, hamster, Maine Coon, alpaca |
| Characters | 11 | Rigged walk/run — jungle explorer, fisherman, hooded rogue, dwarf, dragonkin, Krampus, yeti, troll, space marine, chef, medieval villager |
| Dinosaurs | 8 | Static — realistic T. rex, velociraptor, triceratops, stegosaurus, brachiosaurus, spinosaurus, pterodactyl, plesiosaur |
| Hawaiian Ocean | 14 | Static — humpback, dolphin, sea turtle (honu), great white, octopus, jellyfish, clownfish, crab, lobster, seal, kraken, corals |
| Pirate | 22 | Pirate captain + skeleton warrior rigged; ships, hideout, treasure, cannon, cutlass, wheel, anchor, compass, map, rum barrel, parrot, tropical island, palm, lighthouse static |

28 models are rigged (skeleton + animation clips preserved through
decimation); the rest are static props/creatures — Grab3D does not offer
rigged variants of the dinosaurs or ocean animals.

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
