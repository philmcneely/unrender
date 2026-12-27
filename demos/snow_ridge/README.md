# Snow Ridge

This Blender Python demo reconstructs a 30-second, first-person climb from the
[snow ridge clip](https://cdn.openai.com/ctf-cdn/c1b47b69-e43f-4295-9a17-7978682536d5/e4decfd1-b7f3-4e69-b4a1-4569a4951156.mp4)
at the bottom of OpenAI's [Animating worlds](https://openai.com/index/animating-worlds/).
The camera and the snow near the climber come from measurements of that clip.
The terrain beyond the trail, climber, equipment, motion, materials, lighting and
sound are authored in Python. This is an independent reconstruction. OpenAI's
project files and production settings were unavailable.

## Build and inspect

Run these commands from the repository root with Blender 5.1.2 on your PATH.
Blender supplies Python, NumPy and all rendering tools. The build works offline.
The two files in [data](data/) are the only scene inputs.

```sh
blender -b --factory-startup --python-exit-code 1 -P demos/snow_ridge/run.py -- build
blender -b --factory-startup --python-exit-code 1 -P demos/snow_ridge/run.py -- check
blender -b --factory-startup --python-exit-code 1 -P demos/snow_ridge/run.py -- render
```

Open `output/snow_ridge/Snow_Ridge.blend` to scrub the baked motion, edit the
meshes or inspect the sound strips. The default render writes one 1280 × 720
Cycles frame to `output/snow_ridge/frames/A0418.png`. The shot runs at **30 fps**
for 900 frames. To see the axe enter the snow, scrub frames 410–418.

- `check` verifies the original input shapes, subframe camera poses, rig, snow
  contacts and packed audio. It expects the stock scene.
- `render --camera B --frames 418 418` shows the observer view. C looks across
  the crest and D follows the spike. A is the calibrated POV. The character
  was staged for A. Clothing and boots can intersect in reverse views.
- `--output PATH` after a stage selects a different workspace. Use the same path
  for all stages. Building again replaces the generated scene and sound files.
  Render and overlay stages skip existing frames unless passed `--overwrite`.
  Use a fresh directory after changes to avoid mixing takes.

## How the inputs were obtained

The reference is the standalone climb (1920 × 1080, 30 seconds, 1,800 source
frames). Its SHA-256 is
`7dffcc0a30e903b1cd9a1e2937566a6edecf7e7f8c8e414a96a59261c92b90fe`.
The video was used during measurement only. A source tick is a one-based
index into the observations. Blender frame `f` corresponds to tick `2*f - 1`.
Even ticks remain as half-frame keys, so contact timing survives the conversion.

### [guide.json](data/guide.json)

1. Resize the images to 1152 × 648. Match image features across overlapping
   frames and across longer time gaps. COLMAP estimated 185 camera poses,
   a shared `RADIAL_FISHEYE` lens and a sparse set of 3D landmarks. Its mean
   reprojection error was 0.315 pixels on the fitted features at this resolution.
   That number only describes the calibration subset.
2. Track projections of known landmarks into nearby frames with sparse
   Lucas–Kanade optical flow. Solve perspective-n-point (PnP) from the resulting
   2D–3D correspondences for the remaining 1,615 poses.
3. Estimate world up from the camera right axes across several views. Set zero
   heading at tick 1051. Fix the scale by assuming the camera was **1.60 m**
   vertically above a nearby snow patch at tick 601. A single moving camera
   leaves absolute size and the true horizon ambiguous.
4. Pick four views where the axe plant is visible (ticks 8, 507, 674 and 820).
   Fit a world-space location and local surface normal for each contact. Tick
   674 is a clear view after insertion. A chosen observation can differ from the
   instant of first contact.

| Key | Meaning |
| --- | --- |
| `poses` | 1,800 rows of `[x, y, z, qw, qx, qy, qz]`. Camera centres in metres, Z up, Blender camera-to-world rotation. Local −Z looks forward and +Y points up. |
| `original` | `[f, cx, cy, k1, k2]` in the working image. Pixel radius `r = f θ (1 + k1 θ² + k2 θ⁴)`, with θ in radians. [optics.py](scene/optics.py) fits the inverse for the Cycles fisheye. |
| `anchors` | Each `frame` is a source tick. `location` is in metres and `normal` is a unit vector in the same world space. |
| `lens`, `count` | The 14 mm perspective preview setting from the initial survey and the number of sparse points (46,002). The final POV uses `original`. |

The initial COLMAP and tracking jobs were separate offline steps. The demo
starts from the solved guide. Repeating the solve requires choosing views,
matching landmarks and establishing the same alignment and contact points.

### [snow_heights.csv](data/snow_heights.csv)

The reference cloud and the camera share the coordinate system above.
[fit_snow.py](fit_snow.py) implements the following fit.

1. For each of the 46,002 points, find the nearest camera position in XY.
   Keep points within 1.5 m horizontally and 0.26–3.60 m below it. Reject
   isolated points and points over 4 cm from the local 12-point median height.
2. Sample a 4 cm grid. Average the 20 nearest heights with weights
   `1 / (distance² + 0.0016)`. Multiply a weight by 0.003 if its height is over
   9 cm from the median. Require the nearest point within 18 cm and the eighth
   within 31 cm.
3. Blend the four local axe-contact planes into the grid out to 11.5 cm from
   each plant. Keep the inner 8 cm even where support is sparse. This yields
   27,342 samples. Remove the 697 samples where `x > 1.13` and
   `-1.18 < y < 0.66`, the area replaced by procedural terrain.

The CSV contains **26,645** rows of `x_m,y_m,z_m`. Each row gives a grid
position and its fitted elevation in metres. Full precision preserves the
grid assignment at cell boundaries. [ridge.py](scene/ridge.py) subtracts the
trail grade, fills small gaps, restores the slope and blends into authored
terrain. The code builds the mesh connectivity and materials. No vertex
colours, triangle lists, image textures or rendered frames are stored here.

To repeat just the height fit with your own aligned points, provide a CSV with
an `x_m,y_m,z_m` header and use a new output path. The source point cloud is
omitted. Running this step is optional.

```sh
blender -b --factory-startup --python-exit-code 1 -P demos/snow_ridge/fit_snow.py -- aligned_points.csv output/refit.csv
```

## Render the film and the breakdown

These stages take longer. The first command renders the complete POV. The
second encodes the clean film. The last two generate and composite two moving
mesh reveals and five English diagrams without changing the camera.

```sh
blender -b --factory-startup --python-exit-code 1 -P demos/snow_ridge/run.py -- render --frames 1 900
blender -b --factory-startup --python-exit-code 1 -P demos/snow_ridge/run.py -- encode
blender -b --factory-startup --python-exit-code 1 -P demos/snow_ridge/run.py -- overlays
blender -b --factory-startup --python-exit-code 1 -P demos/snow_ridge/run.py -- encode --annotated
```

The two local exports are `Ascent.mp4` and `Snow_Ridge_EN.mp4`. To sample the
breakdown, run `overlays --frames 315 315` and inspect the transparent PNGs
in `mesh/` and `notes/`. Eevee requires a working graphics context. Lettering
uses available system fonts with a Blender font fallback. The sound diagram
needs the default build with audio.

## Where to edit

| Area | Starting points |
| --- | --- |
| Scene order, timing and optics | [build](scene/build.py), [clock30](scene/clock30.py), [optics](scene/optics.py) |
| Trail, skyline and erosion | [ridge](scene/ridge.py), [mountains](scene/mountains.py), [erosion](scene/erosion.py). The west crest uses 37 manually picked image landmarks. |
| Climber and equipment | [human](scene/human.py), [balance](scene/balance.py), [movement](scene/movement.py), [boots](scene/boots.py), [glove](scene/glove.py), [axe](scene/axe.py) |
| Local snow compaction and fracture | [impacts](scene/impacts.py), [mpm](scene/mpm.py), [granular](scene/granular.py) |
| Light and camera response | [daylight](scene/daylight.py), [snowshader](scene/snowshader.py), [photography](scene/photography.py), [quality](scene/quality.py) |
| Synthetic breath, wind and contacts | [airway](scene/airway.py), [acoustics](scene/acoustics.py), [soundtrack](scene/soundtrack.py) |
| Geometry overlays and diagrams | [surface](breakdown/surface.py), [weave](breakdown/weave.py), [measure](breakdown/measure.py), [notes](breakdown/notes.py), [edit](breakdown/edit.py) |
