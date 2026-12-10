# Examples

All examples use only the public API. Python examples need NumPy only, except `showcase/`
(matplotlib / Pillow, installed with `pip install "factorized-noise[viz]"`). Each example takes an
optional output directory as its first argument (default `./example_output`). Set
`FGN_EXAMPLES_SMOKE=1` to run them at a tiny size.

| Python | What it shows |
| --- | --- |
| `python/01_basic_sampling.py` | the three samplers, 128-D sampling, input validation |
| `python/02_texture_grayscale.py` | a 2-D grayscale texture (PGM) |
| `python/03_heightmap_1024.py` | a 1024 × 1024 ridged heightmap with timing |
| `python/04_multiscale_terrain.py` | octave counts 1, 3, 6 |
| `python/05_ridged_mountains.py` | ridged mountains as a slice of a 4-D field |
| `python/06_cave_density.py` | 3-D cave density in bounded-memory blocks |
| `python/07_cloud_density.py` | cloud density with an envelope and a shadow image |
| `python/08_animated_slices.py` | animated 2-D slices of a 6-D field |
| `python/09_seamless_loop.py` | seamless loop through two extra coordinates, seam check |
| `python/10_compare_ranks.py` | sample statistics for several ranks |
| `python/11_analytical_gradients.py` | analytical gradient vs central differences |
| `python/12_incremental_editing.py` | cache updates vs full evaluation |
| `showcase/make_gallery.py` | the README gallery (matplotlib) |
| `showcase/make_loop_gif.py` | seamless animated GIF (Pillow) |
| `showcase/export_mesh_obj.py` | heightmap → OBJ mesh |

| Rust (`cargo run --release -p factorized-noise --example <name>`) | What it shows |
| --- | --- |
| `basic_sampling` | the three samplers and typed errors |
| `analytical_gradients` | exact gradient vs finite differences |
| `incremental_editing` | cache edits, atomic failure, rebuild |
| `compare_ranks` | rank statistics |
| `texture_pgm` | writes a grayscale texture |
| `parity_dump` | prints values used by the Python↔Rust parity test |

Timing and statistics printed by the examples are illustrations from one run on one machine.
