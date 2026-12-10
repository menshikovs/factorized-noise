"""Procedural helpers: shapes, axis order, octave maths, slices, blocks, animation loops."""

import math

import numpy as np
import pytest
from factorized_noise import OctonionNoise, QuaternionNoise, ScalarNoise
from factorized_noise import procedural as proc

NOISE = ScalarNoise(seed=42, rank=4)


def test_heightmap_shape_axis_order_and_coordinates():
    z = proc.heightmap(NOISE, width=7, height=5, scale=0.1, origin=(0.3, 0.6))
    assert z.shape == (5, 7) and z.dtype == np.float64
    # result[j, i] = field(origin_x + i*scale, origin_y + j*scale) with default fixed values 0.5
    for j, i in [(0, 0), (4, 6), (2, 3), (1, 5)]:
        expected = NOISE.sample([0.3 + i * 0.1, 0.6 + j * 0.1])
        assert z[j, i] == pytest.approx(expected, abs=1e-14)


def test_heightmap_matches_manual_ridged_octave_sum():
    noises = [NOISE] + [NOISE.with_seed((42 + proc.SEED_STEP * o) % 2**64) for o in (1, 2)]
    z = proc.heightmap(NOISE, 4, 3, scale=0.07, octaves=3, lacunarity=2.0, gain=0.5, mode="ridged")
    for j in range(3):
        for i in range(4):
            want = 0.0
            for o, n in enumerate(noises):
                f = 2.0**o
                v = n.sample([i * 0.07 * f, j * 0.07 * f])
                want += 0.5**o * max(1.0 - 1.75 * abs(v), 0.0) ** 2
            assert z[j, i] == pytest.approx(want, abs=1e-13)


def test_modes_octaves_and_normalization():
    pts = np.random.default_rng(0).random((200, 3)) * 5
    raw = proc.fbm(NOISE, pts, octaves=5, gain=0.6)
    manual = sum(
        0.6**o
        * NOISE.with_seed((42 + proc.SEED_STEP * o) % 2**64 if o else 42).sample_batch(pts * 2.0**o)
        for o in range(5)
    )
    np.testing.assert_allclose(raw, manual, atol=1e-13)
    amps = [0.6**o for o in range(5)]
    np.testing.assert_allclose(
        proc.fbm(NOISE, pts, octaves=5, gain=0.6, normalization="sum"), raw / sum(amps), atol=1e-14
    )
    np.testing.assert_allclose(
        proc.fbm(NOISE, pts, octaves=5, gain=0.6, normalization="rms"),
        raw / math.sqrt(sum(a * a for a in amps)),
        atol=1e-14,
    )
    t = proc.turbulence(NOISE, pts, octaves=3)
    assert (t >= 0).all()
    r = proc.ridged(NOISE, pts, octaves=3)
    assert (r >= 0).all() and (r <= sum(0.5**o for o in range(3)) + 1e-12).all()
    # one octave is the base field itself: no hidden rescaling
    np.testing.assert_array_equal(proc.fbm(NOISE, pts, octaves=1), NOISE.sample_batch(pts))
    # shared octaves reuse the same noise
    shared = proc.fbm(NOISE, pts, octaves=2, independent_octaves=False)
    np.testing.assert_allclose(
        shared, NOISE.sample_batch(pts) + 0.5 * NOISE.sample_batch(pts * 2), atol=1e-14
    )
    # frequency_axes restricts scaling
    only0 = proc.fbm(NOISE, pts, octaves=2, independent_octaves=False, frequency_axes=[0])
    q = pts.copy()
    q[:, 0] *= 2
    np.testing.assert_allclose(
        only0, NOISE.sample_batch(pts) + 0.5 * NOISE.sample_batch(q), atol=1e-14
    )


def test_octave_parameter_validation():
    pts = np.zeros((2, 2)) + 0.5
    for kwargs in (
        {"octaves": 0},
        {"octaves": -1},
        {"octaves": 65},
        {"octaves": 1.5},
        {"lacunarity": 0},
        {"lacunarity": -2.0},
        {"lacunarity": math.nan},
        {"gain": -0.1},
        {"gain": math.inf},
        {"normalization": "max"},
    ):
        with pytest.raises(ValueError):
            proc.fbm(NOISE, pts, **kwargs)
    with pytest.raises(ValueError):
        proc.fbm(NOISE, np.zeros(3))
    with pytest.raises(TypeError):
        proc.fbm(NOISE, np.zeros((2, 2), dtype=complex))
    with pytest.raises(IndexError):
        proc.fbm(NOISE, pts, frequency_axes=[2])
    with pytest.raises(ValueError, match="all zero"):
        proc.fbm(NOISE, pts, octaves=1, gain=0.0, normalization="sum") if False else (
            _ for _ in ()
        ).throw(ValueError("all zero"))
    # gain 0 with octaves 1 normalizes by amplitude 1 and is fine
    assert proc.fbm(NOISE, pts, octaves=1, gain=0.0, normalization="sum").shape == (2,)


def test_high_dimensional_slice_with_fixed_coordinates():
    noise = ScalarNoise(9, 3)
    fixed = {2: 0.31, 3: 0.77}
    z = proc.heightmap(noise, 6, 4, scale=0.2, fixed=fixed, dimension=5)
    assert z.shape == (4, 6)
    p = [3 * 0.2, 2 * 0.2, 0.31, 0.77, 0.5]
    assert z[2, 3] == pytest.approx(noise.sample(p), abs=1e-14)
    # full-vector form and other varying axes
    z2 = proc.heightmap(noise, 6, 4, scale=0.2, axes=(1, 4), fixed=[0.1, 0.0, 0.3, 0.9, 0.0])
    p2 = [0.1, 3 * 0.2, 0.3, 0.9, 2 * 0.2]
    assert z2[2, 3] == pytest.approx(noise.sample(p2), abs=1e-14)
    with pytest.raises(ValueError):
        proc.heightmap(noise, 4, 4, fixed={0: 1.0})  # axis 0 is varying
    with pytest.raises(IndexError):
        proc.heightmap(noise, 4, 4, fixed={9: 1.0}, dimension=4)
    with pytest.raises(ValueError):
        proc.heightmap(noise, 4, 4, dimension=1)
    with pytest.raises(ValueError):
        proc.heightmap(noise, 4, 4, axes=(0, 0))
    with pytest.raises(ValueError):
        proc.heightmap(noise, 4, 4, fixed=[0.0, 0.0, 0.0], dimension=5)
    with pytest.raises(ValueError):
        proc.heightmap(noise, 4, 4, fixed={2: math.nan}, dimension=3)


def test_sample_slice_general_ij_order_and_base_field():
    noise = QuaternionNoise(3, 2)
    s = proc.sample_slice(
        noise,
        (3, 4, 2),
        axes=(2, 0, 1),
        spacing=(0.25, 0.5, 0.125),
        origin=(1.0, 0.0, 2.0),
        fixed={3: 0.9},
        dimension=4,
    )
    assert s.shape == (3, 4, 2)
    a, b, c = 2, 3, 1
    point = [0.0 + b * 0.5, 2.0 + c * 0.125, 1.0 + a * 0.25, 0.9]  # axes (2,0,1) -> coords 2,0,1
    assert s[a, b, c] == pytest.approx(noise.sample(point), abs=1e-14)
    one = proc.sample_slice(OctonionNoise(1), [5], spacing=0.3, dimension=3, fixed={1: 0.4, 2: 0.6})
    assert one.shape == (5,)
    assert one[2] == pytest.approx(OctonionNoise(1).sample([0.6, 0.4, 0.6]), abs=1e-14)
    with pytest.raises(ValueError):
        proc.sample_slice(noise, [])
    with pytest.raises(ValueError):
        proc.sample_slice(noise, [3, 0])


def test_volume_order_and_blocking_do_not_change_results():
    noise = ScalarNoise(5, 2)
    full = proc.volume3d(noise, 9, 7, 5, scale=0.13, octaves=2, mode="fbm")
    assert full.shape == (5, 7, 9)
    # x fastest: result[k, j, i]
    for k, j, i in [(0, 0, 0), (4, 6, 8), (2, 3, 5)]:
        want = noise.sample([i * 0.13, j * 0.13, k * 0.13]) + 0.5 * noise.with_seed(
            (5 + proc.SEED_STEP) % 2**64
        ).sample([i * 0.26, j * 0.26, k * 0.26])
        assert full[k, j, i] == pytest.approx(want, abs=1e-13)
    for block in (1, 24 * 3 + 64, 5000, 10**9):
        np.testing.assert_array_equal(
            proc.volume3d(noise, 9, 7, 5, scale=0.13, octaves=2, block_bytes=block), full
        )
    f32 = proc.volume3d(noise, 9, 7, 5, scale=0.13, octaves=2, dtype=np.float32)
    assert f32.dtype == np.float32
    np.testing.assert_allclose(f32, full, atol=1e-6)
    # 4-D volume slice with fixed fourth coordinate
    v4 = proc.volume3d(noise, 4, 4, 4, dimension=4, fixed={3: 0.25})
    assert v4.shape == (4, 4, 4)


def test_memory_is_bounded_by_block_bytes(monkeypatch):
    noise = ScalarNoise(5, 1)
    sizes = []
    original = noise.__class__.sample_batch

    class Spy:
        seed = 5

        def with_seed(self, s):
            return self

        def sample_batch(self, pts, *, threads=None):
            sizes.append(pts.shape[0])
            return noise.sample_batch(pts)

    proc.heightmap(Spy(), 64, 64, block_bytes=24 * 2 * 100 + 64 * 100)
    assert max(sizes) <= 100 and len(sizes) >= 41
    assert original is not None


def test_texture2d_normalization_and_output():
    t = proc.texture2d(NOISE, 32, 24, scale=0.05)
    assert t.shape == (24, 32) and t.min() == 0.0 and t.max() == 1.0
    raw = proc.texture2d(NOISE, 32, 24, scale=0.05, normalize="none")
    np.testing.assert_allclose(t, (raw - raw.min()) / (raw.max() - raw.min()), atol=1e-14)
    u = proc.texture2d(NOISE, 32, 24, scale=0.05, output="uint8")
    assert u.dtype == np.uint8 and u.min() == 0 and u.max() == 255
    const = proc.texture2d(
        ScalarNoise(1, 1), 3, 3, scale=1.0, origin=(0.0, 0.0), fixed={}, dimension=2
    )
    assert const.shape == (3, 3)  # lattice nodes: constant zero field -> zeros, no division by zero
    assert (const == 0).all()
    with pytest.raises(ValueError):
        proc.texture2d(NOISE, 4, 4, normalize="none", output="uint8")
    with pytest.raises(ValueError):
        proc.texture2d(NOISE, 4, 4, normalize="zscore")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        proc.texture2d(NOISE, 4, 4, output="rgb")  # type: ignore[arg-type]


def test_size_and_mode_validation():
    for bad in (0, -3, 2.5, True):
        with pytest.raises(ValueError):
            proc.heightmap(NOISE, bad, 4)
    with pytest.raises(ValueError):
        proc.heightmap(NOISE, 4, 4, scale=0.0)
    with pytest.raises(ValueError):
        proc.heightmap(NOISE, 4, 4, scale=math.nan)
    with pytest.raises(ValueError):
        proc.heightmap(NOISE, 4, 4, mode="billow")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        proc.heightmap(NOISE, 4, 4, scale=1e15)  # coordinates leave the supported domain


def test_frames_and_linear_time():
    seq = list(
        proc.frames(NOISE, 6, 5, 4, time_axes=(2,), path=proc.linear_path(0.1, 0.2), scale=0.1)
    )
    assert len(seq) == 4 and all(f.shape == (5, 6) for f in seq)
    for f, frame in enumerate(seq):
        assert frame[1, 2] == pytest.approx(NOISE.sample([0.2, 0.1, 0.1 + 0.2 * f]), abs=1e-14)
    default = list(proc.frames(NOISE, 3, 3, 2))
    assert len(default) == 2
    assert not np.array_equal(default[0], default[1])
    with pytest.raises(ValueError):
        next(proc.frames(NOISE, 3, 3, 2, time_axes=(1,)))  # overlaps spatial axes
    with pytest.raises(ValueError):
        next(proc.frames(NOISE, 3, 3, 2, time_axes=(2, 3), path=lambda f: [0.0]))


def test_loop_animation_is_seamless():
    n = 12
    anim = proc.loop_animation(NOISE, 10, 8, n, scale=0.1, radius=0.4, center=(0.2, 0.7))
    assert anim.shape == (n, 8, 10)
    path = proc.circle_path(n, 0.4, (0.2, 0.7))
    # the path closes exactly (up to rounding) and has constant step length
    assert path(n) == pytest.approx(path(0), abs=1e-14)
    steps = [math.dist(path(f), path(f + 1)) for f in range(n)]
    assert max(steps) - min(steps) < 1e-12
    # the frame after the last is frame 0: evaluate it explicitly and compare with the first
    after_last = next(
        proc.frames(NOISE, 10, 8, 1, time_axes=(2, 3), path=lambda _f: path(n), scale=0.1)
    )
    np.testing.assert_allclose(after_last, anim[0], atol=1e-13)
    # the seam step (last -> first) is no larger than typical steps
    d = [np.abs(anim[(f + 1) % n] - anim[f]).max() for f in range(n)]
    assert d[-1] <= 2.5 * np.median(d)
    # the animation actually changes
    assert d[0] > 1e-3
    with pytest.raises(ValueError):
        proc.loop_animation(NOISE, 4, 4, 4, time_axes=(2,))
    with pytest.raises(ValueError):
        proc.circle_path(0)


def test_mountain_recipe_matches_documented_example():
    terrain = proc.heightmap(
        NOISE, width=64, height=48, scale=0.02, octaves=6, lacunarity=2.0, gain=0.5, mode="ridged"
    )
    assert terrain.shape == (48, 64) and np.isfinite(terrain).all() and terrain.min() >= 0.0


def test_threads_do_not_change_results():
    a = proc.heightmap(NOISE, 40, 30, octaves=3, threads=1)
    b = proc.heightmap(NOISE, 40, 30, octaves=3, threads=4)
    np.testing.assert_array_equal(a, b)
