import math

import cv2

import numpy as np
import pytest
import torch
from skimage.metrics import peak_signal_noise_ratio

from satsr import protocol
from satsr.degrade import degrade, sensor_sigma
from satsr.methods import NetSR, build, tiled_forward
from satsr.metrics import ergas, evaluate, psnr, sam
from satsr.models.imdn_arch import IMDN, load_state

RNG = np.random.default_rng(0)


def rand_img(h=120, w=120):
    return RNG.integers(0, 256, (h, w, 3), dtype=np.uint8)


def test_psnr_matches_skimage():
    a, b = rand_img(), rand_img()
    assert psnr(a, b) == pytest.approx(peak_signal_noise_ratio(a, b, data_range=255), abs=1e-9)
    assert psnr(a, a) == math.inf


def test_ergas_and_sam_are_zero_for_identical_images():
    a = rand_img()
    assert ergas(a, a, 4) == 0.0
    assert sam(a, a) == pytest.approx(0.0, abs=1e-5)


def test_sam_ignores_brightness_scaling():
    a = RNG.integers(20, 120, (50, 50, 3)).astype(np.uint8)
    assert sam(a * 2, a) == pytest.approx(0.0, abs=1e-5)


@pytest.mark.parametrize("scale", protocol.SCALES)
def test_sensor_sigma_gives_target_mtf(scale):
    sigma = sensor_sigma(scale)
    f = 1 / (2 * scale)
    mtf = math.exp(-2 * math.pi**2 * sigma**2 * f**2) * np.sinc(0.5)
    assert mtf == pytest.approx(protocol.MTF_AT_NYQUIST, rel=1e-9)
    assert sigma == pytest.approx(0.3905 * scale, rel=1e-3)


@pytest.mark.parametrize("deg", [d for d, v in protocol.DEGRADATIONS.items() if not v.get("real")])
@pytest.mark.parametrize("scale", protocol.SCALES)
def test_degrade_shape_and_constant(deg, scale):
    hr = np.full((100, 60, 3), 77, np.uint8)
    lr = degrade(hr, scale, deg)
    assert lr.shape == (100 // scale, 60 // scale, 3) and lr.dtype == np.uint8
    assert np.all(lr == 77)


def test_degrade_rejects_indivisible_size():
    with pytest.raises(ValueError):
        degrade(rand_img(101, 100), 2)


def test_evaluate_perfect_reconstruction():
    hr = rand_img(100, 100)
    lr = degrade(hr, 4)
    m = evaluate(hr, hr, lr, 4, "sensor")
    assert m["psnr"] == math.inf and m["ssim"] == pytest.approx(1.0) and m["lr_psnr"] == math.inf


@pytest.mark.skipif(not (protocol.WEIGHTS_DIR / "imdn" / "IMDN_x4.pth").exists(), reason="weights not present")
@pytest.mark.parametrize("scale", [2, 3, 4])
def test_upstream_imdn_weights_load_strictly(scale):
    m = IMDN(upscale=scale)
    m.load_state_dict(load_state(protocol.WEIGHTS_DIR / "imdn" / f"IMDN_x{scale}.pth"), strict=True)
    assert sum(p.numel() for p in m.parameters()) > 690_000


def test_tiled_forward_matches_whole_image():
    torch.manual_seed(0)
    m = IMDN(upscale=4, nf=16, num_modules=2).eval()
    x = torch.rand(1, 3, 70, 90)
    with torch.inference_mode():
        full = m(x)
        tiled = tiled_forward(m, x, 4, tile=40, overlap=12)
    # IMDN's channel attention uses whole-image statistics, so tiling is not
    # bit-exact; the interiors still agree closely.
    assert tiled.shape == full.shape
    assert (tiled - full).abs().mean() < 0.02


def test_netsr_plans():
    m = build("imdn_div2k")
    assert m.plan(10) == [4] and m.plan(4) == [4] and m.plan(2) == [2]
    c = build("imdn_div2k_cascade")
    assert c.plan(10) == [2, 2, 2] and c.plan(4) == [2, 2]


def test_netsr_upscale_shape_with_bicubic_remainder():
    torch.manual_seed(0)
    net = NetSR("t", "t", "regression CNN", {4: lambda: IMDN(upscale=4, nf=16, num_modules=1)}, plans={10: [4]})
    lr = rand_img(20, 30)
    sr = net.upscale(lr, 10)
    assert sr.shape == (200, 300, 3) and sr.dtype == np.uint8


# --- building scores (satsr/buildscore.py, satsr/labels.py) ---

from affine import Affine  # noqa: E402

from satsr import buildscore  # noqa: E402
from satsr.labels import plausible, rasterise  # noqa: E402


def _blocks():
    """A 200x200 instance raster with three square buildings of 25, 225 and 900 m2 (0.5 m pixels)."""
    lab = np.zeros((200, 200), np.uint16)
    lab[10:20, 10:20] = 1       # 100 px = 25 m2, small
    lab[50:80, 50:80] = 2       # 900 px = 225 m2, medium
    lab[120:180, 120:180] = 3   # 3600 px = 900 m2, large
    return lab


def test_identical_output_scores_perfectly():
    lab = _blocks()
    p = (lab > 0).astype(np.float32)
    ref = buildscore.Reference(p, lab)
    s = buildscore.score(ref, p, crop=4)
    assert ref.shift == (0, 0)
    assert s["b_f1"] == 1.0 and s["invented"] == 0
    assert all(s[f"found_{c}"] == s[f"visible_{c}"] == 1 for c in buildscore.CLASSES)


def test_blurred_output_loses_the_small_building_first():
    lab = _blocks()
    p = (lab > 0).astype(np.float32)
    ref = buildscore.Reference(p, lab)
    soft = cv2.GaussianBlur(p, (0, 0), 6)
    s = buildscore.score(ref, soft, crop=4)
    assert s["found_small"] == 0 and s["found_large"] == 1


def test_invented_building_is_counted():
    lab = _blocks()
    p = (lab > 0).astype(np.float32)
    ref = buildscore.Reference(p, lab)
    out = p.copy()
    out[100:112, 20:32] = 1     # 144 px = 36 m2, nowhere near a real building
    out[47:49, 50:80] = 1       # a fringe on a real building is not an invention
    s = buildscore.score(ref, out, crop=4)
    assert s["invented"] == 1


def test_footprints_are_aligned_to_the_detector():
    lab = _blocks()
    p = buildscore.shift((lab > 0).astype(np.float32), 3, -2)    # the image sees them 1.5 m down, 1 m left
    ref = buildscore.Reference(p, lab)
    assert ref.shift == (3, -2)
    assert ref.footprint_f1 == 1.0


def test_rasterise_puts_a_square_where_it_belongs():
    # a 10 m square whose corner is 5 m from the tile's top-left corner, in a metric CRS
    t = Affine(0.5, 0, 500000, 0, -0.5, 4000000)
    ring = np.array([[500005, 3999995], [500015, 3999995], [500015, 3999985], [500005, 3999985], [500005, 3999995]], float)
    from rasterio.warp import transform as wt
    lon, lat = wt("EPSG:32633", "EPSG:4326", ring[:, 0].tolist(), ring[:, 1].tolist())
    lab = rasterise([np.column_stack([lon, lat])], t, "EPSG:32633")
    ys, xs = np.nonzero(lab)
    assert lab.max() == 1 and abs(len(ys) - 400) <= 42
    assert ys.min() in (10, 11) and xs.min() in (10, 11) and ys.max() in (29, 30) and xs.max() in (29, 30)


def test_plausible_rejects_huge_and_ragged_polygons():
    square = np.array([[0, 0], [20, 0], [20, 20], [0, 20]], float)            # 100 m2 at 0.5 m
    assert plausible(square, 0.25)
    assert not plausible(square * 20, 0.25)                                    # 40,000 m2
    comb = np.array([[0, 0], [100, 0], [100, 2], [2, 2], [2, 100], [0, 100]], float)   # thin L, solidity ~0.04
    assert not plausible(comb, 0.25)


def test_a_blob_over_the_block_does_not_outline_small_buildings():
    lab = _blocks()
    p = (lab > 0).astype(np.float32)
    ref = buildscore.Reference(p, lab)
    blob = np.ones_like(p)
    s = buildscore.score(ref, blob, crop=4)
    assert s["found_small"] == 0 and s["found_medium"] == 0
    assert s["b_recall"] == 1.0 and s["b_precision"] < 0.2


def test_touching_buildings_merged_in_one_mask_are_both_outlined():
    lab = np.zeros((120, 120), np.uint16)
    lab[40:60, 30:50] = 1       # 400 px = 100 m2
    lab[40:60, 50:70] = 2       # shares a wall with 1
    p = (lab > 0).astype(np.float32)
    ref = buildscore.Reference(p, lab)
    s = buildscore.score(ref, p, crop=4)
    assert s["visible_medium"] == 2 and s["found_medium"] == 2


# --- phase 2: 0.5 m to finer grids (satsr/finerun.py, satsr/finedata.py) ---

from satsr import finerun  # noqa: E402
from satsr.finedata import utm_epsg  # noqa: E402


def test_fine_levels_have_the_protocol_sizes():
    f = protocol.FINE
    px = round(f["tile_m"] / f["truth_gsd_m"])
    truth = RNG.integers(0, 256, (px, px, 3), dtype=np.uint8)
    assert finerun.level(truth, f["input_gsd_m"]).shape[0] == 240
    assert [finerun.level(truth, g).shape[0] for g in f["targets_gsd_m"]] == [300, 400, 600, 1200]


def test_native_scale_is_the_smallest_that_reaches_the_target():
    m = build("imdn_div2k", "cpu")                      # x2, x3, x4
    assert [finerun.native_for(m, 0.5 / g) for g in (0.4, 0.3, 0.2, 0.1)] == [2, 2, 3, 4]
    assert finerun.native_for(build("bicubic", "cpu"), 2.5) == 0


def test_to_grid_keeps_a_flat_image_flat():
    img = np.full((480, 480, 3), 93, np.uint8)
    assert np.all(finerun.to_grid(img, 300) == 93) and np.all(finerun.to_grid(img, 1200) == 93)


def test_utm_zone():
    assert utm_epsg(35.5, 33.9) == 32636 and utm_epsg(-3.5, 36.7) == 32630


# --- phase-2 real pairs and fidelity measures ---

from satsr import fidelity, realfine  # noqa: E402


def test_ncc_offset_finds_a_subpixel_shift():
    rng = np.random.default_rng(3)
    big = cv2.GaussianBlur(rng.random((140, 140)).astype(np.float32), (0, 0), 2.0)
    m = np.float32([[1, 0, -10.3], [0, 1, -7.6]])               # template = big moved by (-10.3, -7.6)
    tpl = cv2.warpAffine(big, m, (100, 100), flags=cv2.INTER_CUBIC)
    dx, dy, peak = realfine.ncc_offset(tpl, big)
    assert abs(dx - 10.3) < 0.15 and abs(dy - 7.6) < 0.15 and peak > 0.95


def test_colour_lut_maps_one_distribution_onto_another():
    src = RNG.integers(0, 128, (64, 64, 3), dtype=np.uint8)
    ref = (src.astype(np.int32) * 2).clip(0, 255).astype(np.uint8)
    out = realfine.apply_lut(src, realfine.colour_lut(src, ref))
    assert np.abs(out.astype(int) - ref.astype(int)).mean() < 2


def test_fidelity_scores_identity_and_blur():
    img = cv2.resize(rand_img(60, 60), (240, 240), interpolation=cv2.INTER_CUBIC)
    assert fidelity.sharpness_ratio(img, img) == pytest.approx(1.0)
    assert fidelity.invented_lost(img, img) == (0.0, 0.0)
    soft = cv2.GaussianBlur(img, (0, 0), 3)
    assert fidelity.sharpness_ratio(soft, img) < 0.6
    inv, lost = fidelity.invented_lost(soft, img)
    assert lost > 20 and inv < lost


def test_sharpening_moves_lost_detail_but_not_true_detail():
    """The reason true_detail exists (AUDIT.md, F1)."""
    truth = cv2.resize(rand_img(240, 240) // 2 + 64, (600, 600), interpolation=cv2.INTER_CUBIC)
    x = cv2.resize(truth, (240, 240), interpolation=cv2.INTER_AREA)
    soft, sharp = (build(n).upscale_to(x, 600, 600) for n in ("bicubic", "bicubic_sharp2"))
    assert fidelity.invented_lost(sharp, truth)[1] < 0.8 * fidelity.invented_lost(soft, truth)[1]
    a, b = fidelity.true_detail(soft, truth, 2.5), fidelity.true_detail(sharp, truth, 2.5)
    assert abs(a[0] - b[0]) < 0.01 and abs(a[1] - b[1]) < 0.02
    assert fidelity.true_detail(truth, truth, 2.5) == pytest.approx((1.0, 1.0))


def test_cluster_interval_covers_the_truth_95_percent_of_the_time():
    rng = np.random.default_rng(1)
    hits = 0
    for _ in range(1500):
        _, lo, hi, _ = fidelity.cluster_ci({str(i): [v] for i, v in enumerate(rng.normal(0, 1, 7))})
        hits += lo <= 0 <= hi
    assert 0.93 < hits / 1500 < 0.97


def test_training_patches_repeat_exactly():
    from satsr.train2 import degrade_truth
    t = rand_img(100, 100)
    a, b = (degrade_truth(t, 0.5, 2.0, None, seed=7) for _ in range(2))
    assert np.array_equal(a, b) and not np.array_equal(a, degrade_truth(t, 0.5, 2.0, None, seed=8))


def test_cluster_ci_counts_clusters_not_tiles():
    many = {"a": [1.0] * 50, "b": [-1.0] * 50}
    m, lo, hi, k = fidelity.cluster_ci(many)
    assert k == 2 and m == pytest.approx(0.0) and lo <= -0.99 and hi >= 0.99


def test_calibration_recovers_a_known_blur():
    from satsr import calibrate
    ref = cv2.resize(rand_img(200, 200), (400, 400), interpolation=cv2.INTER_CUBIC)
    for true_s in (0.4, 0.9):
        lr = np.clip(np.rint(calibrate.shrink(ref, 160, true_s)), 0, 255).astype(np.uint8)
        assert abs(calibrate.fit(lr, ref)["sigma"] - true_s) <= 0.1
        # the spectral fit ignores where things are: a 2 px shift must not change it
        assert abs(calibrate.fit(np.roll(lr, 2, axis=1), ref)["sigma"] - true_s) <= 0.1


def test_local_alignment_undoes_a_known_shift():
    from satsr.fidelity import align_to, displacement
    img = cv2.resize(rand_img(100, 100), (300, 300), interpolation=cv2.INTER_CUBIC)
    moved = np.roll(img, (3, -2), axis=(0, 1))          # the reference, displaced
    field = displacement(img, moved, patch=40, reach=8)
    inner = slice(20, -20)
    assert np.allclose(np.median(field[0][inner, inner]), 3, atol=0.5)
    assert np.allclose(np.median(field[1][inner, inner]), -2, atol=0.5)
    back = align_to(moved, field)
    assert psnr(back[inner, inner], img[inner, inner]) > psnr(moved[inner, inner], img[inner, inner]) + 10



needs_p2 = pytest.mark.skipif(not (protocol.WEIGHTS_DIR / "phase2" / "imdn_p2.pth").exists(), reason="imdn_p2 weights not on this machine")


def _uneven(h=300, w=420):
    """Half flat water, half busy town: the two halves give IMDN's attention very different statistics."""
    img = cv2.resize(rand_img(h // 3, w // 3), (w, h), interpolation=cv2.INTER_CUBIC)
    img[:, : w // 2] = (30, 50, 70)
    return img


@needs_p2
def test_a_large_scene_does_not_depend_on_where_its_windows_fall():
    from satsr.enhance import Enhancer
    e = Enhancer("imdn_p2", 2.5, "cpu", half=False, tile=128, whole_px=1)
    img, parts = _uneven(), []
    e.scene(lambda y0, y1, x0, x1: img[y0:y1, x0:x1], *img.shape[:2], lambda Y, X, p: parts.append((Y, X, p)))
    out = np.zeros((750, 1050, 3), np.uint8)
    covered = np.zeros((750, 1050), int)
    for Y, X, p in parts:
        out[Y:Y + p.shape[0], X:X + p.shape[1]] = p
        covered[Y:Y + p.shape[0], X:X + p.shape[1]] += 1
    assert (covered == 1).all()
    # The same attention field with one window over everything: any difference would be a seam.
    from satsr.enhance import area_weights, lerp_weights
    rows = {}
    for j in range(3):
        for i in range(4):
            y1, x1 = min(300, (j + 1) * 128), min(420, (i + 1) * 128)
            for m in e.attention:
                m.record = []
            e._native(img[y1 - 128:y1, x1 - 128:x1])
            rows[j, i] = [m.record[0][0, :, 0, 0] for m in e.attention]
            for m in e.attention:
                m.record = None
    wy, wx = lerp_weights(0, 300, 128, 3), lerp_weights(0, 420, 128, 4)
    for k, m in enumerate(e.attention):
        t = torch.stack([torch.stack([rows[j, i][k] for i in range(4)], 1) for j in range(3)], 1)
        m.field = lambda x, t=t: (wy @ t @ wx.T)[None]
    y = e._native(img)
    for m in e.attention:
        m.field = None
    one = e._to_uint8(area_weights(0, 750, 1.6, 0, 1200) @ y @ area_weights(0, 1050, 1.6, 0, 1680).T)
    assert np.abs(one.astype(int) - out.astype(int)).max() <= 1


@needs_p2
@pytest.mark.parametrize("scale", [1.25, 2.0, 2.5])
def test_the_tool_gives_what_the_benchmark_scores(scale):
    from satsr.enhance import Enhancer
    img = cv2.resize(rand_img(40, 40), (120, 120), interpolation=cv2.INTER_CUBIC)
    n = round(120 * scale)
    scored = finerun.to_grid(build("imdn_p2", "cpu").step(img, 4), n)
    assert np.abs(Enhancer("imdn_p2", scale, "cpu", half=False)(img).astype(int) - scored.astype(int)).max() <= 1


@needs_p2
def test_geotiff_keeps_its_place_its_bands_and_its_no_data(tmp_path):
    import rasterio
    from satsr.enhance import Enhancer, geotiff
    img = cv2.resize(rand_img(30, 30), (90, 80), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255
    bgr = img[..., ::-1].transpose(2, 0, 1).copy()
    bgr[:, :20, :30] = np.nan
    t = Affine(10, 0, 700000, 0, -10, 3700000)
    with rasterio.open(tmp_path / "in.tif", "w", driver="GTiff", width=90, height=80, count=3, dtype="float32",
                       crs="EPSG:32636", transform=t) as d:
        d.write(bgr)
        d.descriptions = ("B2", "B3", "B4")
    e = Enhancer("imdn_p2", 2.0, "cpu", half=False, tile=48, whole_px=1)
    geotiff(tmp_path / "in.tif", tmp_path / "out.tif", e)
    with rasterio.open(tmp_path / "in.tif") as a, rasterio.open(tmp_path / "out.tif") as b:
        assert b.crs == a.crs and b.res == (5, 5) and tuple(b.bounds) == tuple(a.bounds)
        assert b.tags()["SR_BANDS"] == "[3, 2, 1]"
        m = b.dataset_mask() > 0
        assert not m[:40, :60].any() and m[42:].all() and m[:, 62:].all()
        back = cv2.resize(b.read(1).astype(np.float32), (90, 80), interpolation=cv2.INTER_AREA)
        assert np.corrcoef(back[30:].ravel(), img[30:, :, 0].ravel())[0, 1] > 0.95      # red is red


def test_real_patches_keep_input_and_target_on_the_same_ground():
    from satsr.train2 import RealPatches
    lr = rand_img(120, 120)
    tgt = cv2.resize(lr, (240, 240), interpolation=cv2.INTER_NEAREST)     # target = input, enlarged x2
    ds = RealPatches([(lr, tgt)], patch_lr=48, length=8)
    for i in range(8):
        a, b = ds[i]
        assert a.shape == (3, 48, 48) and b.shape == (3, 96, 96)
        # shrinking the target back must give the input patch exactly: same ground, same turn and flip
        back = torch.nn.functional.avg_pool2d(b[None], 2)[0]
        assert torch.allclose(back, a, atol=1e-6)


def test_shift_tolerant_l1_forgives_a_small_offset_but_not_blur():
    from satsr.train2 import shift_tolerant_l1
    t = torch.rand(2, 3, 40, 40)
    moved = torch.roll(t, shifts=(2, -1), dims=(2, 3))
    blurred = torch.nn.functional.avg_pool2d(t, 3, stride=1, padding=1)
    assert shift_tolerant_l1(moved, t, 3) < 1e-6                      # a shift within reach costs nothing
    assert shift_tolerant_l1(blurred, t, 3) > 0.05                    # blur still costs
    assert torch.nn.functional.l1_loss(moved, t) > shift_tolerant_l1(blurred, t, 3)   # plain L1 prefers the blur


def test_lowpass_keeps_brightness_and_drops_detail():
    from satsr.train2 import lowpass
    t = torch.rand(1, 3, 32, 32)
    lp = lowpass(t, 2.0)
    assert abs(lp.mean().item() - t.mean().item()) < 0.02
    assert (t - lp).abs().mean() > 3 * (lp - lp.mean()).abs().mean()


def test_offset_is_removed_only_where_it_is_really_there():
    from satsr.monitor.stack import harmonise
    r = np.random.default_rng(0)
    a = np.repeat(r.uniform(100, 3000, (1, 4, 80, 80)), 8, 0)
    b = np.repeat(r.uniform(100, 3000, (1, 6, 40, 40)), 8, 0)
    for x in (a, b):
        x[6] += 1000                                   # flagged, and really carrying the offset
        x[7] += np.where(x[7] > 500, 700, 0)           # flagged, but only brighter ground
    a, b = a.astype(np.uint16), b.astype(np.uint16)
    assert harmonise(a, b, np.ones((8, 40, 40), bool), [False] * 5 + [True] * 3) == [0] * 6 + [1000, 0]
    assert np.abs(a[6].astype(int) - a[0]).max() <= 1


def test_shift_between_dates_is_found_and_undone():
    from satsr.monitor.correct import move, shift_between
    r = np.random.default_rng(0)
    scene = cv2.GaussianBlur(r.normal(0, 1, (1600, 1600)), (0, 0), 3).astype(np.float32) * 3000 + 1500

    def seen(dy, dx):                                  # moved on a grid 4x finer, then averaged into pixels
        m = np.float32([[1, 0, dx * 4], [0, 1, dy * 4]])
        return cv2.resize(cv2.warpAffine(scene, m, (1600, 1600), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT), (400, 400), interpolation=cv2.INTER_AREA)
    ref, img, clear = seen(0, 0), seen(0.4, -0.7) * 1.1 + 100, np.ones((400, 400), bool)
    clear[100:220, 150:300] = False
    img[~clear] = 8000                                 # a cloud
    assert np.allclose(shift_between(ref, img, clear), (0.4, -0.7), atol=0.05)
    back = move(seen(0.4, -0.7), (0.4, -0.7))
    assert np.std((back - ref)[20:-20, 20:-20]) < 0.1 * np.std(ref)


def test_a_job_is_started_again_after_the_laptop_slept(tmp_path, monkeypatch):
    """A suspended GPU process never recovers, so the wrapper must stop it, children included, and start afresh."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("survive", protocol.REPO_ROOT / "tools" / "survive.py")
    survive = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(survive)
    log = tmp_path / "runs"
    clock = iter([0.0, 0.0, 3600.0] + [3600.0] * 50)          # the laptop sleeps for an hour during the first run
    monkeypatch.setattr(survive, "suspended", lambda: next(clock))
    script = f'echo $$ >> {log}; if [ $(wc -l < {log}) = 1 ]; then sleep 60 & wait; else exit 7; fi'
    assert survive.run(["bash", "-c", script], every=0.2) == 7
    first, second = log.read_text().split()
    assert first != second
    with pytest.raises(ProcessLookupError):                  # nothing of the first run is left behind
        import os
        os.killpg(int(first), 0)


def test_a_job_stops_while_it_is_not_allowed(tmp_path, monkeypatch):
    import importlib.util
    import threading
    spec = importlib.util.spec_from_file_location("survive", protocol.REPO_ROOT / "tools" / "survive.py")
    survive = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(survive)
    log, wifi = tmp_path / "runs", tmp_path / "wifi"
    wifi.touch()
    monkeypatch.setenv("ONLY_WHILE", f"test -e {wifi}")
    script = f'echo x >> {log}; if [ $(wc -l < {log}) = 1 ]; then sleep 60 & wait; else exit 0; fi'
    threading.Timer(0.6, wifi.unlink).start()                # the laptop moves to a phone's connection ...
    seen = []
    threading.Timer(2.0, lambda: (seen.append(len(log.read_text().split())), wifi.touch())).start()          # ... and back
    assert survive.run(["bash", "-c", script], every=0.2) == 0
    assert seen == [1] and len(log.read_text().split()) == 2          # nothing ran in between
