"""Unit tests for all 7 agents, unified registries, CONCH/PLIP/timm encoders, and WSI engine."""

import os
import sys
import tempfile

import numpy as np
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from pathagents.agents import AGENT_REGISTRY, BasePathologyAgent, list_agents, register_agent
from pathagents.agents.beacon import compute_eig, select_top_b_by_eig
from pathagents.agents.beacon.agent import aggregate_prior_from_R, normalize_R_matrix
from pathagents.agents.bayespath import build_confusion_matrix, reliability_aware_bayes_update
from pathagents.agents.giant import draw_axis_guides
from pathagents.agents.pathnavigate import YaadMemory
from pathagents.agents.slidebank import route_question_to_concepts
from pathagents.core.json_utils import evaluate_prediction, match_choice, parse_json_loose
from pathagents.core.runtime import agents_need_encoder
from pathagents.core.types import ROI, VQASample
from pathagents.datasets import DATASET_REGISTRY, list_datasets, load_dataset, register_dataset
from pathagents.encoders import ENCODER_REGISTRY, BaseVisionEncoder, create_encoder, list_encoders, register_encoder
from pathagents.env import SlideEnv, SlideEnvConfig
from pathagents.wsi import (
    WSI_READER_REGISTRY,
    FastTissueSegmenter,
    ImageFileWSIReader,
    IntegralGridPatcher,
    list_wsi_readers,
    open_wsi,
    register_wsi_reader,
)


def test_registries():
    assert set(list_agents()) >= {
        "baseline",
        "pathagent",
        "pathnavigate",
        "beacon",
        "slidebank",
        "giant",
        "bayespath",
    }
    assert set(list_encoders()) >= {
        "plip",
        "conch",
        "pathgen_clip_l",
        "conch_v15",
        "gigapath",
        "virchow",
        "virchow2",
        "hf_clip",
        "timm",
    }
    assert "trident" not in list_encoders()
    assert set(list_wsi_readers()) >= {"openslide", "pyvips", "image"}
    assert "wsi_vqa" in list_datasets()

    # Verify agents_need_encoder respects class flags
    assert not agents_need_encoder(["baseline"])
    assert not agents_need_encoder(["giant"], {"giant": {"enable_conch": False}})
    assert agents_need_encoder(["giant"], {"giant": {"enable_conch": True}})
    assert agents_need_encoder(["pathagent"])
    assert agents_need_encoder(["slidebank"])

    # Verify custom pluggable registration works uniformly across all 4 registries
    @register_agent("_test_dummy_agent")
    class _DummyAgent(BasePathologyAgent):
        def _solve(self, env, sample):
            return {"pred_answer": "ok"}

    @register_encoder("_test_dummy_enc")
    class _DummyEncoder(BaseVisionEncoder):
        embed_dim = 4
        supports_text = False

        def encode_images(self, images, batch_size=32):
            return np.zeros((len(images), 4), dtype=np.float32)

    @register_wsi_reader("_test_dummy_reader")
    class _DummyReader(ImageFileWSIReader):
        pass

    @register_dataset("_test_dummy_ds")
    def _dummy_ds(n=1):
        return [
            VQASample(
                sample_id=f"s{i}",
                slide_id="sl",
                slide_path="/tmp/x.png",
                question="q?",
            )
            for i in range(n)
        ]

    try:
        assert "_test_dummy_agent" in AGENT_REGISTRY and _DummyAgent.name == "_test_dummy_agent"
        assert not agents_need_encoder(["_test_dummy_agent"])
        enc = create_encoder("_test_dummy_enc")
        assert enc.name == "_test_dummy_enc"
        assert "_test_dummy_reader" in WSI_READER_REGISTRY and _DummyReader.backend_name == "_test_dummy_reader"
        ds_samples = load_dataset("_test_dummy_ds", n=2)
        assert len(ds_samples) == 2 and ds_samples[0].sample_id == "s0"
    finally:
        AGENT_REGISTRY._items.pop("_test_dummy_agent", None)
        ENCODER_REGISTRY._items.pop("_test_dummy_enc", None)
        WSI_READER_REGISTRY._items.pop("_test_dummy_reader", None)
        DATASET_REGISTRY._items.pop("_test_dummy_ds", None)


def test_native_wsi_engine_synthetic():
    arr = np.full((1024, 1024, 3), 248, dtype=np.uint8)
    arr[256:768, 256:768] = [195, 110, 165]
    with tempfile.TemporaryDirectory() as tmp:
        img_path = os.path.join(tmp, "synthetic_slide.png")
        Image.fromarray(arr).save(img_path)

        with open_wsi(img_path, backend="image", mpp=0.25) as reader:
            assert reader.dimensions == (1024, 1024)
            thumb = reader.get_thumbnail((512, 512))
            tmask = FastTissueSegmenter().segment_thumbnail(thumb, reader.dimensions)
            assert 0.15 < tmask.tissue_fraction < 0.45

            pcoords = IntegralGridPatcher.extract_coords(
                reader, tmask, target_mag=40.0, patch_size=128, min_tissue_proportion=0.5
            )
            assert 12 <= len(pcoords) <= 20, f"Unexpected patch count: {len(pcoords)}"
            patches = IntegralGridPatcher.read_patches_batch(
                reader, [(int(x), int(y)) for x, y in pcoords.coords[:4]], mag=40.0, patch_size=128, num_workers=2
            )
            assert len(patches) == 4 and patches[0].size == (128, 128)

        # Verify SlideEnv.read_centered_roi helper
        env_cfg = SlideEnvConfig(cache_dir=os.path.join(tmp, "cache"), wsi_backend="image")
        with SlideEnv(img_path, slide_id="syn", config=env_cfg) as env:
            center_roi = ROI(x=256, y=256, w=512, h=512, magnification=10.0, patch_id="p0")
            crop_img, hi_roi = env.read_centered_roi(center_roi, target_mag=20.0, out_size=128, label="zoom")
            assert crop_img.size == (128, 128)
            assert hi_roi.magnification == 20.0
            assert 0 <= hi_roi.x <= env.width - hi_roi.w
            assert 0 <= hi_roi.y <= env.height - hi_roi.h


def test_giant_axis_guides():
    thumb = Image.new("RGB", (512, 384), (240, 220, 230))
    guided = draw_axis_guides(thumb, (100000, 75000), num_guides=4)
    assert guided.size == (512, 384) and guided.mode == "RGB"
    # Verify red guide pixels were drawn
    diff = np.abs(np.asarray(guided, dtype=np.int16) - np.asarray(thumb, dtype=np.int16)).sum()
    assert diff > 1000


def test_slidebank_router():
    concepts, signals = route_question_to_concepts(
        "What is the nuclear grade of the invasive ductal carcinoma?",
        ["grade 1", "grade 2", "grade 3"],
        top_n=2,
    )
    assert "histological_grading" in concepts
    assert "nuclear_pleomorphism" in signals


def test_json_and_choice_matching():
    raw = '<think>some thought</think>\n```json\n{"answer": "B", "explanation": "clear ductal features"}\n```'
    parsed = parse_json_loose(raw)
    assert parsed is not None and parsed["answer"] == "B"

    choices = ["ductal carcinoma in situ", "invasive ductal carcinoma", "invasive lobular carcinoma", "metastatic carcinoma"]
    pred, idx = match_choice("B", choices)
    assert pred == "invasive ductal carcinoma" and idx == 1

    matched, pidx, ok = evaluate_prediction("Invasive Ductal Carcinoma.", "invasive ductal carcinoma", choices)
    assert ok and pidx == 1 and matched == "invasive ductal carcinoma"


def test_beacon_eig():
    R = normalize_R_matrix(np.array([[0.95, 0.02, 0.02, 0.01], [0.25, 0.25, 0.25, 0.25]]))
    pi = np.array([0.25, 0.25, 0.25, 0.25])
    eig = compute_eig(R, pi)
    assert eig[0] > eig[1]
    picked = select_top_b_by_eig([10, 20], R, pi, batch_size=1)
    assert picked[0][0] == 10
    prior = aggregate_prior_from_R(R)
    assert np.isclose(prior.sum(), 1.0)


def test_yaad_memory():
    torch.manual_seed(0)
    yaad = YaadMemory(input_dim=16, hidden_dim=16, num_layers=2, lr=0.1, warmup_steps=30)
    normal = torch.ones(16) / 4.0
    scores = [yaad.compute_and_update(normal) for _ in range(35)]
    outlier = -normal
    s_out = yaad.compute_and_update(outlier)
    assert scores[-1] < scores[0]
    assert s_out > scores[-1]
    assert yaad.get_stats()["count"] == 36


def test_bayespath_math():
    # BayesPath: correlated observation must receive strictly lower effective weight than independent one
    prior = np.array([0.25, 0.25, 0.25, 0.25])
    obs = np.array([0.85, 0.05, 0.05, 0.05])
    bias = np.array([0.25, 0.25, 0.25, 0.25])
    C = build_confusion_matrix(np.eye(4, dtype=np.float32), confusion_alpha=0.1)
    post_indep, w_indep = reliability_aware_bayes_update(prior, obs, bias, C, reliability=0.9, max_corr=0.0)
    post_corr, w_corr = reliability_aware_bayes_update(prior, obs, bias, C, reliability=0.9, max_corr=0.95)
    assert w_indep > w_corr
    assert post_indep[0] > post_corr[0] > prior[0]
    assert np.isclose(post_indep.sum(), 1.0)


if __name__ == "__main__":
    test_registries()
    test_native_wsi_engine_synthetic()
    test_giant_axis_guides()
    test_slidebank_router()
    test_bayespath_math()
    test_json_and_choice_matching()
    test_beacon_eig()
    test_yaad_memory()
    print("All framework unit tests passed (7 agents, CONCH/PLIP/timm, zero TRIDENT)!")
