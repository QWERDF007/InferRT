"""Single-file native builds against same-checkpoint WTS and offline PyTorch references."""
from pathlib import Path
from typing import Any

import pytest

from helpers.checkpoint import compare_checkpoint_outputs, run_checkpoint_pair
from helpers.manifest import assert_tensors_close
from helpers.torch_precision import strict_fp32_reference
from helpers.vision import preprocess_image
from test_model_dir_parity import (ModelDirCase, _ensure_wts, _feature_output_tolerances, _load_case_model,
                                   _primary_output_tolerances)

pytestmark = [pytest.mark.integration, pytest.mark.slow]


@pytest.mark.parametrize("name", ["resnet18", "resnet50", "dinov3_vits16", "dinov3_vitb16"])
def test_safetensors_native(name: str, model_root: Path, build_dir: Path, default_image: Path, pytestconfig: pytest.Config,
                            irt_module: Any, tolerances, feature_tolerances, compare_runtimes, compare_devices) -> None:
    if "TENSORRT" not in compare_runtimes or "gpu" not in compare_devices:
        pytest.skip("Native safetensors builds require TensorRT on GPU")
    torch = pytest.importorskip("torch")
    dino = name.startswith("dinov3")
    family = "dinov3" if dino else "resnet"
    repo = (model_root / family / f"models--facebook--{name.replace('_', '-')}-pretrain-lvd1689m" if dino else
            model_root / "huggingface/hub" / f"models--timm--{name}.a1_in1k")
    if (repo / "refs/main").is_file():
        snapshot = repo / "snapshots" / (repo / "refs/main").read_text().strip()
        source = snapshot / "model.safetensors"
    else:
        candidates = sorted(repo.glob("snapshots/*/model.safetensors"))
        if len(candidates) > 1:
            pytest.fail(f"Ambiguous snapshot without refs/main: {repo}")
        source = candidates[0] if candidates else repo / "model.safetensors"
    if not source.is_file():
        pytest.skip(f"Missing offline checkpoint: {source}")
    case = ModelDirCase(family, name, source.parent if dino else source, (source,),
                        "transformers_dir" if dino else "timm_state")
    side = 256 if dino else 224
    image = preprocess_image(default_image, image_size=(side, side))
    with strict_fp32_reference(torch) as reapply:
        model = _load_case_model(case, pytestconfig)
        # Prefer the independently exported checkpoint in the same snapshot when present.
        wts = source.with_name(f"{name}.wts")
        if not wts.is_file():
            wts = _ensure_wts(case, model, build_dir / "python_test_artifacts/safetensors" / source.parent.name)
        model = model.eval().cuda()
        reapply()
        with torch.inference_mode():
            batch = torch.from_numpy(image).cuda()
            reference = {"output": model(batch).cpu().numpy()}
            if dino:
                reference.update({k: v.cpu().numpy() for k, v in model.forward_features(batch).items() if k in case.feature_names})
        del model, batch
        torch.cuda.empty_cache()
    files = (source, wts)
    outputs = run_checkpoint_pair(irt_module, name, files, image, ["output"])
    if dino:
        for primary, features in zip(outputs, run_checkpoint_pair(irt_module, name, files, image, case.feature_names, features=True), strict=True):
            primary.update(features)
    compare_checkpoint_outputs(*outputs, reference, label=name)
    for key, value in outputs[0].items():
        rtol, atol = (_primary_output_tolerances(case, "TENSORRT", tolerances, feature_tolerances) if key == "output"
                      else _feature_output_tolerances(case, "TENSORRT", feature_tolerances))
        assert_tensors_close(reference[key], value, rtol=rtol, atol=atol, name=f"{name}.{key}")
