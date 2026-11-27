from dataclasses import replace

import pytest

from mmrag.core.codeversion import code_version
from mmrag.core.hardware import detect_hardware
from mmrag.core.registry import ModelRegistry, ModelSpec, UnpinnedModelError


def test_hardware_fingerprint_stable_and_ignores_source() -> None:
    hw = detect_hardware()
    assert hw.fingerprint_hash == detect_hardware().fingerprint_hash
    assert hw.device in ("mps", "cuda", "cpu")
    assert replace(hw, device_source="other").fingerprint_hash == hw.fingerprint_hash
    assert replace(hw, device="cpu" if hw.device != "cpu" else "mps").fingerprint_hash != (
        hw.fingerprint_hash
    )


def test_code_version_string() -> None:
    v = code_version()
    assert str(v).startswith(v.package_version)


def _spec(**kw: object) -> ModelSpec:
    base: dict[str, object] = dict(
        slug="m",
        role="embedder",
        provider="p",
        model_id="org/m",
        execution="local",
        modalities=frozenset({"text"}),
    )
    base.update(kw)
    return ModelSpec(**base)  # type: ignore[arg-type]


def test_registry_and_pinning() -> None:
    reg = ModelRegistry()
    spec = reg.register(_spec())
    assert reg.get("m") is spec and "m" in reg and len(reg) == 1
    reg.register(_spec())  # identical re-register is fine
    with pytest.raises(ValueError):
        reg.register(_spec(model_id="org/other"))
    with pytest.raises(UnpinnedModelError):
        spec.require_pinned()
    assert _spec(revision="abc").require_pinned() == "abc"
    assert _spec().to_row()["modalities"] == ["text"]


@pytest.mark.parametrize(
    "kw",
    [{"role": "nope"}, {"execution": "cloud"}, {"modalities": frozenset({"smell"})}, {"slug": ""}],
)
def test_spec_validation(kw: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        _spec(**kw)
