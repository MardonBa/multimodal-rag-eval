"""Contract test kits: one pytest base class per interface.

Every implementation (fake or real) proves conformance by subclassing its kit:

    from mmrag.interfaces.contracts import ChunkerContract

    class TestPageImageChunker(ChunkerContract):
        def make(self):
            return PageImageChunker()

The base classes are not named `Test*`, so pytest only collects your subclasses.
"""

from mmrag.interfaces.contracts.kits import (
    AdapterContract,
    CaptionerContract,
    ChunkerContract,
    EmbedderContract,
    RelevancePolicyContract,
    RerankerContract,
    RetrieverContract,
)
from mmrag.interfaces.contracts.samples import Samples, samples

__all__ = [
    "AdapterContract",
    "CaptionerContract",
    "ChunkerContract",
    "EmbedderContract",
    "RelevancePolicyContract",
    "RerankerContract",
    "RetrieverContract",
    "Samples",
    "samples",
]
