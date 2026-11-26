import pytest
import torch

from engine.config import model_dir
from engine.engine import EngineConfig, LLMEngine
from engine.model import Qwen2

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


@pytest.fixture(scope="session")
def path():
    return model_dir(MODEL)


@pytest.fixture(scope="session")
def cpu_model(path):
    torch.manual_seed(0)
    return Qwen2.load(path, "cpu", torch.float32)


@pytest.fixture
def make_engine(cpu_model):
    def make(**kw):
        ec = EngineConfig(model=MODEL, device="cpu", dtype="float32",
                          num_blocks=kw.pop("num_blocks", 256), **kw)
        return LLMEngine(ec, model=cpu_model)
    return make


PROMPTS = [
    "Thủ đô của Việt Nam là gì?",
    "Write a haiku about GPUs.",
    "1, 2, 3, 4, 5,",
    "Explain KV cache in one sentence.",
]
