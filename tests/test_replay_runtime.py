"""Run the pinned engine's microbatch and token-alignment methods on CPU.

Methods are extracted from local source to avoid importing CUDA/Ray-only modules.
This checks the real tensor/optimizer interface, not GPU FSDP communication.
"""

import ast
import copy
import hashlib
import importlib.util
import json
import sys
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace

import pytest
from omegaconf import OmegaConf

from opd_verl.config import ROOT
from opd_verl.replay import collate_replay, next_token_nll, sft_loss, tokenizer_fingerprint
from opd_verl.replay_runtime import engine_replay_batch, install_replay

torch = pytest.importorskip("torch")
pytest.importorskip("tensordict")

UPSTREAM = ROOT / ".deps/verl/verl"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def method(path, name, namespace, class_name=None):
    tree = ast.parse(path.read_text())
    body = tree.body
    if class_name:
        body = next(node.body for node in body if isinstance(node, ast.ClassDef) and node.name == class_name)
    node = next(node for node in body if isinstance(node, ast.FunctionDef) and node.name == name)
    node.decorator_list = []
    node.returns = None
    for arg in node.args.args + node.args.kwonlyargs:
        arg.annotation = None
    exec(
        compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), str(path), "exec"),
        namespace,
    )
    return namespace[name]


class Tokenizer:
    pad_token_id = eos_token_id = 0
    chat_template = "test"
    special_tokens_map = {"eos_token": "eos"}

    def get_vocab(self):
        return {str(i): i for i in range(7)}

    def convert_tokens_to_ids(self, token):
        return 0


def make_engine(monkeypatch, microbatch):
    """Exercise pinned engine methods on CPU for either auxiliary objective."""
    native_tu = load_module("native_tu_runtime", UPSTREAM / "utils/tensordict_utils.py")
    metric = load_module("native_metric_runtime", UPSTREAM / "utils/metric/utils.py")
    # Isolate imports only; all relevant tensor, slicing and engine methods below
    # are the actual pinned source, not replacement implementations.
    package = ModuleType("verl")
    utilities = ModuleType("verl.utils")
    utilities.tensordict_utils = native_tu
    monkeypatch.setitem(sys.modules, "verl", package)
    monkeypatch.setitem(sys.modules, "verl.utils", utilities)
    monkeypatch.setitem(sys.modules, "verl.utils.metric", metric)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)
    namespace = {
        "torch": torch,
        "tu": native_tu,
        "nullcontext": nullcontext,
        "get_device_id": lambda: "cpu",
        "maybe_fix_3d_position_ids": lambda data: None,
        "DatasetPadMode": SimpleNamespace(NO_PADDING="no_padding"),
        "extract_multi_modal_inputs": lambda data: {},
        "append_to_dict": lambda target, values: [
            target.setdefault(k, []).append(v) for k, v in values.items()
        ],
        "logprobs_from_logits": lambda logits, labels: logits.log_softmax(-1)
        .gather(-1, labels[:, None])
        .squeeze(-1),
    }
    method(UPSTREAM / "workers/utils/padding.py", "build_attention_mask_from_nested", namespace)
    method(UPSTREAM / "workers/engine/utils.py", "prepare_micro_batches", namespace)
    method(UPSTREAM / "workers/engine/utils.py", "postprocess_batch_func", namespace)
    engine_source = UPSTREAM / "workers/engine/fsdp/transformer_impl.py"

    class Engine:
        train_batch = method(UPSTREAM / "workers/engine/base.py", "train_batch", namespace, "BaseEngine")
        forward_backward_batch = method(engine_source, "forward_backward_batch", namespace, "FSDPEngine")
        prepare_model_inputs = method(
            engine_source, "prepare_model_inputs", namespace, "FSDPEngineWithLMHead"
        )
        prepare_model_outputs = method(
            engine_source, "prepare_model_outputs", namespace, "FSDPEngineWithLMHead"
        )

        def __init__(self):
            self.engine_config = SimpleNamespace(micro_batch_size_per_gpu=microbatch)
            self.ulysses_sequence_parallel_size = 1
            self.use_ulysses_sp = False
            self.scaler = None
            self.model = torch.nn.Sequential(torch.nn.Embedding(7, 9), torch.nn.Linear(9, 7))
            self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.1)
            self.step_count = self.zero_count = 0

        def get_data_parallel_group(self):
            return None

        def get_data_parallel_size(self):
            return 1

        def is_mp_src_rank_with_outputs(self):
            return True

        def optimizer_zero_grad(self):
            self.zero_count += 1
            self.optimizer.zero_grad()

        def optimizer_step(self):
            self.step_count += 1
            self.optimizer.step()
            return 0.0

        def forward_step(self, batch, loss_function, forward_only):
            inputs, args = self.prepare_model_inputs(batch)
            raw = SimpleNamespace(logits=self.model(inputs["input_ids"]))
            output = self.prepare_model_outputs(raw, args, batch, loss_function)
            loss, metrics = loss_function(output, batch)
            return loss, {"loss": loss.item(), "metrics": metrics, "model_output": output}

    return Engine(), native_tu


@pytest.mark.parametrize("microbatch", [1, 2])
def test_installed_replay_with_pinned_engine_matches_global_token_objective(
    tmp_path, monkeypatch, microbatch
):
    torch.manual_seed(3)
    engine, native_tu = make_engine(monkeypatch, microbatch)
    reference = copy.deepcopy(engine.model)
    reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.1)
    math_rows = [
        {"prompt_token_ids": [1, 2], "response_token_ids": [4, 0]},
        {"prompt_token_ids": [3], "response_token_ids": [5, 6, 0]},
    ]
    general_rows = [
        {"prompt_token_ids": [2], "response_token_ids": [6, 0], "finish_reason": "eos"},
        {"prompt_token_ids": [4, 1], "response_token_ids": [3, 2, 5, 0], "finish_reason": "eos"},
    ]
    path = tmp_path / "replay.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in general_rows))
    actor = SimpleNamespace(engine=engine, _postprocess_output=lambda output, **kwargs: (output, kwargs))
    coefficient = 0.3
    install_replay(
        actor,
        {
            "file": str(path),
            "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "tokenizer_sha256": tokenizer_fingerprint(Tokenizer()),
            "max_length": 8,
            "seed": 42,
            "batch_size": 2,
            "coefficient": coefficient,
        },
        tokenizer=Tokenizer(),
    )
    math = engine_replay_batch(math_rows, pad_token_id=0, micro_batch_size=microbatch)

    def math_loss(output, data):
        return next_token_nll(
            output["log_probs"], data["loss_mask"], batch_num_tokens=native_tu.get(data, "batch_num_tokens")
        ), {}

    output = engine.train_batch(math, math_loss)
    expected = 0.0
    for rows, weight in [(math_rows, 1.0), (general_rows, coefficient)]:
        batch = collate_replay(rows, pad_token_id=0)
        expected = expected + weight * sft_loss(reference(batch["input_ids"]), batch["labels"])
    expected.backward()
    reference_optimizer.step()
    for actual, wanted in zip(engine.model.parameters(), reference.parameters(), strict=True):
        assert torch.allclose(actual, wanted, atol=1e-7)
    assert engine.step_count == engine.zero_count == 1
    assert sum(output["loss"]) == pytest.approx(expected.item(), rel=1e-6)
    tokens = sum(item.aggregate() for item in output["metrics"]["replay/response_tokens"])
    assert tokens == 6
    _, info = actor._postprocess_output(
        output, global_token_num=[4, 4], delta_time=1.0, forward_only=False, images_seqlens=None
    )
    assert sorted(info["global_token_num"]) == [3, 4, 4, 6]
    assert output["metrics"]["replay/response_token_fraction"] == [6 / 11]


@pytest.mark.parametrize("evaluation", [None, {"samples": 8}])
@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("device_profile", ["native", "v100_32gb"])
@pytest.mark.parametrize("checkpointed", [False, True])
def test_runner_selects_replay_worker_and_composes_validation(
    monkeypatch, evaluation, fail, device_profile, checkpointed,
):
    import opd_verl.evaluation_runtime as evaluation_runtime
    import opd_verl.replay_runtime as runtime
    import opd_verl.v100_runtime as v100_runtime

    calls = []
    selected_trainers = []
    native = ModuleType("verl.trainer.main_ppo")

    class Trainer:
        def _validate(self, merged=False):
            return "native validation"

    native.RayPPOTrainer = Trainer

    class Worker:
        def __init__(self):
            self._is_actor = True
            self.actor = "native actor"
            self.config = SimpleNamespace(model=SimpleNamespace(path="original-student"))

        def init_model(self):
            calls.append("native init")

    class Runner:
        def __init__(self):
            self.role_worker_mapping = {}

        def add_actor_rollout_worker(self, config):
            self.role_worker_mapping["actor"] = Worker
            return Worker, "native group"

        def run(self, config):
            selected_trainers.append(native.RayPPOTrainer)
            worker_class, group = self.add_actor_rollout_worker(config)
            assert group == "native group"
            assert self.role_worker_mapping["actor"] is worker_class
            worker_class().init_model()
            if fail:
                raise RuntimeError("native failure")
            return native.RayPPOTrainer()._validate()

    native.TaskRunner = Runner
    trainer_package = ModuleType("verl.trainer")
    trainer_package.main_ppo = native

    def remote(*args, **kwargs):
        return args[0] if args else lambda cls: cls

    modules = {
        "ray": SimpleNamespace(remote=remote),
        "verl": ModuleType("verl"),
        "verl.trainer": trainer_package,
        "verl.trainer.main_ppo": native,
        "verl.trainer.ppo.ray_trainer": SimpleNamespace(
            Role=SimpleNamespace(ActorRollout="actor", ActorRolloutRef="actor_ref")
        ),
        "verl.workers.engine_workers": SimpleNamespace(ActorRolloutRefWorker=Worker),
        "verl.single_controller.base.decorator": SimpleNamespace(
            Dispatch=SimpleNamespace(ONE_TO_ALL="all"), register=lambda **kwargs: lambda fn: fn
        ),
        "transformers": SimpleNamespace(
            AutoTokenizer=SimpleNamespace(from_pretrained=lambda *args, **kwargs: "original tokenizer")
        ),
    }
    for key, value in modules.items():
        monkeypatch.setitem(sys.modules, key, value)
    monkeypatch.setattr(
        runtime, "install_replay", lambda actor, options, tokenizer: calls.append((actor, options, tokenizer))
    )
    monkeypatch.setattr(evaluation_runtime, "run_validation", lambda trainer, options: options)
    monkeypatch.setattr(v100_runtime, "apply_v100_worker_compatibility", lambda: calls.append("V100 setup"))
    options = {"coefficient": 0.3}
    config = None
    if checkpointed:
        options["loss_type"] = "forward_kl"
        config = OmegaConf.create({"actor_rollout_ref": {"actor": {
            "checkpoint": {"save_contents": ["model", "optimizer", "extra", "hf_model"]}
        }}})
    runner = runtime.make_task_runner(options, evaluation,
                                     {"device_profile": device_profile, "gpu_layout": "separate"})()
    if fail:
        with pytest.raises(RuntimeError, match="native failure"):
            runner.run(config)
    else:
        assert runner.run(config) == (evaluation or "native validation")
    expected = ["V100 setup"] if device_profile == "v100_32gb" else []
    assert calls == expected + ["native init", ("native actor", options, "original tokenizer")]
    assert native.RayPPOTrainer is Trainer
    from opd_verl.replay_checkpoint import ReplayCheckpointMixin

    assert issubclass(selected_trainers[-1], ReplayCheckpointMixin) is checkpointed
    # Exercise the real new worker RPC bodies, with a local sampler in place of Ray.
    from opd_verl.replay import ReplaySampler

    worker = runner.role_worker_mapping["actor"]()
    sampler = ReplaySampler(list(range(7)), seed=42)
    worker.actor = SimpleNamespace(_opd_replay_sampler=sampler)
    sampler.take(5)
    saved = worker.replay_state_dict()
    expected = sampler.take(6)
    worker.load_replay_state_dict(saved)
    assert sampler.take(6) == expected
    with pytest.raises(ValueError, match="options differ"):
        worker.load_replay_state_dict(dict(saved, options={"coefficient": 0.9}))
