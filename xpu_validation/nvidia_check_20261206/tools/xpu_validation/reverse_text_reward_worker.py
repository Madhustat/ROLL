"""Test-only RLVR reward: character-level similarity between the answer and the reversed prompt text."""
import difflib
import re

import torch

from roll.configs.worker_config import WorkerConfig
from roll.distributed.executor.worker import Worker
from roll.distributed.scheduler.decorator import Dispatch, register
from roll.distributed.scheduler.protocol import DataProto
from roll.models.model_providers import default_tokenizer_provider

_TAG = re.compile(r"<reversed_text>(.*?)</reversed_text>", re.S)


def reverse_text_score(response: str, target: str) -> float:
    match = _TAG.search(response)
    answer = match.group(1).strip() if match else response.strip()
    return difflib.SequenceMatcher(None, answer, target).ratio()


class ReverseTextRewardWorker(Worker):
    def __init__(self, worker_config: WorkerConfig):
        super().__init__(worker_config=worker_config)
        self.rank_info.dp_rank = self.rank_info.rank
        self.rank_info.dp_size = self.rank_info.world_size
        self.tokenizer = default_tokenizer_provider(model_args=self.worker_config.model_args)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def initialize(self, pipeline_config):
        pass

    @register(dispatch_mode=Dispatch.DP_MP_COMPUTE, clear_cache=False)
    def compute_rewards(self, data: DataProto):
        texts = self.tokenizer.batch_decode(data.batch["responses"], skip_special_tokens=True)
        targets = data.non_tensor_batch["ground_truth"]
        scores = torch.tensor([reverse_text_score(t, str(g)) for t, g in zip(texts, targets)], dtype=torch.float16)
        self.logger.info("reverse_text scores=%s sample=%r", [round(float(s), 3) for s in scores], texts[0][:120])
        return DataProto.from_dict(
            tensors={
                "token_level_rewards": torch.zeros_like(data.batch["responses"], dtype=torch.float16),
                "response_level_rewards": scores.clone(),
                "scores": scores,
            }
        )
