from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from muse_lm.config import MUSEConfig
from muse_lm.data import TextTokenizer
from muse_lm.model import MUSEModel


@dataclass(frozen=True)
class Score:
    loglikelihood: float
    greedy: bool


class CausalScorer:
    def __init__(
        self,
        model: MUSEModel,
        tokenizer: TextTokenizer,
        device: torch.device,
        loops: int = 1,
    ) -> None:
        if tokenizer.vocab_size != model.config.vocab_size:
            raise ValueError("tokenizer vocabulary does not match model configuration")
        if not 1 <= loops <= model.config.max_loops:
            raise ValueError("loops exceed model configuration")
        self.model = model.to(device).eval()
        self.tokenizer = tokenizer
        self.device = device
        self.loops = loops
        self.bos_id = tokenizer.token_to_id("<bos>")
        self.eos_id = tokenizer.token_to_id("<eos>")

    def _encode_pair(self, context: str, continuation: str) -> tuple[list[int], int]:
        trailing_spaces = len(context) - len(context.rstrip(" "))
        if trailing_spaces:
            continuation = context[-trailing_spaces:] + continuation
            context = context[:-trailing_spaces]
        context_ids = self.tokenizer.encode(context)
        full_ids = self.tokenizer.encode(context + continuation)
        common = 0
        for context_id, full_id in zip(context_ids, full_ids):
            if context_id != full_id:
                break
            common += 1
        return full_ids, common

    @torch.inference_mode()
    def _score(self, full_ids: list[int], target_start: int) -> Score:
        if target_start >= len(full_ids):
            return Score(0.0, True)
        sequence = [self.bos_id, *full_ids]
        target_index = target_start + 1
        total = 0.0
        greedy = True
        context_budget = max(1, self.model.config.max_seq_len // 2)
        while target_index < len(sequence):
            input_start = max(0, target_index - context_budget)
            target_end = min(len(sequence), input_start + self.model.config.max_seq_len + 1)
            input_ids = torch.tensor(
                sequence[input_start : target_end - 1],
                device=self.device,
            ).unsqueeze(0)
            targets = torch.tensor(
                sequence[input_start + 1 : target_end],
                device=self.device,
            )
            logits = self.model(input_ids, loops=self.loops).logits[0]
            local_start = target_index - input_start - 1
            selected_logits = logits[local_start:]
            selected_targets = targets[local_start:]
            log_probabilities = F.log_softmax(selected_logits.float(), dim=-1)
            total += log_probabilities.gather(-1, selected_targets.unsqueeze(-1)).sum().item()
            greedy = greedy and bool(selected_logits.argmax(dim=-1).eq(selected_targets).all())
            target_index = target_end
        return Score(total, greedy)

    def loglikelihood(self, context: str, continuation: str) -> Score:
        full_ids, target_start = self._encode_pair(context, continuation)
        return self._score(full_ids, target_start)

    def loglikelihood_rolling(self, text: str) -> float:
        return self._score(self.tokenizer.encode(text), 0).loglikelihood

    @torch.inference_mode()
    def generate(self, context: str, until: list[str], max_tokens: int) -> str:
        if max_tokens <= 0:
            return ""
        context_ids = self.tokenizer.encode(context)
        generated = []
        for _ in range(max_tokens):
            model_input = [self.bos_id, *context_ids, *generated][-self.model.config.max_seq_len :]
            input_ids = torch.tensor(model_input, device=self.device).unsqueeze(0)
            next_token = int(self.model(input_ids, loops=self.loops).logits[0, -1].argmax())
            if next_token == self.eos_id:
                break
            generated.append(next_token)
            text = self.tokenizer.decode(generated)
            stop_positions = [text.find(stop) for stop in until if stop and stop in text]
            if stop_positions:
                return text[: min(stop_positions)]
        return self.tokenizer.decode(generated)


def load_checkpoint(
    checkpoint_path: str | Path,
    tokenizer_path: str | Path,
    device: torch.device,
    loops: int = 1,
) -> CausalScorer:
    payload = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = MUSEModel(MUSEConfig(**payload["model_config"]))
    model.load_state_dict(payload["model"])
    return CausalScorer(model, TextTokenizer.load(tokenizer_path), device, loops)
