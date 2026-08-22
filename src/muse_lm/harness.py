from lm_eval.api.model import LM

from muse_lm.evaluation import CausalScorer


class MUSEHarness(LM):
    def __init__(self, scorer: CausalScorer, tokenizer_name: str = "muse-tokenizer") -> None:
        super().__init__()
        self.scorer = scorer
        self._device = scorer.device
        self._tokenizer_name = tokenizer_name

    @property
    def tokenizer_name(self) -> str:
        return self._tokenizer_name

    def loglikelihood(self, requests):
        results = []
        for request in requests:
            context, continuation = request.args
            score = self.scorer.loglikelihood(context, continuation)
            result = (score.loglikelihood, score.greedy)
            results.append(result)
            self.cache_hook.add_partial("loglikelihood", request.args, result)
        return results

    def loglikelihood_rolling(self, requests):
        results = []
        for request in requests:
            result = self.scorer.loglikelihood_rolling(request.args[0])
            results.append(result)
            self.cache_hook.add_partial("loglikelihood_rolling", request.args, result)
        return results

    def generate_until(self, requests):
        results = []
        for request in requests:
            context, generation = request.args
            until = generation.get("until", [])
            if isinstance(until, str):
                until = [until]
            result = self.scorer.generate(
                context,
                until,
                int(generation.get("max_gen_toks", 128)),
            )
            results.append(result)
            self.cache_hook.add_partial("generate_until", request.args, result)
        return results
