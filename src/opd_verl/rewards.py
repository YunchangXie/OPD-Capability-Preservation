"""Neutral placeholder required by verl's reward loop even for pure distillation."""


def zero_reward(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    return 0.0
