"""Replay a small Optuna TPE study from validation scores alone."""
import sys

import optuna


def suggest(seed, scores):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=3)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    for i in range(len(scores) + 1):
        trial = study.ask()
        params = [10.0 ** trial.suggest_int(name, -3, 2)
                  for name in ("alpha", "beta", "gamma")]
        params += [
            trial.suggest_int("k", 1, 9, step=2) / 10.0,
            trial.suggest_int("start", 1, 3),
            trial.suggest_int("budget", 1, 3),
        ]
        if i == len(scores):
            return params
        study.tell(trial, scores[i])


if __name__ == "__main__":
    proposal = suggest(int(sys.argv[1]), list(map(float, sys.argv[2:])))
    print(" ".join("%.17g" % x for x in proposal))
