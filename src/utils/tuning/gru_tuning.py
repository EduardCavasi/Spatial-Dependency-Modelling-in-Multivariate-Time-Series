import os
from typing import Dict

from basicts import BasicTSLauncher
from basicts.runners.callback import EarlyStopping, GradientClipping
import optuna
import torch

from src.model.baseline_temporal_models.encoder_decoder_gru import EncoderDecoderGRU, EncoderDecoderGRUConfig
from src.utils.config import make_cfg

def objective(trial: optuna.Trial):
    num_layers = trial.suggest_categorical("num_layers", [1, 2, 3])
    model_config = {
        "input_size": 207,
        "hidden_size": trial.suggest_categorical("hidden_size", [64, 128, 256, 512]),
        "num_layers": num_layers,
        "use_tod": trial.suggest_categorical("use_tod", [False, True]),
        "use_dow": trial.suggest_categorical("use_dow", [False, True]),
        "scheduled_sampling": trial.suggest_categorical("scheduled_sampling", [False, True]),
    }
    if num_layers > 1:
        model_config["dropout"] = trial.suggest_float("dropout", 0.0, 0.5, step=0.05)
    if model_config["scheduled_sampling"]:
        model_config["sampling_schedule"] = trial.suggest_categorical(
            "sampling_schedule", ["linear", "cosine", "inverse-sigmoid", "exponential"]
        )
        model_config["end_scheduled_sampling"] = trial.suggest_int(
            "end_scheduled_sampling", 30, 45, step=5
        )

    lr = trial.suggest_float("lr", 3e-4, 1e-2, log=True)
    return train_and_evaluate(model_config, lr)


def train_and_evaluate(model_config: Dict, lr: float):
    cfg = make_cfg(
        model = EncoderDecoderGRU,
        model_config = EncoderDecoderGRUConfig(**model_config),
        num_epochs = 100,
        use_timestamps = True,
        input_len = 12,
        norm_each_channel = True,
        save_results = False,
        seed=42,
        lr=lr,
        lr_scheduler=None,
        eval_after_train=False,
        callbacks=[EarlyStopping(patience=20), GradientClipping(max_norm=5.0)],
    )
    
    BasicTSLauncher.launch_training(cfg)

    run_dir = os.path.join(cfg.ckpt_save_dir, cfg.md5)
    ckpt = torch.load(f"{run_dir}/EncoderDecoderGRU_best_val_MAE.pt", map_location="cpu")
    return ckpt["best_metrics"]["val/MAE"]

if __name__ == "__main__":
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=42)
    )

    study.optimize(
        objective, n_trials=30
    )

    best_params = study.best_params.copy()
    lr = best_params.pop("lr")
    print(best_params)
    end = best_params.get("end_scheduled_sampling", 30)
    cfg = make_cfg(
        model=EncoderDecoderGRU,
        model_config=EncoderDecoderGRUConfig(**best_params),
        num_epochs=100,
        use_timestamps=True,
        input_len=12,
        norm_each_channel=True,
        save_results=False,
        seed=42,
        lr=lr,
        lr_scheduler_params={"milestones": [end + 10], "gamma": 0.1},
        callbacks=[EarlyStopping(patience=20), GradientClipping(max_norm=5.0)],
    )
    BasicTSLauncher.launch_training(cfg)
