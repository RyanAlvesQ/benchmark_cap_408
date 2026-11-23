"""MLP e LSTM em PyTorch: arquiteturas configuráveis e laço de treino com perda RMSE.

O mesmo laço serve ao ajuste com validação (Optuna/early stopping) e ao reajuste final com número
fixo de épocas. Todas as métricas de validação são devolvidas em µg/m³.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from tqdm.auto import tqdm

from src.utils import set_seed

ACTIVATIONS: dict[str, Callable[[], nn.Module]] = {
    "ReLU": nn.ReLU,
    "LeakyReLU": nn.LeakyReLU,
    "ELU": nn.ELU,
    "SELU": nn.SELU,
    "GELU": nn.GELU,
    "SiLU": nn.SiLU,
    "Mish": nn.Mish,
    "Tanh": nn.Tanh,
    "Softplus": nn.Softplus,
    "PReLU": nn.PReLU,
}
OPTIMIZERS = ["Adam", "AdamW", "RMSprop", "SGD"]
SCHEDULERS = ["none", "plateau", "cosine"]
NORMS = ["none", "batch", "layer"]


def _norm(kind: str, width: int) -> list[nn.Module]:
    if kind == "batch":
        return [nn.BatchNorm1d(width)]
    if kind == "layer":
        return [nn.LayerNorm(width)]
    return []


class MLP(nn.Module):
    """Perceptron multicamadas: [Linear → norma → ativação → dropout] × n → Linear(1)."""

    def __init__(self, n_in: int, p: dict[str, Any]) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        width = n_in
        for units in p["units"]:
            layers += [
                nn.Linear(width, units),
                *_norm(p["norm"], units),
                ACTIVATIONS[p["activation"]](),
            ]
            layers.append(nn.Dropout(p["dropout"]))
            width = units
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class LSTMRegressor(nn.Module):
    """LSTM sobre a janela de dias; a saída do último passo alimenta uma cabeça densa."""

    def __init__(self, n_in: int, p: dict[str, Any]) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_in,
            hidden_size=p["hidden"],
            num_layers=p["n_layers"],
            batch_first=True,
            bidirectional=p["bidirectional"],
            dropout=p["dropout"] if p["n_layers"] > 1 else 0.0,
        )
        width = p["hidden"] * (2 if p["bidirectional"] else 1)
        head: list[nn.Module] = []
        for units in p["head_units"]:
            head += [
                nn.Linear(width, units),
                ACTIVATIONS[p["activation"]](),
                nn.Dropout(p["dropout"]),
            ]
            width = units
        head.append(nn.Linear(width, 1))
        self.head = nn.Sequential(*head)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


def init_near_zero(model: nn.Module, std: float) -> None:
    """Pesos iniciais próximos de zero: ``N(0, std²)`` com ``std`` pequeno e vieses nulos.

    Substitui a inicialização padrão do PyTorch (Kaiming/uniforme, de escala ≈ 1/√largura). Pesos
    exatamente zero não servem: todos os neurônios de uma camada ficariam idênticos e nunca se
    diferenciariam (simetria), por isso o ruído é pequeno, mas não nulo. As normalizações (BatchNorm
    e
    LayerNorm) e a PReLU mantêm seus valores padrão. A semente do ``set_seed`` ainda faz as 5 seeds
    diferirem, agora só por esse ruído pequeno e pela ordem dos lotes.
    """
    for m in model.modules():
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=std)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LSTM):
            for name, prm in m.named_parameters():
                if "weight" in name:
                    nn.init.normal_(prm, mean=0.0, std=std)
                else:
                    nn.init.zeros_(prm)


def build_model(kind: str, p: dict[str, Any], x_shape: tuple[int, ...]) -> nn.Module:
    """``kind`` ∈ {mlp, lstm}. ``x_shape``: (n, F) para a MLP; (n, L, F) para a LSTM.

    Os pesos iniciais vêm de ``init_near_zero`` com ``p["init_std"]``.
    """
    model = MLP(x_shape[-1], p) if kind == "mlp" else LSTMRegressor(x_shape[-1], p)
    init_near_zero(model, p["init_std"])
    return model


def rmse_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """RMSE diferenciável; o 1e-8 evita gradiente infinito quando o erro é zero."""
    return torch.sqrt(F.mse_loss(pred, target) + 1e-8)


def _optimizer(p: dict[str, Any], params: Any) -> torch.optim.Optimizer:
    name, lr, wd = p["optimizer"], p["lr"], p["weight_decay"]
    if name == "SGD":
        return torch.optim.SGD(params, lr=lr, weight_decay=wd, momentum=0.9)
    return getattr(torch.optim, name)(params, lr=lr, weight_decay=wd)


@dataclass
class FitResult:
    model: nn.Module
    best_epoch: int  # época (1-based) com menor RMSE de validação; = n. de épocas se sem validação
    best_val_rmse: float  # µg/m³ (NaN sem validação)
    history: list[float] = field(default_factory=list)  # RMSE de validação por época (µg/m³)
    curves: dict[str, list[float]] = field(
        default_factory=dict
    )  # RMSE por época em cada conjunto de ``track``


def fit(
    kind: str,
    p: dict[str, Any],
    train: tuple[np.ndarray, np.ndarray],
    device: torch.device,
    seed: int,
    y_std: float,
    max_epochs: int,
    val: tuple[np.ndarray, np.ndarray] | None = None,
    patience: int = 30,
    fixed_epochs: int | None = None,
    on_epoch: Callable[[int, float], None] | None = None,
    track: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    progress: str | None = None,
) -> FitResult:
    """Treina uma rede. Entradas e alvo já padronizados (``y_std`` converte o RMSE para µg/m³).

    Com ``val``: early stopping pelo RMSE de validação (``patience`` épocas) e relato por época
    a ``on_epoch`` (usado pelo pruner do Optuna). Sem ``val``: treina ``fixed_epochs`` épocas.
    O ``ReduceLROnPlateau`` monitora a perda de treino, para se comportar igual com e sem validação.

    ``track`` (opcional) são conjuntos nomeados (treino, validação, teste...) cujo RMSE em µg/m³ é
    medido a cada época, em modo de avaliação (sem dropout), para as curvas de aprendizado. É só
    diagnóstico: não participa do early stopping nem de nenhuma escolha, e não altera o treino (sem
    sorteios nem atualização das estatísticas do BatchNorm), logo os resultados não mudam.

    ``progress`` (opcional) mostra uma barra de progresso por época com esse rótulo e o RMSE de
    treino (e de validação, se houver) em µg/m³. Não altera o treino.
    """
    set_seed(seed)
    x_tr = torch.tensor(train[0], dtype=torch.float32, device=device)
    y_tr = torch.tensor(train[1], dtype=torch.float32, device=device)
    model = build_model(kind, p, tuple(x_tr.shape)).to(device)
    opt = _optimizer(p, model.parameters())
    n_epochs = fixed_epochs if val is None else max_epochs
    if n_epochs is None:
        raise ValueError("sem validação é preciso informar fixed_epochs")
    sched: Any = None
    if p["scheduler"] == "plateau":
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=10)
    elif p["scheduler"] == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
    if val is not None:
        x_va = torch.tensor(val[0], dtype=torch.float32, device=device)
        y_va = torch.tensor(val[1], dtype=torch.float32, device=device)

    tracked = {
        name: (
            torch.tensor(x, dtype=torch.float32, device=device),
            torch.tensor(y, dtype=torch.float32, device=device),
        )
        for name, (x, y) in (track or {}).items()
    }
    curves: dict[str, list[float]] = {name: [] for name in tracked}

    gen = torch.Generator(device="cpu").manual_seed(seed)
    n, bs = len(x_tr), p["batch_size"]
    best, best_epoch, stale, history = float("inf"), 0, 0, []
    bar = tqdm(total=n_epochs, desc=progress, unit="época", leave=False) if progress else None
    for epoch in range(1, n_epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=gen).to(device)
        total, count = 0.0, 0
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            if len(idx) < 2:  # BatchNorm exige > 1 amostra
                continue
            opt.zero_grad()
            loss = rmse_loss(model(x_tr[idx]), y_tr[idx])
            loss.backward()
            opt.step()
            total, count = total + loss.item() * len(idx), count + len(idx)
        if sched is not None:
            sched.step(total / count) if p["scheduler"] == "plateau" else sched.step()
        if bar is not None:
            bar.update(1)
            bar.set_postfix(rmse_treino=f"{total / count * y_std:.2f}")
        if tracked:
            model.eval()
            with torch.no_grad():
                for name, (tx, ty) in tracked.items():
                    curves[name].append(float(rmse_loss(model(tx), ty).item()) * y_std)
        if val is None:
            continue
        model.eval()
        with torch.no_grad():
            v = float(rmse_loss(model(x_va), y_va).item()) * y_std
        history.append(v)
        if bar is not None:
            bar.set_postfix(rmse_treino=f"{total / count * y_std:.2f}", rmse_val=f"{v:.2f}")
        if v < best - 1e-6:
            best, best_epoch, stale = v, epoch, 0
        else:
            stale += 1
        if on_epoch is not None:
            on_epoch(epoch, v)
        if stale >= patience:
            break
    if bar is not None:
        bar.close()
    if val is None:
        return FitResult(model, n_epochs, float("nan"), curves=curves)
    return FitResult(model, best_epoch, best, history, curves)


def predict(
    model: nn.Module, x: np.ndarray, device: torch.device, y_mean: float, y_std: float
) -> np.ndarray:
    """Previsão em µg/m³ (inverte a padronização do alvo)."""
    model.eval()
    with torch.no_grad():
        out = model(torch.tensor(x, dtype=torch.float32, device=device)).cpu().numpy()
    return out.astype("float64") * y_std + y_mean


def validate_seeds(
    kind: str,
    p: dict[str, Any],
    train: tuple[np.ndarray, np.ndarray],
    val: tuple[np.ndarray, np.ndarray],
    device: torch.device,
    seeds: list[int],
    y_std: float,
    max_epochs: int,
    patience: int,
) -> list[FitResult]:
    """Reexecuta a melhor configuração treino → validação em várias seeds (épocas e RMSE)."""
    return [fit(kind, p, train, device, sd, y_std, max_epochs, val, patience) for sd in seeds]


def refit_predict(
    kind: str,
    p: dict[str, Any],
    train: tuple[np.ndarray, np.ndarray],
    x_eval: np.ndarray,
    device: torch.device,
    seeds: list[int],
    y_mean: float,
    y_std: float,
    epochs: int,
    max_epochs: int,
    progress: str | None = None,
) -> np.ndarray:
    """Reajusta (sem validação, ``epochs`` épocas) uma rede por seed e prevê ``x_eval`` em µg/m³."""
    cols = []
    for sd in seeds:
        label = f"{progress} (seed {sd})" if progress else None
        r = fit(kind, p, train, device, sd, y_std, max_epochs, fixed_epochs=epochs, progress=label)
        cols.append(predict(r.model, x_eval, device, y_mean, y_std))
    return np.column_stack(cols)


def learning_curves(
    kind: str,
    p: dict[str, Any],
    train: tuple[np.ndarray, np.ndarray],
    track: dict[str, tuple[np.ndarray, np.ndarray]],
    device: torch.device,
    seeds: list[int],
    y_std: float,
    epochs: int,
    max_epochs: int,
    progress: str | None = None,
) -> dict[str, np.ndarray]:
    """Curvas de aprendizado: RMSE (µg/m³) por época em cada conjunto de ``track``.

    Uma linha por seed.

    Treina ``epochs`` épocas sem early stopping, para mostrar também o que acontece depois do ponto
    de
    parada escolhido. Diagnóstico apenas (ver ``fit``).
    """
    runs = [
        fit(
            kind,
            p,
            train,
            device,
            sd,
            y_std,
            max_epochs,
            fixed_epochs=epochs,
            track=track,
            progress=f"{progress} (seed {sd})" if progress else None,
        )
        for sd in seeds
    ]
    return {name: np.array([r.curves[name] for r in runs]) for name in track}
