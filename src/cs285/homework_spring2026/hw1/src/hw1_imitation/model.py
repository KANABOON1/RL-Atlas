"""Model definitions for Push-T imitation policies."""

from __future__ import annotations

import abc
from typing import Literal, TypeAlias

import torch
from torch import nn


class BasePolicy(nn.Module, metaclass=abc.ABCMeta):
    """Base class for action chunking policies."""

    def __init__(self, state_dim: int, action_dim: int, chunk_size: int) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.chunk_size = chunk_size

    @abc.abstractmethod
    def compute_loss(
        self, state: torch.Tensor, action_chunk: torch.Tensor
    ) -> torch.Tensor:
        """Compute training loss for a batch."""

    @abc.abstractmethod
    def sample_actions(
        self,
        state: torch.Tensor,
        *,
        num_steps: int = 10,  # only applicable for flow policy
    ) -> torch.Tensor:
        """Generate a chunk of actions with shape (batch, chunk_size, action_dim)."""


class MSEPolicy(BasePolicy):
    """Predicts action chunks with an MSE loss."""

    ### TODO: IMPLEMENT MSEPolicy HERE ###
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        chunk_size: int,
        hidden_dims: tuple[int, ...] = (128, 128),
    ) -> None:
        super().__init__(state_dim, action_dim, chunk_size)

        dims = (state_dim,) + tuple(hidden_dims)
        layers = []
        for d_in, d_out in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(d_in, d_out), nn.ReLU()]
        layers.append(nn.Linear(dims[-1], chunk_size * action_dim))

        self.net = nn.Sequential(*layers)

    def compute_loss(
        self,
        state: torch.Tensor,
        action_chunk: torch.Tensor,
    ) -> torch.Tensor:
        pred_action = self.sample_actions(state)
        return (pred_action - action_chunk).square().sum(dim=(1, 2)).mean()

    def sample_actions(
        self,
        state: torch.Tensor,
        *,
        num_steps: int = 10,
    ) -> torch.Tensor:
        action_chunk = self.net(state)
        return action_chunk.view(-1, self.chunk_size, self.action_dim)


class FlowMatchingPolicy(BasePolicy):
    """Predicts action chunks with a flow matching loss."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        chunk_size: int,
        hidden_dims: tuple[int, ...] = (128, 128),
    ) -> None:
        super().__init__(state_dim, action_dim, chunk_size)

        input_dim = state_dim + chunk_size * action_dim + 1
        dims = (input_dim,) + tuple(hidden_dims)
        layers = []
        for d_in, d_out in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(d_in, d_out), nn.ReLU()]
        layers.append(nn.Linear(dims[-1], chunk_size * action_dim))

        self.net = nn.Sequential(*layers)

    def forward(
        self,
        state: torch.Tensor,
        action_chunk: torch.Tensor,
        tau: torch.Tensor,
    ) -> torch.Tensor:
        """Predict velocity (B, chunk_size, action_dim) given flow times (B, 1, 1)."""
        inputs = torch.cat(
            (state, action_chunk.flatten(start_dim=1), tau.reshape(-1, 1)), dim=1
        )
        return self.net(inputs).reshape(-1, self.chunk_size, self.action_dim)

    def compute_loss(
        self,
        state: torch.Tensor,
        action_chunk: torch.Tensor,
    ) -> torch.Tensor:
        # state: (B, state_dim), action_chunk: (B, chunk_size, action_dim)

        # 1. 采样噪声起点 A_0 ~ N(0, I),形状与 action_chunk 相同
        noise = torch.randn_like(action_chunk)

        # 2. 采样流时间 tau ~ U(0, 1),每个样本一个,形状 (B, 1, 1) 便于广播
        tau = torch.rand(
            (state.shape[0], 1, 1), device=action_chunk.device, dtype=action_chunk.dtype
        )

        # 3. 线性插值:A_tau = tau * action_chunk + (1 - tau) * A_0
        interpolated_actions = tau * action_chunk + (1 - tau) * noise

        # 4. 回归目标是条件速度 target = action_chunk - A_0(与 tau 无关)
        #    前向得到 v_pred,返回 MSE(v_pred, target)
        target = action_chunk - noise
        pred_velocity = self(state, interpolated_actions, tau)
        return (pred_velocity - target).square().sum(dim=(1, 2)).mean()

    def sample_actions(
        self,
        state: torch.Tensor,
        *,
        num_steps: int = 10,
    ) -> torch.Tensor:
        if num_steps <= 0:
            raise ValueError("num_steps must be positive.")

        # 1. 采样噪声 A ~ N(0, I),形状 (B, chunk_size, action_dim)
        action_chunk = torch.randn(
            (state.shape[0], self.chunk_size, self.action_dim),
            device=state.device,
            dtype=state.dtype,
        )

        # 2. 欧拉积分:for i in range(num_steps):
        #       tau = i / num_steps
        #       A = A + self.forward(state, A, tau) * (1 / num_steps)
        step_size = 1 / num_steps
        for i in range(num_steps):
            tau = torch.full((state.shape[0], 1, 1), i / num_steps, dtype=state.dtype, device=state.device)
            action_chunk = action_chunk + self(state, action_chunk, tau) * step_size

        # 3. 返回 A(此时对应 tau = 1)
        return action_chunk


PolicyType: TypeAlias = Literal["mse", "flow"]


def build_policy(
    policy_type: PolicyType,
    *,
    state_dim: int,
    action_dim: int,
    chunk_size: int,
    hidden_dims: tuple[int, ...] = (128, 128),
) -> BasePolicy:
    if policy_type == "mse":
        return MSEPolicy(
            state_dim=state_dim,
            action_dim=action_dim,
            chunk_size=chunk_size,
            hidden_dims=hidden_dims,
        )
    if policy_type == "flow":
        return FlowMatchingPolicy(
            state_dim=state_dim,
            action_dim=action_dim,
            chunk_size=chunk_size,
            hidden_dims=hidden_dims,
        )
    raise ValueError(f"Unknown policy type: {policy_type}")
