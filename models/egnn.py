"""Checkpoint-compatible DiffCLF EGNNs for particle and atomistic systems.

This ports ``diffclf.networks.egnn.EGNN_atom`` and ``EGNN_dynamics``. The
coordinate normalization, attention gate and small coordinate-head
initialization are intentionally preserved because bi-level DiffCLF evaluates
high-noise samples at low noise levels.
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence

import torch
from torch import Tensor, nn


def remove_mean(samples: Tensor) -> Tensor:
    return samples - samples.mean(dim=-2, keepdim=True)


class PositionalEmbedding(nn.Module):
    """Deterministic time embedding used by the original particle models."""

    def __init__(self, num_channels: int, max_positions: int = 10_000, endpoint: bool = False):
        super().__init__()
        if num_channels < 2 or num_channels % 2:
            raise ValueError("time embedding dimension must be an even integer >= 2")
        frequencies = torch.arange(0, num_channels // 2, dtype=torch.float32)
        frequencies = frequencies / (num_channels // 2 - (1 if endpoint else 0))
        frequencies = (1 / max_positions) ** frequencies
        self.register_buffer("freqs", frequencies)

    def forward(self, time: Tensor) -> Tensor:
        angles = time.flatten().ger(self.freqs)
        return torch.cat([angles.cos(), angles.sin()], dim=1)


class TimeNet(nn.Module):
    """Learned Fourier time embedding used by DiffCLF ``EGNN_dynamics``."""

    def __init__(self, dim_out: int, channels: int):
        super().__init__()
        self.activation = nn.GELU()
        self.register_buffer(
            "timestep_coeff",
            torch.linspace(0.1, 100.0, steps=channels).unsqueeze(0),
            persistent=False,
        )
        self.timestep_phase = nn.Parameter(torch.randn(1, channels))
        self.hidden_layer = nn.ModuleList([nn.Linear(2 * channels, channels)])
        self.out_layer = nn.Linear(channels, dim_out)

    def forward(self, time: Tensor) -> Tensor:
        values = time.reshape(-1, 1).to(dtype=self.timestep_phase.dtype)
        angles = self.timestep_coeff.to(values) * values + self.timestep_phase
        embedding = torch.cat([angles.sin(), angles.cos()], dim=1)
        for layer in self.hidden_layer:
            embedding = self.activation(layer(embedding))
        return self.out_layer(embedding)


def _broadcast(source: Tensor, other: Tensor, dim: int) -> Tensor:
    if dim < 0:
        dim = other.dim() + dim
    if source.dim() == 1:
        for _ in range(dim):
            source = source.unsqueeze(0)
    for _ in range(source.dim(), other.dim()):
        source = source.unsqueeze(-1)
    return source.expand(other.size())


def _scatter_sum(
    source: Tensor,
    index: Tensor,
    dim: int = -1,
    out: Optional[Tensor] = None,
    dim_size: Optional[int] = None,
) -> Tensor:
    index = _broadcast(index, source, dim)
    if out is None:
        size = list(source.size())
        if dim_size is not None:
            size[dim] = dim_size
        elif index.numel() == 0:
            size[dim] = 0
        else:
            size[dim] = int(index.max()) + 1
        out = torch.zeros(size, dtype=source.dtype, device=source.device)
        return torch.scatter_add(out, dim, index, source)
    return out.scatter_add_(dim, index, source)


def _scatter_mean(
    source: Tensor,
    index: Tensor,
    dim: int = -1,
    out: Optional[Tensor] = None,
    dim_size: Optional[int] = None,
) -> Tensor:
    result = _scatter_sum(source, index, dim, out, dim_size)
    result_size = result.size(dim)
    index_dim = dim if dim >= 0 else dim + source.dim()
    if index.dim() <= index_dim:
        index_dim = index.dim() - 1
    ones = torch.ones(index.size(), dtype=source.dtype, device=source.device)
    count = _scatter_sum(ones, index, index_dim, None, result_size)
    count[count < 1] = 1
    return result.true_divide_(_broadcast(count, result, dim))


def _segment_sum(
    data: Tensor, segment_ids: Tensor, num_segments: int, out: Optional[Tensor] = None
) -> Tensor:
    return _scatter_sum(data, segment_ids, dim=0, dim_size=num_segments, out=out)


def _segment_mean(
    data: Tensor, segment_ids: Tensor, num_segments: int, out: Optional[Tensor] = None
) -> Tensor:
    return _scatter_mean(data, segment_ids, dim=0, dim_size=num_segments, out=out)


class EquivariantGraphLayer(nn.Module):
    """The original DiffCLF ``E_GCL`` layer."""

    def __init__(
        self,
        input_nf: int,
        output_nf: int,
        hidden_nf: int,
        edges_in_d: int = 0,
        recurrent: bool = True,
        attention: bool = False,
        norm_diff: bool = True,
        tanh: bool = False,
        coords_range: float = 1.0,
        aggregation: str = "sum",
        norm_constant: float = 1.0,
    ):
        super().__init__()
        self.recurrent = recurrent
        self.attention = attention
        self.norm_diff = norm_diff
        self.aggregation = aggregation
        self.tanh = tanh
        self.norm_constant = norm_constant
        self.edge_mlp = nn.Sequential(
            nn.Linear(input_nf * 2 + 1 + edges_in_d, hidden_nf),
            nn.SiLU(),
            nn.Linear(hidden_nf, hidden_nf),
            nn.SiLU(),
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(hidden_nf + input_nf, hidden_nf),
            nn.SiLU(),
            nn.Linear(hidden_nf, output_nf),
        )
        coordinate_output = nn.Linear(hidden_nf, 1, bias=False)
        torch.nn.init.xavier_uniform_(coordinate_output.weight, gain=0.001)
        coordinate_layers: list[nn.Module] = [
            nn.Linear(hidden_nf, hidden_nf),
            nn.SiLU(),
            coordinate_output,
        ]
        if tanh:
            coordinate_layers.append(nn.Tanh())
            self.coords_range = coords_range
        self.coord_mlp = nn.Sequential(*coordinate_layers)
        if attention:
            self.att_mlp = nn.Sequential(nn.Linear(hidden_nf, 1), nn.Sigmoid())

    def edge_model(
        self, source: Tensor, target: Tensor, radial: Tensor, edge_attr: Optional[Tensor]
    ) -> Tensor:
        values = [source, target, radial]
        if edge_attr is not None:
            values.append(edge_attr)
        output = self.edge_mlp(torch.cat(values, dim=1))
        if self.attention:
            output = output * self.att_mlp(output)
        return output

    def node_model(self, features: Tensor, edge_index: tuple[Tensor, Tensor], edge: Tensor) -> Tensor:
        row, _ = edge_index
        aggregate = _segment_sum(edge, row, num_segments=features.size(0))
        output = self.node_mlp(torch.cat([features, aggregate], dim=1))
        return features + output if self.recurrent else output

    def coordinate_model(
        self,
        coordinates: Tensor,
        edge_index: tuple[Tensor, Tensor],
        difference: Tensor,
        edge: Tensor,
    ) -> Tensor:
        row, _ = edge_index
        scale = self.coord_mlp(edge)
        transform = difference * scale * (self.coords_range if self.tanh else 1.0)
        if self.aggregation == "sum":
            _segment_sum(transform, row, num_segments=coordinates.size(0), out=coordinates)
        elif self.aggregation == "mean":
            _segment_mean(transform, row, num_segments=coordinates.size(0), out=coordinates)
        else:
            raise ValueError(f"unsupported coordinate aggregation: {self.aggregation}")
        return coordinates

    def coordinate_geometry(
        self, edge_index: tuple[Tensor, Tensor], coordinates: Tensor
    ) -> tuple[Tensor, Tensor]:
        row, col = edge_index
        difference = coordinates[row] - coordinates[col]
        radial = difference.square().sum(dim=1, keepdim=True)
        if self.norm_diff:
            difference = difference / (torch.sqrt(radial + 1e-8) + self.norm_constant)
        return radial, difference

    def forward(
        self,
        features: Tensor,
        edge_index: tuple[Tensor, Tensor],
        coordinates: Tensor,
        edge_attr: Optional[Tensor] = None,
        *,
        update_nodes: bool = True,
    ) -> tuple[Tensor, Tensor, Optional[Tensor]]:
        row, col = edge_index
        radial, difference = self.coordinate_geometry(edge_index, coordinates)
        edge = self.edge_model(features[row], features[col], radial, edge_attr)
        coordinates = self.coordinate_model(coordinates, edge_index, difference, edge)
        if update_nodes:
            features = self.node_model(features, edge_index, edge)
        return features, coordinates, edge_attr


class EGNN(nn.Module):
    """Original stack of equivariant graph layers."""

    def __init__(
        self,
        in_node_nf: int,
        in_edge_nf: int,
        hidden_nf: int,
        n_layers: int,
        recurrent: bool,
        attention: bool,
        tanh: bool,
        aggregation: str = "sum",
        norm_constant: float = 1.0,
    ):
        super().__init__()
        self.n_layers = n_layers
        coordinate_range = 15.0 / n_layers
        if aggregation == "mean":
            coordinate_range *= 19
        self.embedding = nn.Linear(in_node_nf, hidden_nf)
        self.embedding_out = nn.Linear(hidden_nf, in_node_nf)
        for index in range(n_layers):
            self.add_module(
                f"gcl_{index}",
                EquivariantGraphLayer(
                    hidden_nf,
                    hidden_nf,
                    hidden_nf,
                    edges_in_d=in_edge_nf,
                    recurrent=recurrent,
                    attention=attention,
                    tanh=tanh,
                    coords_range=coordinate_range,
                    aggregation=aggregation,
                    norm_constant=norm_constant,
                ),
            )

    def forward(
        self,
        features: Tensor,
        coordinates: Tensor,
        edges: tuple[Tensor, Tensor],
        edge_attr: Optional[Tensor] = None,
        *,
        return_features: bool = True,
    ) -> tuple[Optional[Tensor], Tensor]:
        features = self.embedding(features)
        for index in range(self.n_layers):
            # The final node update cannot affect coordinates. Keep both feature
            # modules registered to preserve checkpoint keys and initialization.
            features, coordinates, _ = self._modules[f"gcl_{index}"](
                features, edges, coordinates, edge_attr=edge_attr,
                update_nodes=return_features or index + 1 < self.n_layers,
            )
        return self.embedding_out(features) if return_features else None, coordinates


class _FullyConnectedEGNN(nn.Module):
    """Shared directed edge order, batch offsets and coordinate readout."""

    def __init__(self, num_nodes: int, dimensions: int, time_embedding_dim: int):
        super().__init__()
        self.num_nodes = self._n_particles = int(num_nodes)
        self.dimensions = self._n_dimension = int(dimensions)
        self.time_embedding_dim = int(time_embedding_dim)
        self.edges = self._create_edges()
        self._edges_dict: dict[int, tuple[Tensor, Tensor]] = {}

    def _create_edges(self) -> tuple[Tensor, Tensor]:
        rows: list[int] = []
        columns: list[int] = []
        for left in range(self._n_particles):
            for right in range(left + 1, self._n_particles):
                rows.extend((left, right))
                columns.extend((right, left))
        return torch.tensor(rows, dtype=torch.long), torch.tensor(columns, dtype=torch.long)

    def _batch_edges(self, batch: int, device: torch.device) -> tuple[Tensor, Tensor]:
        cached = self._edges_dict.get(batch)
        if cached is None or cached[0].device != device:
            offsets = torch.arange(batch, device=device).unsqueeze(1) * self._n_particles
            rows = self.edges[0].to(device).unsqueeze(0) + offsets
            columns = self.edges[1].to(device).unsqueeze(0) + offsets
            cached = rows.flatten(), columns.flatten()
            self._edges_dict[batch] = cached
        return cached

    def _apply(self, function):  # type: ignore[no-untyped-def]
        module = super()._apply(function)
        module.edges = function(module.edges[0]), function(module.edges[1])
        module._edges_dict = {
            key: (function(value[0]), function(value[1]))
            for key, value in module._edges_dict.items()
        }
        return module

    def _velocity(
        self, features: Tensor, coordinates: Tensor, edges: tuple[Tensor, Tensor], edge_attr: Tensor
    ) -> Tensor:
        _, final_coordinates = self.egnn(
            features, coordinates.clone(), edges, edge_attr=edge_attr, return_features=False
        )
        return (final_coordinates - coordinates).reshape(-1, self._n_particles, self._n_dimension)


class EGNNAtom(_FullyConnectedEGNN):
    """Exact ALDP ``EGNN_atom`` parameterization from DiffCLF."""

    def __init__(
        self,
        num_nodes: int,
        dimensions: int,
        atom_type_labels: Sequence[int],
        bonds: Iterable[tuple[int, int]],
        hidden_nf: int = 128,
        n_layers: int = 6,
        attention: bool = True,
        tanh: bool = False,
        time_embedding_dim: int = 128,
        use_pos_embedding: bool = True,
        atom_type_embedding_dim: int = 64,
    ):
        if len(atom_type_labels) != num_nodes:
            raise ValueError("atom_type_labels must contain one label per node")
        super().__init__(num_nodes, dimensions, time_embedding_dim)
        self.atom_type_embedding_dim = int(atom_type_embedding_dim)
        self.egnn = EGNN(
            in_node_nf=self.time_embedding_dim + self.atom_type_embedding_dim,
            in_edge_nf=2,
            hidden_nf=int(hidden_nf),
            n_layers=int(n_layers),
            recurrent=False,
            attention=bool(attention),
            tanh=bool(tanh),
            aggregation="sum",
            norm_constant=1.0,
        )
        labels = torch.as_tensor(atom_type_labels, dtype=torch.long)
        self.register_buffer("atom_type_labels", labels)
        self.atom_type_embedding_layer = nn.Embedding(int(labels.max().item()) + 1, self.atom_type_embedding_dim)
        adjacency = torch.zeros((num_nodes, num_nodes), dtype=torch.bool)
        for left, right in bonds:
            adjacency[int(left), int(right)] = True
            adjacency[int(right), int(left)] = True
        self.register_buffer("adj", adjacency)
        if not use_pos_embedding:
            raise ValueError("the function-preserving port requires use_pos_embedding=True")
        self.timestep_embed = PositionalEmbedding(self.time_embedding_dim)

    def forward(self, time: Tensor, coordinates: Tensor) -> Tensor:
        if coordinates.shape[-2:] != (self._n_particles, self._n_dimension):
            raise ValueError("coordinate shape does not match EGNNAtom")
        batch = coordinates.shape[0]
        coordinates = remove_mean(coordinates)
        edges = self._batch_edges(batch, coordinates.device)
        time_embedding = self.timestep_embed(time.reshape(batch, -1)[:, 0]).unsqueeze(1)
        time_embedding = time_embedding.expand(-1, self._n_particles, -1)
        atom_embedding = self.atom_type_embedding_layer(self.atom_type_labels)
        atom_embedding = atom_embedding.unsqueeze(0).expand(batch, -1, -1)
        features = torch.cat([time_embedding, atom_embedding], dim=-1)
        features = features.reshape(batch * self._n_particles, -1)
        flat_coordinates = coordinates.reshape(batch * self._n_particles, self._n_dimension)
        rows, columns = edges
        node_left = rows % self._n_particles
        node_right = columns % self._n_particles
        bond_mask = self.adj[node_left, node_right].unsqueeze(1)
        distance_squared = (flat_coordinates[rows] - flat_coordinates[columns]).square().sum(
            dim=1, keepdim=True
        )
        edge_attr = torch.cat([distance_squared, bond_mask.to(distance_squared.dtype)], dim=1)
        return self._velocity(features, flat_coordinates, edges, edge_attr)


class EGNNDynamics(_FullyConnectedEGNN):
    """DiffCLF's fully connected EGNN for homogeneous particle systems."""

    def __init__(
        self,
        num_nodes: int,
        dimensions: int,
        hidden_nf: int = 32,
        n_layers: int = 4,
        recurrent: bool = True,
        attention: bool = True,
        tanh: bool = False,
        aggregation: str = "sum",
        time_embedding_dim: int = 128,
        use_pos_embedding: bool = False,
    ):
        super().__init__(num_nodes, dimensions, time_embedding_dim)
        self.t_emb_dims = self.time_embedding_dim
        self.egnn = EGNN(
            in_node_nf=self.time_embedding_dim,
            in_edge_nf=1,
            hidden_nf=int(hidden_nf),
            n_layers=int(n_layers),
            recurrent=bool(recurrent),
            attention=bool(attention),
            tanh=bool(tanh),
            aggregation=str(aggregation),
            norm_constant=1.0,
        )
        self.timestep_embed = (
            PositionalEmbedding(self.time_embedding_dim)
            if use_pos_embedding
            else TimeNet(self.time_embedding_dim, self.time_embedding_dim)
        )

    def forward(self, time: Tensor, coordinates: Tensor) -> Tensor:
        if coordinates.shape[-2:] != (self._n_particles, self._n_dimension):
            raise ValueError("coordinate shape does not match EGNNDynamics")
        batch = coordinates.shape[0]
        coordinates = remove_mean(coordinates)
        rows, columns = self._batch_edges(batch, coordinates.device)
        time_embedding = self.timestep_embed(
            time.reshape(batch, -1)[:, 0]
        ).unsqueeze(1)
        features = time_embedding.expand(-1, self._n_particles, -1).reshape(
            batch * self._n_particles, self.time_embedding_dim
        )
        flat_coordinates = coordinates.reshape(
            batch * self._n_particles, self._n_dimension
        )
        distance_squared = (
            (flat_coordinates[rows] - flat_coordinates[columns])
            .square()
            .sum(dim=1, keepdim=True)
        )
        return self._velocity(features, flat_coordinates, (rows, columns), distance_squared)
