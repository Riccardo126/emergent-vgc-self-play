"""Deterministic Gen 7 team pool generation and safe episode cloning."""

from __future__ import annotations

import random
from typing import Sequence

import numpy as np
from vgc2.battle_engine.modifiers import Weather
from vgc2.battle_engine.move import Move
from vgc2.battle_engine.pokemon import Pokemon, PokemonSpecies
from vgc2.battle_engine.team import Team
from vgc2.competition.match import label_teams
from vgc2.util.generator import gen_move, gen_pkm, gen_pkm_species, gen_team

# Gen 7 weathers supported by vgc2 (excludes Gen 9 Weather.SNOW).
GEN7_WEATHERS: tuple[Weather, ...] = (Weather.RAIN, Weather.SUN, Weather.SAND)


def _gen_gen7_move(rng: np.random.Generator) -> Move:
    """Generate a synthetic move while restricting weather effects to Gen 7."""
    move = gen_move(rng)
    if move.weather_start == Weather.SNOW:
        move.weather_start = GEN7_WEATHERS[int(rng.integers(0, len(GEN7_WEATHERS)))]
    return move


def _gen_gen7_move_set(n: int, rng: np.random.Generator, _gen_move=_gen_gen7_move) -> list[Move]:
    return [_gen_gen7_move(rng) for _ in range(n)]


def generate_team_pool(
    n_teams: int,
    team_size: int = 3,
    max_moves: int = 4,
    seed: int = 42,
    gen7_only_weather: bool = True,
) -> list[Team]:
    """Generate a reproducible fixed pool of N teams using a fixed seed.

    Saves and restores Python's global `random` state because `vgc2.util.generator`
    calls `random.sample` internally alongside its NumPy `Generator`.
    """
    if n_teams < 1:
        raise ValueError(f"n_teams must be >= 1, got {n_teams}")
    if team_size < 1:
        raise ValueError(f"team_size must be >= 1, got {team_size}")
    if max_moves < 1 or max_moves > 4:
        raise ValueError(f"max_moves must be in [1, 4], got {max_moves}")

    np_rng = np.random.default_rng(seed)
    py_state = random.getstate()
    try:
        random.seed(seed)
        move_set_gen = _gen_gen7_move_set if gen7_only_weather else None
        teams: list[Team] = []
        for _ in range(n_teams):
            if move_set_gen is not None:
                team = gen_team(
                    n=team_size,
                    n_moves=max_moves,
                    rng=np_rng,
                    _gen_move_set=move_set_gen,
                    _gen_pkm_species=gen_pkm_species,
                    _gen_pkm=gen_pkm,
                )
            else:
                team = gen_team(n=team_size, n_moves=max_moves, rng=np_rng)
            teams.append(team)
    finally:
        random.setstate(py_state)

    # Assign unique deterministic species & move IDs across the whole pool.
    species_id = 0
    move_id = 0
    for team in teams:
        for pkm in team.members:
            pkm.species.id = species_id
            species_id += 1
            for move in pkm.species.moves:
                if move.id == -1:
                    move.id = move_id
                    move_id += 1

    return teams


def clone_team(team: Team) -> Team:
    """Create a fresh episode-local copy of a Team with clean view/instance lists."""
    members: list[Pokemon] = []
    for pkm in team.members:
        moves_copy = list(pkm.moves)
        species_copy = PokemonSpecies(
            base_stats=pkm.species.base_stats,
            types=list(pkm.species.types),
            moves=moves_copy,
            name=pkm.species.name,
        )
        species_copy.id = pkm.species.id
        members.append(
            Pokemon(
                species=species_copy,
                move_indexes=list(range(len(moves_copy))),
                level=pkm.level,
                evs=pkm.evs,
                ivs=pkm.ivs,
                nature=pkm.nature,
            )
        )
    cloned = Team(members)
    return cloned


def ensure_labeled_pair(team0: Team, team1: Team) -> None:
    """Ensure species and move IDs are assigned on a pair of teams."""
    label_teams((team0, team1))


def pool_summary(teams: Sequence[Team]) -> dict[str, int]:
    """Return quick diagnostic counts for a team pool."""
    return {
        "n_teams": len(teams),
        "team_size": len(teams[0].members) if teams else 0,
        "total_pokemon": sum(len(t.members) for t in teams),
    }
