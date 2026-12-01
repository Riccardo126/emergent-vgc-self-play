"""Exhaustive verification that every standard Gen 7 2-player single-battle action is usable.

Covers all Gen 7 single-battle action categories (explicitly excluding Gen 8
Dynamax/Gigantamax and Gen 9 Terastallization):
  1. Discrete action space geometry (moves 0..3 + bench switches 0..R-1) across
     3v3, 4v4, and full 6v6 parties, with no Gen 8/9 gimmick actions.
  2. Damaging moves: Physical, Special, STAB, Type Effectiveness (0x, 0.5x, 1x, 2x, 4x),
     Priority, Recoil, Drain/Heal.
  3. Non-damaging / Status moves: Burn, Poison, Paralysis, Freeze, Self/Target Stat Boosts,
     Protect, Gen 7 Weathers (Rain, Sun, Sand), Gen 7 Terrains (Electric, Grassy, Misty,
     Psychic), Trick Room, Screens/Tailwind/Hazards, Type Change, Self-Switch (Pivot),
     Force-Switch (Phazing).
  4. Voluntary switching (to every reserve slot, switch-before-attack priority,
     stat/type reset on switch, fainted reserve masking).
  5. Forced replacement on faint & battle termination.
  6. PP exhaustion, disabled move masking, and Struggle fallback.
"""

from __future__ import annotations

import numpy as np
import pytest
from vgc2.agent import BattlePolicy
from vgc2.battle_engine import BattleCommand, BattleEngine
from vgc2.battle_engine.game_state import State
from vgc2.battle_engine.modifiers import Category, Hazard, Nature, Stat, Status, Terrain, Type, Weather
from vgc2.battle_engine.move import Move
from vgc2.battle_engine.pokemon import Pokemon, PokemonSpecies
from vgc2.battle_engine.team import Team

from pokemon_vgc_rl.env import Gen7SinglesActionSpace, Gen7SinglesBattleEnv


class FixedCommandPolicy(BattlePolicy):
    """Deterministic opponent that plays a fixed BattleCommand (or sequence) every turn."""

    def __init__(self, commands: BattleCommand | list[BattleCommand] = (0, 0)):
        self._commands = [commands] if isinstance(commands, tuple) else list(commands)
        self._idx = 0

    def on_new_battle(self):
        self._idx = 0

    def decision(self, state: State, opp_view=None) -> list[BattleCommand]:
        cmd = self._commands[min(self._idx, len(self._commands) - 1)]
        self._idx += 1
        return [cmd]


def _make_move(
    pkm_type: Type = Type.NORMAL,
    base_power: int = 80,
    category: Category = Category.PHYSICAL,
    accuracy: float = 1.0,
    max_pp: int = 10,
    **kwargs,
) -> Move:
    return Move(
        pkm_type=pkm_type,
        base_power=base_power,
        accuracy=accuracy,
        max_pp=max_pp,
        category=category,
        **kwargs,
    )


def _noop_move() -> Move:
    """Harmless 100%-accurate status move with no side effects for deterministic opponent turns."""
    return _make_move(
        pkm_type=Type.NORMAL,
        base_power=0,
        category=Category.OTHER,
        accuracy=1.0,
        max_pp=20,
        effect_prob=0.0,
    )


def _make_pkm(
    name: str,
    types: list[Type],
    moves: list[Move],
    base_stats: tuple[int, int, int, int, int, int] = (100, 100, 100, 100, 100, 100),
) -> Pokemon:
    padded = list(moves)
    while len(padded) < 4:
        padded.append(_noop_move())
    species = PokemonSpecies(base_stats=base_stats, types=types, moves=padded[:4], name=name)
    return Pokemon(
        species=species,
        move_indexes=[0, 1, 2, 3],
        level=100,
        evs=(0, 0, 0, 0, 0, 0),
        ivs=(31, 31, 31, 31, 31, 31),
        nature=Nature.SERIOUS,
    )


def _make_env(team0: Team, team1: Team, opp_cmd: BattleCommand | list[BattleCommand] = (0, 0)) -> Gen7SinglesBattleEnv:
    env = Gen7SinglesBattleEnv(
        team_size=len(team0.members),
        max_moves=4,
        fixed_matchup=(team0, team1),
        opponent=FixedCommandPolicy(opp_cmd),
        strict_action_mask=True,
    )
    env.reset(seed=0)
    return env


# ---------------------------------------------------------------------------
# 1. Gen 7 Action Space Geometry & Absence of Gen 8 / Gen 9 Mechanics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("team_size,expected_actions", [(3, 6), (4, 7), (6, 9)])
def test_gen7_action_space_geometry_and_roundtrip(team_size: int, expected_actions: int):
    codec = Gen7SinglesActionSpace(team_size=team_size, max_moves=4)
    assert codec.n_actions == expected_actions
    for action in range(codec.n_actions):
        cmd = codec.decode(action)
        assert codec.encode(cmd) == action
        if action < 4:
            assert codec.is_move_action(action)
            assert not codec.is_switch_action(action)
            assert cmd == (action, 0)
            assert codec.describe(action) == f"MOVE_{action}"
        else:
            assert codec.is_switch_action(action)
            assert not codec.is_move_action(action)
            assert cmd == (-1, action - 4)
            assert codec.describe(action) == f"SWITCH_{action - 4}"


def test_no_gen8_or_gen9_gimmick_actions_present():
    """Confirm neither the action space nor vgc2 Move/Pokemon exposes Dynamax (Gen 8) or Tera (Gen 9)."""
    codec = Gen7SinglesActionSpace(team_size=6, max_moves=4)
    labels = [codec.describe(a).lower() for a in range(codec.n_actions)]
    for forbidden in ("dynamax", "gigantamax", "max_", "tera", "terastallize"):
        assert all(forbidden not in lbl for lbl in labels)
        assert not hasattr(Move, forbidden)
        assert not hasattr(Pokemon, forbidden)


# ---------------------------------------------------------------------------
# 2. Damaging Moves: Physical, Special, STAB, Type Chart, Priority, Recoil, Drain
# ---------------------------------------------------------------------------


def test_physical_special_type_effectiveness_and_immunity():
    """All 4 move slots work: Physical neutral, Special super-effective (4x), resisted (0.5x), immune (0x)."""
    attacker = _make_pkm(
        "Attacker",
        types=[Type.DARK],  # Non-STAB for all 4 test moves
        moves=[
            _make_move(Type.NORMAL, 80, Category.PHYSICAL),   # slot 0: neutral vs Water/Ground
            _make_move(Type.GRASS, 80, Category.SPECIAL),     # slot 1: 4x SE vs Water/Ground
            _make_move(Type.FIRE, 80, Category.SPECIAL),      # slot 2: 0.5x NVE vs Water/Ground
            _make_move(Type.ELECTRIC, 80, Category.SPECIAL),  # slot 3: 0x immune vs Water/Ground
        ],
    )
    bench = _make_pkm("Bench", [Type.NORMAL], [_noop_move()])
    defender = _make_pkm("SwampertLike", [Type.WATER, Type.GROUND], [_noop_move()], base_stats=(200, 100, 100, 100, 100, 100))

    damages: dict[int, int] = {}
    for slot in range(4):
        env = _make_env(Team([attacker, bench]), Team([defender, bench]))
        opp_pkm = env.engine.state.sides[1].team.active[0]
        hp_before = opp_pkm.hp
        _, _, _, _, info = env.step(slot)
        damages[slot] = hp_before - opp_pkm.hp
        assert env.engine.state.sides[0].team.active[0].battling_moves[slot].pp == 9
        if slot == 1:
            assert info["is_super_effective"] is True
        else:
            assert info["is_super_effective"] is False

    assert damages[3] == 0, "Electric move must deal 0 damage to Ground type"
    assert 0 < damages[2] < damages[0] < damages[1], f"Expected NVE < Neutral < 4x SE, got {damages}"


def test_stab_bonus():
    """STAB move (matching user's type) deals ~1.5x damage of an identical non-STAB move."""
    attacker = _make_pkm(
        "FireMon",
        types=[Type.FIRE],
        moves=[
            _make_move(Type.FIRE, 80, Category.SPECIAL),    # STAB
            _make_move(Type.WATER, 80, Category.SPECIAL),   # Non-STAB
        ],
    )
    defender = _make_pkm("NeutralMon", [Type.NORMAL], [_noop_move()], base_stats=(200, 100, 100, 100, 100, 100))
    bench = _make_pkm("Bench", [Type.NORMAL], [_noop_move()])

    env_stab = _make_env(Team([attacker, bench]), Team([defender, bench]))
    hp0 = env_stab.engine.state.sides[1].team.active[0].hp
    env_stab.step(0)
    dmg_stab = hp0 - env_stab.engine.state.sides[1].team.active[0].hp

    env_non = _make_env(Team([attacker, bench]), Team([defender, bench]))
    hp1 = env_non.engine.state.sides[1].team.active[0].hp
    env_non.step(1)
    dmg_non = hp1 - env_non.engine.state.sides[1].team.active[0].hp

    assert dmg_stab > dmg_non
    assert pytest.approx(dmg_stab / dmg_non, rel=0.05) == 1.5


def test_priority_move_acts_before_faster_opponent():
    """A slower Pokemon using a +1 priority KO move strikes before a faster opponent can attack."""
    slow_user = _make_pkm(
        "QuickAttacker",
        [Type.NORMAL],
        [_make_move(Type.NORMAL, 140, Category.PHYSICAL, priority=1)],
        base_stats=(100, 140, 100, 100, 100, 40),
    )
    fast_fragile_opp = _make_pkm(
        "GlassCannon",
        [Type.NORMAL],
        [_make_move(Type.NORMAL, 140, Category.PHYSICAL, priority=0)],
        base_stats=(20, 140, 20, 100, 20, 140),
    )
    env = _make_env(Team([slow_user]), Team([fast_fragile_opp]), opp_cmd=(0, 0))
    my_hp_before = env.engine.state.sides[0].team.active[0].hp
    _, reward, terminated, _, info = env.step(0)
    assert terminated
    assert info["winning_side"] == 0
    assert reward == 1.0
    assert env.engine.state.sides[0].team.active[0].hp == my_hp_before


def test_recoil_and_drain_heal_moves():
    """Recoil move damages user; drain move heals damaged user."""
    user = _make_pkm(
        "Bruiser",
        [Type.NORMAL],
        [
            _make_move(Type.NORMAL, 100, Category.PHYSICAL, recoil=0.5, effect_prob=1.0),
            _make_move(Type.NORMAL, 100, Category.PHYSICAL, heal=0.5, effect_prob=1.0),
        ],
        base_stats=(150, 100, 100, 100, 100, 100),
    )
    opp = _make_pkm("Tank", [Type.NORMAL], [_noop_move()], base_stats=(200, 100, 100, 100, 100, 100))
    env = _make_env(Team([user]), Team([opp]))

    my_pkm = env.engine.state.sides[0].team.active[0]
    opp_pkm = env.engine.state.sides[1].team.active[0]
    max_hp = my_pkm.hp

    # Turn 1: Recoil move damages opponent and hurts self
    env.step(0)
    assert opp_pkm.hp < opp_pkm.constants.stats[Stat.MAX_HP]
    hp_after_recoil = my_pkm.hp
    assert hp_after_recoil < max_hp

    # Turn 2: Drain/heal move damages opponent and heals self
    env.step(1)
    assert my_pkm.hp > hp_after_recoil


# ---------------------------------------------------------------------------
# 3. Non-Damaging / Status Moves (Statuses, Boosts, Protect, Weather, Terrain, Field, Pivots)
# ---------------------------------------------------------------------------


def test_status_moves_burn_poison_paralysis_and_freeze_thaw():
    """Verify Burn, Poison, Paralysis, and Freeze status infliction and core Gen 7 effects."""
    inflicter = _make_pkm(
        "StatusUser",
        [Type.NORMAL],
        [
            _make_move(Type.FIRE, 0, Category.OTHER, status=Status.BURN, effect_prob=1.0),
            _make_move(Type.POISON, 0, Category.OTHER, status=Status.POISON, effect_prob=1.0),
            _make_move(Type.ELECTRIC, 0, Category.OTHER, status=Status.PARALYZED, effect_prob=1.0),
            _make_move(Type.ICE, 0, Category.OTHER, status=Status.FROZEN, effect_prob=1.0),
        ],
    )
    target = _make_pkm("Target", [Type.NORMAL], [_noop_move()], base_stats=(150, 100, 100, 100, 100, 100))

    # Burn: inflicts BURN + end-of-turn burn damage
    env = _make_env(Team([inflicter]), Team([target]))
    hp0 = env.engine.state.sides[1].team.active[0].hp
    _, _, _, _, info = env.step(0)
    assert info["is_status_move"] is True
    assert env.engine.state.sides[1].team.active[0].status == Status.BURN
    assert env.engine.state.sides[1].team.active[0].hp < hp0

    # Poison: inflicts POISON + end-of-turn poison damage
    env = _make_env(Team([inflicter]), Team([target]))
    hp0 = env.engine.state.sides[1].team.active[0].hp
    env.step(1)
    assert env.engine.state.sides[1].team.active[0].status == Status.POISON
    assert env.engine.state.sides[1].team.active[0].hp < hp0

    # Paralysis: inflicts PARALYZED
    env = _make_env(Team([inflicter]), Team([target]))
    env.step(2)
    assert env.engine.state.sides[1].team.active[0].status == Status.PARALYZED

    # Freeze: inflicts FROZEN; Fire damaging move thaws target
    fire_user = _make_pkm(
        "IceFire",
        [Type.NORMAL],
        [
            _make_move(Type.ICE, 0, Category.OTHER, status=Status.FROZEN, effect_prob=1.0),
            _make_move(Type.FIRE, 40, Category.SPECIAL),
        ],
    )
    env = _make_env(Team([fire_user]), Team([target]))
    env.step(0)
    assert env.engine.state.sides[1].team.active[0].status == Status.FROZEN
    env.step(1)
    assert env.engine.state.sides[1].team.active[0].status == Status.NONE


def test_self_boost_and_target_debuff_moves():
    """Verify Swords-Dance-like self boosts and Leer-like target debuffs update stats and damage."""
    user = _make_pkm(
        "SetupSweeper",
        [Type.NORMAL],
        [
            _make_move(Type.NORMAL, 0, Category.OTHER, boosts=(0, 2, 0, 0, 0, 0, 0, 0), self_boosts=True, effect_prob=1.0),
            _make_move(Type.NORMAL, 0, Category.OTHER, boosts=(0, 0, -2, 0, 0, 0, 0, 0), self_boosts=False, effect_prob=1.0),
            _make_move(Type.NORMAL, 50, Category.PHYSICAL),
        ],
        base_stats=(150, 100, 100, 100, 100, 120),
    )
    opp = _make_pkm("Dummy", [Type.NORMAL], [_noop_move()], base_stats=(250, 100, 100, 100, 100, 80))

    env = _make_env(Team([user]), Team([opp]))
    opp_pkm = env.engine.state.sides[1].team.active[0]
    hp0 = opp_pkm.hp
    env.step(2)
    base_dmg = hp0 - opp_pkm.hp

    env.step(0)  # +2 Atk
    assert env.engine.state.sides[0].team.active[0].boosts[Stat.ATTACK] == 2
    hp1 = opp_pkm.hp
    env.step(2)
    boosted_dmg = hp1 - opp_pkm.hp
    assert boosted_dmg > base_dmg

    env.step(1)  # -2 Opp Def
    assert opp_pkm.boosts[Stat.DEFENSE] == -2
    hp2 = opp_pkm.hp
    env.step(2)
    debuffed_dmg = hp2 - opp_pkm.hp
    assert debuffed_dmg > boosted_dmg


def test_protect_blocks_incoming_attack():
    """Protect prevents damage from an opponent's attack on the same turn."""
    protector = _make_pkm(
        "Protector",
        [Type.NORMAL],
        [_make_move(Type.NORMAL, 0, Category.OTHER, priority=4, protect=True, effect_prob=1.0)],
    )
    attacker = _make_pkm("Attacker", [Type.NORMAL], [_make_move(Type.NORMAL, 100, Category.PHYSICAL)])
    env = _make_env(Team([protector]), Team([attacker]), opp_cmd=(0, 0))

    hp_before = env.engine.state.sides[0].team.active[0].hp
    env.step(0)
    assert env.engine.state.sides[0].team.active[0].hp == hp_before


def test_gen7_weathers_terrains_and_trick_room():
    """Verify Gen 7 Weather (Rain/Sun/Sand), Terrain (Electric/Grassy/Misty/Psychic), and Trick Room."""
    weather_setter = _make_pkm(
        "WeatherMon",
        [Type.ROCK],  # Immune to Sand damage
        [
            _make_move(Type.WATER, 0, Category.OTHER, weather_start=Weather.RAIN, effect_prob=1.0),
            _make_move(Type.FIRE, 0, Category.OTHER, weather_start=Weather.SUN, effect_prob=1.0),
            _make_move(Type.ROCK, 0, Category.OTHER, weather_start=Weather.SAND, effect_prob=1.0),
            _make_move(Type.PSYCHIC, 0, Category.OTHER, toggle_trickroom=True, effect_prob=1.0),
        ],
    )
    target = _make_pkm("SandVictim", [Type.NORMAL], [_noop_move()], base_stats=(150, 100, 100, 100, 100, 100))

    env = _make_env(Team([weather_setter]), Team([target]))
    env.step(0)
    assert env.engine.state.weather == Weather.RAIN
    env.step(1)
    assert env.engine.state.weather == Weather.SUN
    hp_before_sand = env.engine.state.sides[1].team.active[0].hp
    env.step(2)
    assert env.engine.state.weather == Weather.SAND
    assert env.engine.state.sides[1].team.active[0].hp < hp_before_sand
    env.step(3)
    assert env.engine.state.trickroom is True

    # Gen 7 Terrains: Electric, Grassy, Misty, Psychic (and Psychic Terrain blocks priority!)
    terrain_setter = _make_pkm(
        "TapuLike",
        [Type.FAIRY],
        [
            _make_move(Type.ELECTRIC, 0, Category.OTHER, field_start=Terrain.ELECTRIC_TERRAIN, effect_prob=1.0),
            _make_move(Type.GRASS, 0, Category.OTHER, field_start=Terrain.GRASSY_TERRAIN, effect_prob=1.0),
            _make_move(Type.FAIRY, 0, Category.OTHER, field_start=Terrain.MISTY_TERRAIN, effect_prob=1.0),
            _make_move(Type.PSYCHIC, 0, Category.OTHER, field_start=Terrain.PSYCHIC_TERRAIN, effect_prob=1.0),
        ],
        base_stats=(150, 100, 100, 100, 100, 130),
    )
    prio_opp = _make_pkm("PrioOpp", [Type.NORMAL], [_make_move(Type.NORMAL, 80, Category.PHYSICAL, priority=1)])
    env = _make_env(Team([terrain_setter]), Team([prio_opp]), opp_cmd=(0, 0))
    for slot, expected_terrain in enumerate(
        (Terrain.ELECTRIC_TERRAIN, Terrain.GRASSY_TERRAIN, Terrain.MISTY_TERRAIN, Terrain.PSYCHIC_TERRAIN)
    ):
        env.step(slot)
        assert env.engine.state.field == expected_terrain
    # On Psychic Terrain, opponent's priority move deals 0 damage
    hp_before = env.engine.state.sides[0].team.active[0].hp
    env.step(3)
    assert env.engine.state.sides[0].team.active[0].hp == hp_before


def test_side_conditions_and_type_change_moves():
    """Verify Reflect, Light Screen, Tailwind, Stealth Rock, Toxic Spikes, and Change Type activate cleanly."""
    support1 = _make_pkm(
        "Support1",
        [Type.NORMAL],
        [
            _make_move(Type.PSYCHIC, 0, Category.OTHER, toggle_reflect=True, effect_prob=1.0),
            _make_move(Type.PSYCHIC, 0, Category.OTHER, toggle_lightscreen=True, effect_prob=1.0),
            _make_move(Type.FLYING, 0, Category.OTHER, toggle_tailwind=True, effect_prob=1.0),
            _make_move(Type.ROCK, 0, Category.OTHER, hazard=Hazard.STEALTH_ROCK, effect_prob=1.0),
        ],
    )
    support2 = _make_pkm(
        "Support2",
        [Type.NORMAL],
        [
            _make_move(Type.FIRE, 0, Category.OTHER, hazard=Hazard.TOXIC_SPIKES, effect_prob=1.0),
            _make_move(Type.NORMAL, 0, Category.OTHER, change_type=True, effect_prob=1.0),
        ],
    )
    opp = _make_pkm("Opp", [Type.NORMAL], [_noop_move()])

    env = _make_env(Team([support1, support2]), Team([opp, opp]))
    env.step(0)
    assert env.engine.state.sides[0].conditions.reflect is True
    env.step(1)
    assert env.engine.state.sides[0].conditions.lightscreen is True
    env.step(2)
    assert env.engine.state.sides[0].conditions.tailwind is True
    env.step(3)
    assert env.engine.state.sides[0].conditions.stealth_rock is True

    # Switch to support2 (action 4 = SWITCH_0) and test Toxic Spikes + Type Change
    env.step(4)
    assert env.engine.state.sides[0].team.active[0].constants.species.name == "Support2"
    env.step(0)
    assert env.engine.state.sides[0].conditions.poison_spikes is True
    env.step(1)
    # change_type changes user's type to move 0's type (FIRE)
    assert env.engine.state.sides[0].team.active[0].types == [Type.FIRE]


def test_self_switch_pivot_and_force_switch_phazing():
    """Verify pivot moves (U-turn) switch user out and phazing moves (Roar) switch opponent out."""
    pivoter = _make_pkm(
        "PivotMon",
        [Type.BUG],
        [
            _make_move(Type.BUG, 70, Category.PHYSICAL, self_switch=True, effect_prob=1.0),
            _make_move(Type.NORMAL, 0, Category.OTHER, force_switch=True, effect_prob=1.0),
        ],
    )
    ally = _make_pkm("AllyBench", [Type.STEEL], [_noop_move()])
    opp1 = _make_pkm("OppLead", [Type.NORMAL], [_noop_move()], base_stats=(200, 100, 100, 100, 100, 100))
    opp2 = _make_pkm("OppBench", [Type.WATER], [_noop_move()], base_stats=(200, 100, 100, 100, 100, 100))

    # Self-switch pivot
    env = _make_env(Team([pivoter, ally]), Team([opp1, opp2]))
    env.step(0)
    assert env.engine.state.sides[0].team.active[0].constants.species.name == "AllyBench"
    assert env.engine.state.sides[1].team.active[0].hp < opp1.stats[Stat.MAX_HP]

    # Force-switch phazing
    env2 = _make_env(Team([pivoter, ally]), Team([opp1, opp2]))
    env2.step(1)
    assert env2.engine.state.sides[1].team.active[0].constants.species.name == "OppBench"


# ---------------------------------------------------------------------------
# 4. Voluntary Switching (All Slots in 6v6, Switch Priority, Boost Reset, Masking)
# ---------------------------------------------------------------------------


def test_voluntary_switching_every_bench_slot_in_full_gen7_6v6_party():
    """In a full 6v6 party, every switch action (SWITCH_0 .. SWITCH_4) must be selectable and swap correctly."""
    party0 = [_make_pkm(f"Ally_{i}", [Type.NORMAL], [_noop_move()]) for i in range(6)]
    party1 = [_make_pkm(f"Foe_{i}", [Type.NORMAL], [_noop_move()]) for i in range(6)]
    env = _make_env(Team(party0), Team(party1))

    assert env.action_space.n == 9  # 4 moves + 5 bench switches
    mask = env.action_masks()
    assert mask.all()

    for r_idx in range(5):
        expected_in = env.engine.state.sides[0].team.reserve[r_idx].constants.species.name
        old_active = env.engine.state.sides[0].team.active[0].constants.species.name
        _, _, terminated, _, info = env.step(4 + r_idx)
        assert not terminated
        assert info["is_switch"] is True
        assert info["action_type"] == "switch"
        assert env.engine.state.sides[0].team.active[0].constants.species.name == expected_in
        assert env.engine.state.sides[0].team.reserve[r_idx].constants.species.name == old_active


def test_switch_resolves_before_attack_and_resets_boosts():
    """Switching resolves prior to opponent's attack and clears active Pokemon's stat boosts."""
    lead = _make_pkm(
        "BoostedLead",
        [Type.NORMAL],
        [_make_move(Type.NORMAL, 0, Category.OTHER, boosts=(0, 2, 0, 0, 0, 0, 0, 0), self_boosts=True, effect_prob=1.0)],
    )
    wall = _make_pkm("SwitchInWall", [Type.STEEL], [_noop_move()], base_stats=(150, 100, 120, 100, 120, 80))
    attacker = _make_pkm("FoeAttacker", [Type.NORMAL], [_make_move(Type.NORMAL, 80, Category.PHYSICAL)])

    # Turn 1: foe uses noop (move 1), lead boosts. Turn 2: foe attacks (move 0), lead switches to wall!
    attacker_with_noop = _make_pkm(
        "FoeAttacker",
        [Type.NORMAL],
        [_make_move(Type.NORMAL, 80, Category.PHYSICAL), _noop_move()],
    )
    env = _make_env(Team([lead, wall]), Team([attacker_with_noop, attacker_with_noop]), opp_cmd=[(1, 0), (0, 0)])

    env.step(0)  # Lead boosts to +2 Atk
    assert env.engine.state.sides[0].team.active[0].boosts[Stat.ATTACK] == 2
    lead_hp_before = env.engine.state.sides[0].team.active[0].hp

    env.step(4)  # SWITCH_0 to SwitchInWall while foe attacks
    active_after = env.engine.state.sides[0].team.active[0]
    reserve_after = env.engine.state.sides[0].team.reserve[0]
    assert active_after.constants.species.name == "SwitchInWall"
    assert active_after.hp < active_after.constants.stats[Stat.MAX_HP], "Incoming switch-in must absorb the attack"
    assert reserve_after.hp == lead_hp_before, "Switched-out lead must not take the attack"
    assert reserve_after.boosts[Stat.ATTACK] == 0, "Switching out must reset stat boosts"


def test_fainted_reserve_is_masked_and_rejected():
    """When a Pokemon faints, automatic replacement occurs and switching back to the fainted slot is masked out."""
    fragile = _make_pkm("Fragile", [Type.NORMAL], [_noop_move()], base_stats=(10, 10, 10, 10, 10, 10))
    survivor = _make_pkm("Survivor", [Type.NORMAL], [_noop_move()], base_stats=(150, 100, 100, 100, 100, 100))
    nuker = _make_pkm(
        "Nuker",
        [Type.FIGHT],
        [_make_move(Type.FIGHT, 140, Category.PHYSICAL), _noop_move()],
        base_stats=(150, 140, 100, 100, 100, 140),
    )

    env = _make_env(Team([fragile, survivor]), Team([nuker, nuker]), opp_cmd=[(0, 0), (1, 0)])
    assert env.action_masks()[4] is np.True_  # SWITCH_0 initially legal

    env.step(0)  # Fragile faints -> Survivor auto-switches in, Fragile moves to reserve[0] fainted
    assert env.engine.state.sides[0].team.active[0].constants.species.name == "Survivor"
    assert env.engine.state.sides[0].team.reserve[0].fainted()

    mask = env.action_masks()
    assert mask[4] is np.False_, "Fainted reserve slot must be masked out"
    with pytest.raises(ValueError, match="Illegal action"):
        env.step(4)


# ---------------------------------------------------------------------------
# 5. PP Exhaustion, Disabled Moves, and Struggle Fallback
# ---------------------------------------------------------------------------


def test_pp_exhaustion_masking_and_struggle_fallback():
    """Exhausting PP masks out individual moves; exhausting ALL PP unlocks Struggle (action 0)."""
    user = _make_pkm(
        "LowPPMon",
        [Type.NORMAL],
        [
            _make_move(Type.NORMAL, 40, Category.PHYSICAL, max_pp=1),
            _make_move(Type.NORMAL, 40, Category.PHYSICAL, max_pp=1),
            _make_move(Type.NORMAL, 40, Category.PHYSICAL, max_pp=1),
            _make_move(Type.NORMAL, 40, Category.PHYSICAL, max_pp=1),
        ],
        base_stats=(150, 100, 100, 100, 100, 100),
    )
    opp = _make_pkm("PunchingBag", [Type.NORMAL], [_noop_move()], base_stats=(250, 100, 100, 100, 100, 100))
    env = _make_env(Team([user]), Team([opp]))

    # Use moves 0, 1, 2, 3 once each to exhaust all PP
    for slot in range(4):
        assert env.action_masks()[slot] is np.True_
        env.step(slot)
        if slot < 3:
            assert env.action_masks()[slot] is np.False_, f"0-PP move {slot} must be masked out"

    # Now all 4 moves have 0 PP -> Struggle state!
    assert env.action_codec.is_struggle_state(env.engine.state.sides[0].team)
    mask = env.action_masks()
    assert mask.tolist() == [True, False, False, False], f"Expected Struggle mask [True, False, False, False], got {mask}"

    my_pkm = env.engine.state.sides[0].team.active[0]
    opp_pkm = env.engine.state.sides[1].team.active[0]
    my_hp_before = my_pkm.hp
    opp_hp_before = opp_pkm.hp

    _, _, _, _, info = env.step(0)
    assert info["is_struggle"] is True
    assert info["action_type"] == "struggle"
    assert opp_pkm.hp < opp_hp_before, "Struggle must deal damage to defender"
    assert my_pkm.hp < my_hp_before, "Struggle must inflict recoil damage on user"


def test_disabled_move_is_masked_and_all_disabled_falls_back_to_struggle():
    """Disabled moves are masked out; if the only remaining PP move is disabled, Struggle runs without crashing."""
    user = _make_pkm(
        "DisabledMon",
        [Type.NORMAL],
        [
            _make_move(Type.NORMAL, 40, Category.PHYSICAL, max_pp=5),
            _make_move(Type.NORMAL, 40, Category.PHYSICAL, max_pp=1),
            _make_move(Type.NORMAL, 40, Category.PHYSICAL, max_pp=1),
            _make_move(Type.NORMAL, 40, Category.PHYSICAL, max_pp=1),
        ],
    )
    opp = _make_pkm("Tank", [Type.NORMAL], [_noop_move()], base_stats=(250, 100, 100, 100, 100, 100))
    env = _make_env(Team([user]), Team([opp]))

    # Disable move 0 while moves 1..3 still have PP
    active = env.engine.state.sides[0].team.active[0]
    active.battling_moves[0].disabled = True
    mask = env.action_masks()
    assert mask[0] is np.False_
    assert mask[1] is np.True_

    # Exhaust moves 1, 2, 3 so only disabled move 0 has PP > 0
    for slot in (1, 2, 3):
        env.step(slot)

    # Struggle fallback must activate and execute cleanly without StopIteration
    mask = env.action_masks()
    assert mask[0] is np.True_
    _, _, _, _, info = env.step(0)
    assert info["is_struggle"] is True


# ---------------------------------------------------------------------------
# 6. Two-Player Simultaneous Turn Interactions (Double Switch & Trick Room Order)
# ---------------------------------------------------------------------------


def test_simultaneous_two_player_double_switch():
    """Both players switching on the same turn must both resolve cleanly."""
    a1 = _make_pkm("A_Lead", [Type.NORMAL], [_noop_move()])
    a2 = _make_pkm("A_Bench", [Type.WATER], [_noop_move()])
    b1 = _make_pkm("B_Lead", [Type.NORMAL], [_noop_move()])
    b2 = _make_pkm("B_Bench", [Type.FIRE], [_noop_move()])

    env = _make_env(Team([a1, a2]), Team([b1, b2]), opp_cmd=(-1, 0))
    _, _, terminated, _, _ = env.step(4)  # Side 0 SWITCH_0 while Side 1 SWITCH_0
    assert not terminated
    assert env.engine.state.sides[0].team.active[0].constants.species.name == "A_Bench"
    assert env.engine.state.sides[1].team.active[0].constants.species.name == "B_Bench"


def test_trick_room_reverses_two_player_speed_order():
    """Under Trick Room, the slower Pokemon acts before the faster Pokemon on simultaneous attacks."""
    slow = _make_pkm(
        "SlowRoomer",
        [Type.PSYCHIC],
        [
            _make_move(Type.PSYCHIC, 0, Category.OTHER, toggle_trickroom=True, effect_prob=1.0),
            _make_move(Type.NORMAL, 140, Category.PHYSICAL),
        ],
        base_stats=(150, 140, 100, 100, 100, 30),
    )
    fast = _make_pkm(
        "FastSweeper",
        [Type.NORMAL],
        [
            _noop_move(),
            _make_move(Type.NORMAL, 140, Category.PHYSICAL),
        ],
        base_stats=(20, 140, 20, 100, 20, 140),
    )

    # Turn 1: slow sets Trick Room while fast no-ops; Turn 2: both attack simultaneously -> slow KOs fast first!
    env = _make_env(Team([slow]), Team([fast]), opp_cmd=[(0, 0), (1, 0)])
    env.step(0)
    assert env.engine.state.trickroom is True

    slow_hp_before = env.engine.state.sides[0].team.active[0].hp
    _, reward, terminated, _, info = env.step(1)
    assert terminated
    assert info["winning_side"] == 0
    assert reward == 1.0
    assert env.engine.state.sides[0].team.active[0].hp == slow_hp_before

