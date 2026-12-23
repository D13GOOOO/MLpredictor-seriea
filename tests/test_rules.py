"""Tests for the final table and Serie A's tie-breaks (``seriea.simulation.rules``)."""

import numpy as np

from seriea.simulation.rules import Scores, final_table


def _scores(rows: list[tuple[int, int, int, int]]) -> Scores:
    """One season from (home, away, home goals, away goals), teams given as numbers."""
    home, away, home_goals, away_goals = (np.array(column) for column in zip(*rows, strict=True))
    return Scores(home, away, home_goals[None, :], away_goals[None, :])


def _order(scores: Scores, teams: int, **options: object) -> list[int]:
    """The teams from first to last, in the only season of ``scores``."""
    table = final_table(scores, teams, np.random.default_rng(0), **options)  # type: ignore[arg-type]
    return [int(team) for team in np.argsort(table.positions[0])]


def test_points_decide_first() -> None:
    """Three for a win and one for a draw, whatever the goals."""
    scores = _scores([(0, 1, 1, 0), (1, 2, 9, 0), (2, 0, 0, 0)])
    table = final_table(scores, 3, np.random.default_rng(0))
    assert table.points.tolist() == [[4, 3, 1]]
    assert table.positions.tolist() == [[1, 2, 3]]


def test_three_level_teams_are_ranked_by_the_matches_among_them() -> None:
    """All on 5 points, in their direct matches too: the goals in those matches decide."""
    rows = [(0, 1, 1, 0), (1, 0, 0, 0), (1, 2, 8, 0), (2, 1, 1, 1), (0, 2, 0, 1), (2, 0, 0, 0)]
    # Goal difference: team 0 has 0, team 1 has +7, team 2 has -7.
    assert _order(_scores(rows), 3) == [1, 0, 2]


def test_the_direct_matches_come_before_the_goal_difference() -> None:
    """Teams 0 and 1 level on points; 1 has the better goal difference but lost to 0."""
    rows = [(0, 1, 2, 1), (1, 0, 0, 0), (0, 2, 0, 1), (1, 2, 5, 0), (0, 3, 1, 0), (1, 3, 1, 0)]
    # 0: 3 + 1 + 0 + 3 = 7;  1: 0 + 1 + 3 + 3 = 7;  2: 3;  3: 0.
    assert _order(_scores(rows), 4) == [0, 1, 2, 3]


def test_after_the_direct_matches_the_goals() -> None:
    """Level in the direct matches too: overall goal difference, then goals scored."""
    direct = [(0, 1, 1, 0), (1, 0, 1, 0)]
    better_difference = [*direct, (0, 2, 1, 0), (1, 2, 3, 0)]
    assert _order(_scores(better_difference), 3)[0] == 1
    more_goals = [*direct, (0, 2, 3, 2), (1, 2, 1, 0)]
    assert _order(_scores(more_goals), 3)[0] == 0


def test_the_last_resort_is_a_draw_of_lots() -> None:
    """Identical in everything: each comes first about half of the times."""
    home, away = np.array([0, 1]), np.array([1, 0])
    ones = np.ones((2000, 2), dtype=int)
    table = final_table(Scores(home, away, ones, ones), 2, np.random.default_rng(0))
    assert 0.45 < (table.positions[:, 0] == 1).mean() < 0.55


def test_since_2022_a_play_off_decides_the_title_and_the_last_safe_place() -> None:
    """Level on points for first place, or for the last safe one: one more match decides."""
    # 0 and 1 have 6 points and 0 won their match; 2 and 3 have 3 and 2 won theirs;
    # 4 and 5 have none. Three of the six go down.
    rows = [(0, 1, 1, 0), (0, 4, 1, 0), (1, 4, 1, 0), (1, 5, 1, 0), (2, 3, 1, 0), (3, 5, 1, 0)]
    scores = _scores(rows)
    assert _order(scores, 6, relegated=3)[:4] == [0, 1, 2, 3]

    underdogs = np.zeros((6, 6))
    underdogs[1, 0] = underdogs[3, 2] = 1.0  # they always win the extra match
    assert _order(scores, 6, relegated=3, play_off=underdogs)[:4] == [1, 0, 3, 2]


def test_a_play_off_only_moves_the_two_teams_involved() -> None:
    """Level teams in the middle of the table are separated by the tie-breaks as always."""
    rows = [(0, 1, 1, 0), (0, 2, 1, 0), (0, 3, 1, 0), (1, 2, 1, 0), (2, 3, 1, 0), (4, 3, 1, 0)]
    # 0: 9;  1, 2 and 4: 3;  3: 0.  Safe: four of five, and the last is alone.
    always = np.ones((5, 5))
    plain = _order(_scores(rows), 5, relegated=1)
    assert _order(_scores(rows), 5, relegated=1, play_off=always) == plain


def test_many_seasons_at_once_are_as_one_at_a_time() -> None:
    """The simulation ranks thousands of seasons together: no season may touch another."""
    rng = np.random.default_rng(3)
    teams = 5
    pairs = [(h, a) for h in range(teams) for a in range(teams) if h != a]
    home, away = (np.array(side) for side in zip(*pairs, strict=True))
    goals = rng.poisson(1.2, size=(2, 200, len(pairs)))
    together = final_table(Scores(home, away, goals[0], goals[1]), teams, rng)
    for season in range(200):
        one = Scores(home, away, goals[0][[season]], goals[1][[season]])
        alone = final_table(one, teams, rng)
        assert alone.points.tolist() == together.points[[season]].tolist()
        assert sorted(together.positions[season]) == [1, 2, 3, 4, 5]
