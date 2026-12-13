from ablation import OPERATORS, load_data, parse, standardize


def test_constants_keep_their_name_in_the_second_view():
    view = standardize(parse("exp(-theta**2/2)/sqrt(2*pi)"), OPERATORS)
    assert "pi" in view and "theta" not in view and "s_1" in view


def test_identical_equations_are_merged():
    pairs, _ = load_data("FeynmanEquations.csv")
    first_views = [tuple(row) for row in pairs[:, 0].tolist()]
    assert len(first_views) == len(set(first_views))
