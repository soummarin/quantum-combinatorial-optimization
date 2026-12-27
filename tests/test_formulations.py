import numpy as np
import pytest

from qopti.classical import solve_classical
from qopti.formulations import IsingModel, Qubo, bits_to_index, index_to_bits
from qopti.formulations.penalties import calibrate_penalty, check_penalty, feasibility_mask


@pytest.fixture
def random_qubo():
    return Qubo(np.random.default_rng(0).normal(size=(7, 7)), offset=1.5)


def all_bits(n):
    return index_to_bits(np.arange(2**n), n)


def test_bit_order_is_little_endian():
    assert index_to_bits(6, 4).tolist() == [0, 1, 1, 0]
    assert bits_to_index([0, 1, 1, 0]) == 6


def test_enumeration_matches_direct_energies(random_qubo):
    bits = all_bits(7)
    direct = [random_qubo.energy(b) for b in bits]
    np.testing.assert_allclose(random_qubo.all_energies(), direct)
    np.testing.assert_allclose(random_qubo.energies(bits), direct)


def test_lower_triangle_is_folded_not_dropped():
    assert Qubo(np.array([[0.0, 1.0], [2.0, 0.0]])).energy(np.array([1, 1])) == 3.0


def test_qubo_rejects_bad_input():
    with pytest.raises(ValueError):
        Qubo(np.zeros((2, 3)))
    with pytest.raises(ValueError):
        Qubo(np.array([[np.nan]]))
    with pytest.raises(ValueError):
        Qubo(np.zeros((30, 30))).all_energies()


def test_ising_equals_qubo_on_every_state(random_qubo):
    ising = IsingModel.from_qubo(random_qubo)
    for bits in all_bits(7):
        assert ising.energy(1 - 2 * bits.astype(int)) == pytest.approx(random_qubo.energy(bits))


def test_qubo_ising_round_trip(random_qubo):
    back = IsingModel.from_qubo(random_qubo).to_qubo()
    np.testing.assert_allclose(back.matrix, random_qubo.matrix, atol=1e-12)
    assert back.offset == pytest.approx(random_qubo.offset)


def test_pauli_operator_has_qubo_energies_on_its_diagonal(random_qubo):
    operator = IsingModel.from_qubo(random_qubo).to_pauli_op()
    np.testing.assert_allclose(np.diag(operator.to_matrix()).real, random_qubo.all_energies())


def test_energy_of_feasible_encodings_is_the_encoded_objective(small_problem):
    qubo = small_problem.to_qubo()
    for state in small_problem.iter_states():
        solution = small_problem.state_solution(state)
        if not small_problem.is_feasible(solution):
            continue
        try:
            bits = small_problem.encode(solution)
        except ValueError:  # job-shop schedules longer than the encoded horizon
            assert small_problem.objective(solution) > small_problem.horizon
            continue
        assert qubo.energy(bits) == pytest.approx(small_problem.encoded_objective(solution))
        decoded = small_problem.evaluate_bits(bits)
        assert decoded.feasible
        assert decoded.objective == pytest.approx(small_problem.objective(solution))


def test_every_infeasible_bitstring_costs_at_least_one_penalty(small_problem):
    mask = feasibility_mask(small_problem)
    if mask.all():
        assert small_problem.kind == "maxcut"
        return
    energies = small_problem.to_qubo().all_energies()
    assert energies[~mask].min() >= small_problem.default_penalty() - 1e-9


def test_all_qubo_ground_states_decode_to_the_exact_optimum(small_problem):
    energies = small_problem.to_qubo().all_energies()
    optimum = solve_classical(small_problem, "enumeration").objective
    ground = np.flatnonzero(np.isclose(energies, energies.min(), atol=1e-9))
    for index in ground:
        candidate = small_problem.evaluate_bits(index_to_bits(index, small_problem.num_qubits))
        assert candidate.feasible, candidate.violations
        assert candidate.objective == pytest.approx(optimum)


def test_too_small_a_penalty_is_detected():
    from qopti.problems import random_tsp

    problem = random_tsp(4, seed=0)
    assert not check_penalty(problem, 0.05).ground_state_feasible
    calibrated = calibrate_penalty(problem)
    assert calibrated.ground_state_optimal and calibrated.factor < 1
    assert not check_penalty(problem, calibrated.factor - 0.02).ground_state_optimal
