from copy import deepcopy

import jax.numpy as jnp
import numpy as np
import pytest

from validation.benchmark_mace_kernels import benchmark_kernel, compare_reports, array_digest


def test_benchmark_kernel_synchronizes_and_compiles():
    result, value = benchmark_kernel(lambda x: jnp.sum(x*x), (jnp.ones(3),), 1, 2)
    assert float(value) == 3.
    assert len(result['samples_s']) == 2
    assert result['compile_s'] >= 0 and result['median_s'] >= 0
    assert result['dtype'] == str(value.dtype)


def reports():
    reference = dict(model_id='model', source='mp', variant='small-0b2',
                     positions_sha256='p', box_sha256='b', species_sha256='z',
                     neighbor_sha256='n', neighbor_shape=[2, 4], versions={},
                     backend='cpu', dtype='float64', capacity_multiplier=1.25,
                     dr_threshold=.5, device_kind=['CPU'], mode='legacy', energy_eV=1.,
                     forces_eV_per_A=[[1., -2., 0.]],
                     kernels={k: dict(dtype='float64', median_s=2.) for k in ('energy', 'force')})
    candidate = deepcopy(reference)
    candidate['mode'] = 'energy-only'
    candidate['kernels']['force']['median_s'] = 1.
    return reference, candidate


def compare(a, b):
    return compare_reports(a, b, energy_atol=1e-8, force_atol=1e-8, force_rtol=1e-10)


def test_comparison_reports_speed_and_checks_hashes():
    a, b = reports()
    result = compare(a, b)
    assert result['energy_abs_error_eV'] == 0 and result['force_max_abs_error_eV_per_A'] == 0
    assert result['median_speedup']['force'] == 2.
    assert array_digest(np.ones(3, np.float64)) != array_digest(np.ones(3, np.float32))


@pytest.mark.parametrize('field,value', [('neighbor_sha256','other'), ('model_id','other'),
                                         ('energy_eV', 1.1), ('forces_eV_per_A', [[1.,-2.,.001]])])
def test_comparison_rejects_inconsistent_inputs_or_outputs(field, value):
    a, b = reports()
    b[field] = value
    with pytest.raises((ValueError, AssertionError)):
        compare(a, b)


def test_graph_statistics_preserves_directed_edges_and_padding():
    from validation.benchmark_mace_kernels import graph_statistics
    dense = graph_statistics(np.array([[1, 2, 3], [0, 3, 3], [0, 3, 3]]), 3, 'dense')
    sparse = graph_statistics(np.array([[2, 0, 1, 0, 3], [0, 2, 0, 1, 3]]), 3, 'sparse')
    assert dense['directed_edges_sha256'] == sparse['directed_edges_sha256']
    assert dense['valid_edges'] == sparse['valid_edges'] == 4
    assert dense['padding_slots'] == 5 and sparse['padding_slots'] == 1
    assert dense['max_degree'] == sparse['max_degree'] == 2


def test_sparse_comparison_requires_same_edges():
    a, b = reports()
    b['mode'] = 'sparse'
    a['graph'] = {'directed_edges_sha256': 'same', 'model_edges_sha256': 'same', 'model_shifts_sha256': 'same'}
    b['graph'] = deepcopy(a['graph'])
    a['feature_dtypes'] = b['feature_dtypes'] = {'positions': 'float64'}
    b['neighbor_shape'] = [2, 3]
    b['neighbor_sha256'] = 'different'
    assert compare(a, b)['force_max_abs_error_eV_per_A'] == 0
    b['graph']['directed_edges_sha256'] = 'lost edge'
    with pytest.raises(ValueError, match='edge multiset'):
        compare(a, b)


@pytest.mark.parametrize('idx', [np.array([[0, 2], [0, 2]]), np.array([[3, 2], [0, 2]]), np.array([[-1, 2], [0, 2]])])
def test_graph_statistics_rejects_invalid_edges(idx):
    from validation.benchmark_mace_kernels import graph_statistics
    with pytest.raises(ValueError):
        graph_statistics(idx, 2, 'dense')


@pytest.mark.parametrize('field', ['model_edges_sha256', 'model_shifts_sha256'])
def test_sparse_comparison_rejects_model_graph_changes(field):
    a, b = reports()
    b['mode'] = 'sparse'
    a['graph'] = {'directed_edges_sha256': 'same', 'model_edges_sha256': 'edges', 'model_shifts_sha256': 'shifts'}
    b['graph'] = deepcopy(a['graph'])
    a['feature_dtypes'] = b['feature_dtypes'] = {'positions': 'float64'}
    b['graph'][field] = 'different'
    with pytest.raises(ValueError, match='Model graph mismatch'):
        compare(a, b)
