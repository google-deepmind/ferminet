# Copyright 2026 DeepMind Technologies Limited.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for ferminet.pbc.envelopes."""

import itertools

from absl.testing import absltest
from absl.testing import parameterized
from ferminet.pbc import envelopes
import jax
import jax.numpy as jnp
import numpy as np

# Columns are the primitive lattice vectors.
_LATTICES = {
    'cubic': 2.0 * np.eye(3),
    'fcc': np.asarray([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]]),
    'hexagonal': np.asarray(
        [[1.0, 0.5, 0.0], [0.0, np.sqrt(3) / 2, 0.0], [0.0, 0.0, 1.6]]
    ),
    'elongated': np.diag([4.0, 1.0, 1.0]),
    'hexagonal_2d': np.asarray([[1.0, 0.5], [0.0, np.sqrt(3) / 2]]),
}


class PbcEnvelopesTest(parameterized.TestCase):

  @parameterized.parameters(*_LATTICES)
  def test_kpoints_are_reciprocal_lattice_vectors(self, name):
    lattice = _LATTICES[name]
    kpoints = envelopes.make_kpoints(lattice, (4, 3), ndim=lattice.shape[0])
    # k.a_i must be a multiple of 2 pi for each primitive lattice vector a_i.
    ordinals = np.asarray(kpoints) @ lattice / (2 * np.pi)
    np.testing.assert_allclose(ordinals, np.round(ordinals), atol=1.0e-5)

  @parameterized.parameters(*_LATTICES)
  def test_kpoints_fill_lowest_shells(self, name):
    lattice = _LATTICES[name]
    ndim = lattice.shape[0]
    nspins = (4, 3)
    kpoints = envelopes.make_kpoints(lattice, nspins, ndim=ndim)
    # Reference: all reciprocal lattice vectors in a large block.
    ordinals = np.asarray(list(itertools.product(range(-8, 9), repeat=ndim)))
    norms = np.sort(
        np.linalg.norm(ordinals @ (2 * np.pi * np.linalg.inv(lattice)), axis=1)
    )
    expected = norms[norms <= norms[sum(nspins) - 1] * (1 + 1.0e-5)]
    np.testing.assert_allclose(
        np.linalg.norm(kpoints, axis=1), expected, rtol=1.0e-5, atol=1.0e-5
    )

  @parameterized.parameters(*_LATTICES)
  def test_envelope_is_periodic(self, name):
    lattice = _LATTICES[name]
    ndim = lattice.shape[0]
    kpoints = envelopes.make_kpoints(lattice, (4, 3), ndim=ndim)
    envelope = envelopes.make_multiwave_envelope(kpoints)
    params = envelope.init(natom=1, output_dims=[3], ndim=ndim)[0]
    key1, key2 = jax.random.split(jax.random.PRNGKey(0))
    params = {'sigma': jax.random.normal(key1, params['sigma'].shape)}
    ae = jax.random.uniform(key2, (5, 1, ndim))

    def apply(ae):
      return envelope.apply(ae=ae, r_ae=None, r_ee=None, **params)

    expected = apply(ae)
    for i in range(ndim):
      np.testing.assert_allclose(
          apply(ae + jnp.asarray(lattice[:, i])), expected, atol=1.0e-4
      )


if __name__ == '__main__':
  absltest.main()
