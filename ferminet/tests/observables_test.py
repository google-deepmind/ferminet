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

"""Tests for ferminet.observables."""

from unittest import mock

from absl.testing import absltest
from ferminet import base_config
from ferminet import density
from ferminet import networks
from ferminet import observables
from ferminet.utils import system
import jax
import jax.numpy as jnp
import kfac_jax
import numpy as np
import pyscf


class DensityMatrixTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    # disable use of temp directory in pyscf.
    pyscf.lib.param.TMPDIR = None

  def test_burn_in_continues_chain(self):
    cfg = base_config.default()
    cfg.system.molecule = [system.Atom('He', (0, 0, 0))]
    cfg.system.electrons = (1, 1)
    cfg.observables.density_basis = 'sto-3g'

    ndevices = jax.local_device_count()
    batch_size = 4
    pos = jnp.zeros((ndevices, batch_size, 6))
    data = networks.FermiNetData(
        positions=pos,
        spins=jnp.ones((ndevices, batch_size, 2)),
        atoms=jnp.zeros((ndevices, batch_size, 1, 3)),
        charges=2 * jnp.ones((ndevices, batch_size, 1)),
    )

    def make_step(**kwargs):
      del kwargs

      def step(params, data, mcmc_key, mcmc_width):
        """Moves each walker by exactly 1 and accepts every move."""
        del params, mcmc_key, mcmc_width
        new_data = networks.FermiNetData(
            positions=data.positions + 1,
            spins=data.spins,
            atoms=data.atoms,
            charges=data.charges,
        )
        probs = jnp.ones(data.positions.shape[:-1])
        return new_data, probs, jnp.ones(ndevices)

      return step

    with mock.patch.object(density, 'make_rprime_mcmc_step', make_step):
      state, update, _ = observables.make_density_matrix(
          signed_network=lambda *args: (jnp.ones(()), jnp.zeros(())),
          pos=pos,
          cfg=cfg,
      )
      initial_width = np.asarray(state.move_width)
      key = kfac_jax.utils.make_different_rng_key_on_all_devices(
          jax.random.PRNGKey(0)
      )
      state = update(key, {}, data, state)
      # 1000 burn-in iterations, which are all part of the same chain.
      np.testing.assert_allclose(state.positions, 1000)
      # All moves were accepted, so the move width must have increased.
      np.testing.assert_array_less(initial_width, state.move_width)
      # There is no burn-in after the first update.
      state = update(key, {}, data, state)
      np.testing.assert_allclose(state.positions, 1001)


if __name__ == '__main__':
  absltest.main()
