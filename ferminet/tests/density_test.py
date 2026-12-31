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

"""Tests for ferminet.density."""

from absl.testing import absltest
from absl.testing import parameterized
from ferminet import density
from ferminet.utils import scf
from ferminet.utils import system
import jax
import jax.numpy as jnp
import numpy as np
import pyscf


class DensityTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    # disable use of temp directory in pyscf.
    pyscf.lib.param.TMPDIR = None

  @parameterized.parameters(
      {'symbol': 'H', 'nspins': (1, 0)},
      {'symbol': 'He', 'nspins': (1, 1)},
  )
  def test_hartree_fock_occupation(self, symbol, nspins):
    scf_approx = scf.Scf(
        molecule=[system.Atom(symbol, (0, 0, 0))],
        nelectrons=nspins,
        basis='6-31g',
        restricted=False,
    )
    scf_approx.run()
    norb = scf_approx.mo_coeff.shape[-1]

    def batch_network(params, pos, spins, atoms, charges):
      """Hartree-Fock wavefunction, the product of the occupied orbitals."""
      del params, spins, atoms, charges
      mos = scf_approx.eval_mos(pos.reshape(-1, 3))
      psi = jnp.ones(pos.shape[0])
      for i, (mo, nspin) in enumerate(zip(mos, nspins)):
        if nspin:
          psi *= mo[:, 0].reshape(pos.shape[0], -1)[:, i]
      return jnp.sign(psi), jnp.log(jnp.abs(psi))

    key1, key2 = jax.random.split(jax.random.PRNGKey(0))
    batch_size = 16
    pos = jax.random.normal(key1, (batch_size, 3 * sum(nspins)))
    rprime = jax.random.normal(key2, (batch_size, 3))
    rho = density.get_rho(
        batch_network,
        params={},
        dim=3,
        pos=pos,
        spins=None,
        charges=None,
        nspins=nspins,
        batch_atoms=None,
        rj_pos=rprime,
        probs=density.calc_hf_prob(rprime, scf_approx, nspins),
        scf_approx=scf_approx,
    )

    # One matrix per occupied spin channel, in the basis of its own orbitals.
    self.assertEqual(rho.shape, (np.count_nonzero(nspins), norb, norb))
    # The lowest orbital of each channel has exactly one electron. For the
    # Hartree-Fock wavefunction this holds for each sample, without noise.
    np.testing.assert_allclose(rho[:, 0, 0], 1.0, rtol=1.0e-4)


if __name__ == '__main__':
  absltest.main()
