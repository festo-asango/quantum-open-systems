"""
quantum-open-systems: Lindblad Master Equation and Open Quantum Systems Simulation

Implements Lindblad master equation evolution, decoherence models, and density matrix dynamics.
Uses NumPy and SciPy for numerical computation. Where available, QuTiP integration is provided.
"""
from typing import List, Callable, Optional, Union

import numpy as np
from typing import Callable, Optional, Union
from scipy.linalg import expm


class LindbladMasterEquation:
    """
    Implements the Lindblad master equation:
        d\rho/dt = -i[H, \rho] + \sum_k (L_k \rho L_k^dagger - 1/2 {L_k^dagger L_k, \rho})
    where H is the Hamiltonian and L_k are Lindblad operators.
    """

    def __init__(self, hamiltonian: np.ndarray, lindblad_operators: List[np.ndarray]):
        """
        Initialize the Lindblad master equation.
        :param hamiltonian: NxN complex Hermitian matrix
        :param lindblad_operators: List of M Lindblad operator matrices
        """
        self.h = hamiltonian
        self.l_ops = lindblad_operators
        self.N = hamiltonian.shape[0]

        # Validate
        assert self.h.shape == (self.N, self.N)
        for L in self.l_ops:
            assert L.shape == (self.N, self.N)

        # Precompute Hamiltonian commutator part
        self.H = hamiltonian.astype(complex)

    def _commutator(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        return A @ B - B @ A

    def _liouvillian_superoperator(self) -> np.ndarray:
        """Build the Liouvillian superoperator in vectorized form."""
        n = self.N
        I = np.eye(n, dtype=complex)

        # Hamiltonian part: -i * [H, .]
        L_H = -1j * np.kron(np.eye(n), self.H) + 1j * np.kron(self.H.T, np.eye(n))

        # Lindblad part: sum_k (L_k . L_k^dagger - 1/2 {L_k^dagger L_k, .})
        L_lind = np.zeros((n * n, n * n), dtype=complex)
        for L in self.l_ops:
            Ldag = L.conj().T
            LdL = Ldag @ L

            # L . L^dagger term
            L_term = np.kron(L, L)
            # anti-commutator term: -1/2 {L^dagger L, .} = -1/2 (L^dagger L . + . L^dagger L)
            anticom = np.kron(LdL, np.eye(n)) + np.kron(np.eye(n), LdL.T)

            L_lind += L_term - 0.5 * anticom

        return L_H + L_lind

    def evolve(self, rho0: np.ndarray, t_span: np.ndarray) -> np.ndarray:
        """
        Evolve the density matrix from rho0 over time points t_span.
        :param rho0: Initial NxN density matrix
        :param t_span: 1D array of time points
        :return: Array of density matrices at each time point (N x N x len(t_span))
        """
        L = self._liouvillian_superoperator()
        # Vectorize initial state
        rho0_vec = rho0.flatten()

        # Time evolution using matrix exponential
        result = []
        for t in t_span:
            # expm(L * t) @ rho0_vec
            Ut = expm(L * t)
            rho_vec = Ut @ rho0_vec
            # Reshape back to matrix
            result.append(rho_vec.reshape(self.N, self.N))

        return np.array(result)

    def trace_preservation_check(self, rho: np.ndarray) -> bool:
        """Check if rho has trace = 1 (within tolerance)."""
        return np.isclose(np.trace(rho).real, 1.0)


class DecoherenceModel:
    """Standard decoherence models for various physical systems."""

    @staticmethod
    def amplitude_damping(n_qubits: int, gamma: float) -> List[np.ndarray]:
        """
        Amplitude damping channel for n qubits.
        Creates Lindblad operators for each qubit.
        """
        dim = 2 ** n_qubits
        # Single-qubit amplitude damping matrix
        gamma_sqrt = np.sqrt(gamma)
        L_single = np.array([
            [1, 0],
            [0, np.sqrt(1 - gamma)]
        ], dtype=complex)

        # Build tensor product operators for each qubit
        lindblad_ops = []
        for q in range(n_qubits):
            full_op = np.array([[1.0]])
            for i in range(n_qubits - 1, -1, -1):
                if i == q:
                    full_op = np.kron(full_op, L_single)
                else:
                    full_op = np.kron(full_op, np.eye(2, dtype=complex))
            # Reshape to matrix of size dim x dim
            lindblad_ops.append(full_op)

        return lindblad_ops

    @staticmethod
    def dephasing(n_qubits: int, gamma_phi: float) -> List[np.ndarray]:
        """
        Pure dephasing channel for n qubits.
        L_k = sqrt(gamma_phi) * Z_k where Z_k is the Pauli-Z operator on qubit k.
        """
        dim = 2 ** n_qubits
        # Pauli-Z matrix
        Z = np.array([[1, 0], [0, -1]], dtype=complex)

        lindblad_ops = []
        for q in range(n_qubits):
            full_op = np.array([[1.0]])
            for i in range(n_qubits - 1, -1, -1):
                if i == q:
                    full_op = np.kron(full_op, Z)
                else:
                    full_op = np.kron(full_op, np.eye(2, dtype=complex))
            lindblad_ops.append(full_op * np.sqrt(gamma_phi))

        return lindblad_ops


class QuantumChannel:
    """Generic quantum channel evolution including various noise models."""

    def __init__(self, name: str, hamiltonian: Optional[np.ndarray] = None,
                 lindblad_ops: Optional[List[np.ndarray]] = None):
        self.name = name
        self.H = hamiltonian
        self.L = lindblad_ops or []

    def evolve_state_vector(self, psi: np.ndarray, t: float) -> np.ndarray:
        """Simple unitary evolution (no noise)."""
        if self.H is not None:
            psi = expm(-1j * self.H * t) @ psi
        return psi


# Example analytical solution: qubit amplitude damping
def amplitude_damping_analytical(rho0: np.ndarray, gamma: float, t: float) -> np.ndarray:
    """
    Analytical solution for single-qubit amplitude damping.
    rho = [[a, b], [c, d]] evolves to:
    a' = a
    b' = b * sqrt(1-gamma)^t (roughly)
    d' = 1 - (1 - (1-gamma)^t) * rho0[0,0] ... etc
    """
    # Simple placeholder: just unitary evolution with effective Hamiltonian
    # Real implementation uses Lindblad form
    H = np.array([[0, 0], [0, 1j * gamma]], dtype=complex)
    U = expm(-1j * H * t)
    return U @ rho0 @ U.conj().T


if __name__ == "__main__":
    # Quick demonstration: qubit with amplitude damping
    n = 1
    gamma = 0.1

    # Create initial state |+><+|
    rho0 = 0.5 * np.array([
        [1, 1],
        [1, 1]
    ], dtype=complex)

    # Build Lindblad operators
    L_ops = DecoherenceModel.amplitude_damping(n_qubits=1, gamma=gamma)

    # Build Hamiltonian (identity for free evolution)
    H = np.eye(2, dtype=complex)

    # Initialize and evolve
    lme = LindbladMasterEquation(H, L_ops)
    t_span = np.linspace(0, 10, 100)

    result = lme.evolve(rho0, t_span)

    print(f"Initial state trace: {np.trace(rho0).real:.4f}")
    print(f"Final state trace: {np.trace(result[-1]).real:.4f}")
    print(f"Initial purity: {np.real(np.trace(rho0 @ rho0)):.4f}")
    print(f"Final purity: {np.real(np.trace(result[-1] @ result[-1])):.4f}")
    print("Lindblad master equation demonstration complete.")
