import numpy as np

def test_lindblad_evolution():
    from simulator import LindbladMasterEquation, DecoherenceModel

    # Simple qubit Hamiltonian: omega * sigma_z / 2
    omega = 1.0
    H = omega / 2 * np.array([[1, 0], [0, -1]], dtype=complex)

    # Amplitude damping with rate gamma
    gamma = 0.05
    L_ops = DecoherenceModel.amplitude_damping(n_qubits=1, gamma=gamma)

    # Initialize Lindblad master equation
    lme = LindbladMasterEquation(H, L_ops)

    # Initial state: |0><0|
    rho0 = np.array([[1, 0], [0, 0]], dtype=complex)

    # Evolve
    t_span = np.linspace(0, 20, 50)
    result = lme.evolve(rho0, t_span)

    # Check trace preservation
    for i, rho in enumerate(result):
        assert lme.trace_preservation_check(rho), f"Trace not preserved at t={t_span[i]:.2f}"

    # Check that probabilities decay (population in |1> decreases)
    p1_final = np.abs(result[-1][1, 0])**2 + np.abs(result[-1][1, 1])**2
    assert p1_final < 0.5, "Population in |1> should decay with amplitude damping"

    print("Lindblad evolution test passed successfully!")

def test_dephasing_model():
    from simulator import LindbladMasterEquation, DecoherenceModel

    # Pure dephasing
    gamma_phi = 0.1
    L_ops = DecoherenceModel.dephasing(n_qubits=1, gamma_phi=gamma_phi)

    # Hamiltonian
    H = np.zeros((2, 2), dtype=complex)

    lme = LindbladMasterEquation(H, L_ops)

    # Initial state: |+><+|
    rho0 = 0.5 * np.array([[1, 1], [1, 1]], dtype=complex)

    # Evolve
    t_span = np.linspace(0, 30, 50)
    result = lme.evolve(rho0, t_span)

    # Purity should decrease due to dephasing (mixed state)
    initial_purity = np.real(np.trace(rho0 @ rho0))
    final_purity = np.real(np.trace(result[-1] @ result[-1]))
    assert final_purity < initial_purity, "Dephasing should reduce purity (increase mixedness)"

    print("Dephasing model test passed successfully!")

if __name__ == "__main__":
    test_lindblad_evolution()
    test_dephasing_model()
