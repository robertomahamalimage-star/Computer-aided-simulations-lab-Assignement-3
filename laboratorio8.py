"""Laboratorio 8. Processo di Galton–Watson in un ambiente di periodo 2.

La popolazione osservata ogni due generazioni è un processo di Galton–Watson
con media mu_pari * mu_dispari = a * b * alpha**2. Il processo è supercritico
quando la media geometrica delle due medie supera 1. Per alpha = 1 e i valori
di a e b della traccia, la media aritmetica vale 13/12 e il processo è critico.
"""

import argparse
import math

import numpy as np


ALPHA_LAB = (0.85, 0.95, 1.0, 1.05, 1.15)
TOLLERANZA_ORIZZONTE = 0.0005


def simula_estinzione(mu_pari, mu_dispari, generazioni, repliche, rng):
    """Stima la probabilità di estinzione entro la generazione indicata."""
    popolazioni = np.ones(repliche, dtype=np.int64)  # Z_0 = 1 in ogni replica
    for n in range(generazioni):
        mu = mu_pari if n % 2 == 0 else mu_dispari
        # La somma dei figli di z genitori indipendenti è Poisson(z * mu).
        figli = rng.poisson(popolazioni * mu)
        popolazioni = figli[figli > 0]  # Lo zero è assorbente.
        if popolazioni.size == 0:
            break
    return (repliche - popolazioni.size) / repliche


def riferimento_teorico(mu_pari, mu_dispari):
    """Restituisce un orizzonte pari N, q_N = P(Z_N = 0) e il suo limite q."""

    def sopravvivenza_periodo(p):
        # Se ogni figlio prosegue con probabilità p, il numero di figli
        # che proseguono è Poisson(mu * p). Si risale dai nipoti ai genitori.
        p_dispari = -math.expm1(-mu_dispari * p)
        return -math.expm1(-mu_pari * p_dispari)

    p_infinito = 0.0
    if mu_pari * mu_dispari > 1:
        # Nel regime supercritico la sopravvivenza è il punto fisso positivo.
        minimo, massimo = 0.0, 1.0
        for _ in range(60):
            medio = (minimo + massimo) / 2
            if sopravvivenza_periodo(medio) > medio:
                minimo = medio
            else:
                massimo = medio
        p_infinito = (minimo + massimo) / 2

    # Da un individuo vivo al tempo zero, ogni iterazione aggiunge un periodo.
    n = 2
    p_n = sopravvivenza_periodo(1.0)
    while p_n - p_infinito > TOLLERANZA_ORIZZONTE:
        p_n = sopravvivenza_periodo(p_n)
        n += 2
    return n, 1 - p_n, 1 - p_infinito


def main():
    parser = argparse.ArgumentParser(description="Laboratorio 8. Simulazione di Galton–Watson.")
    parser.add_argument(
        "--alpha", type=float, nargs="+", default=ALPHA_LAB,
        help="valori di alpha da simulare (predefiniti i cinque della traccia)",
    )
    parser.add_argument("--a", type=float, default=3 / 2, help="fattore delle generazioni pari")
    parser.add_argument("--b", type=float, default=2 / 3, help="fattore delle generazioni dispari")
    parser.add_argument("--repliche", type=int, default=100_000, help="numero di traiettorie per alpha")
    parser.add_argument("--seed", type=int, default=8, help="seme del generatore casuale")
    args = parser.parse_args()
    if not all(math.isfinite(x) and x > 0 for x in (args.a, args.b, *args.alpha)):
        parser.error("a, b e alpha devono essere positivi e finiti")
    if args.repliche < 1 or args.seed < 0:
        parser.error("occorrono almeno una replica e un seme non negativo")

    rng = np.random.default_rng(args.seed)
    print(f"{args.repliche} repliche per alpha, seme {args.seed}.")
    print(f"N è scelto in modo che q - q_N sia al massimo {TOLLERANZA_ORIZZONTE}.")
    print("Il processo è supercritico quando la media geometrica supera 1.")
    print(
        f"{'alpha':>7} {'geometrica':>11} {'aritmetica':>11} {'N':>6}"
        f" {'q_N simulata':>13} {'q_N esatta':>12} {'q teorica':>11}"
    )
    for alpha in args.alpha:
        mu_pari, mu_dispari = args.a * alpha, args.b * alpha
        n, q_n, q = riferimento_teorico(mu_pari, mu_dispari)
        stima = simula_estinzione(mu_pari, mu_dispari, n, args.repliche, rng)
        geometrica = math.sqrt(mu_pari * mu_dispari)
        aritmetica = (mu_pari + mu_dispari) / 2
        print(
            f"{alpha:7g} {geometrica:11.5f} {aritmetica:11.5f} {n:6d}"
            f" {stima:13.5f} {q_n:12.5f} {q:11.5f}"
        )


if __name__ == "__main__":
    main()
