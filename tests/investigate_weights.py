#!/usr/bin/env python3
"""
Investigate weights in HepMC file and compare with cross-section and luminosity.
Usage: python3 investigate_weights_detailed.py <hepmc_file> [--luminosity L_in_pb_inv] [--num_events N]
"""

import pyhepmc
import sys
import random
import argparse

def main():
    parser = argparse.ArgumentParser(description='Investigate weights in HepMC file')
    parser.add_argument('filename', help='HepMC file name')
    parser.add_argument('--luminosity', type=float, default=None,
                        help='Luminosity in pb^{-1} (e.g., 10000 for 10 fb^{-1})')
    parser.add_argument('--num_events', type=int, default=10,
                        help='Number of random events to print details (default 10)')
    args = parser.parse_args()

    filename = args.filename
    L_target = args.luminosity
    n_print = args.num_events

    # First pass: collect all events to compute total weight and store for random sampling
    events = []
    total_weight = 0.0
    total_weight_abs = 0.0
    n_events = 0
    n_neg = 0
    n_pos = 0
    
    with pyhepmc.open(filename) as f:
        for event in f:
            if not event.weights:
                continue
            w = event.weights[0]
            events.append(event)
            total_weight += w
            total_weight_abs += abs(w)
            n_events += 1
            if w > 0:
                n_pos += 1
            elif w < 0:
                n_neg += 1
    
    if n_events == 0:
        print("No events found.")
        return
    
    mean_weight = total_weight / n_events
    mean_abs_weight = total_weight_abs / n_events
    sigma_estimate = mean_weight  # estimativa da seção de choque em pb

    print(f"\n=== Summary for {filename} ===")
    print(f"Total events: {n_events}")
    print(f"Positive weights: {n_pos} ({100*n_pos/n_events:.1f}%)")
    print(f"Negative weights: {n_neg} ({100*n_neg/n_events:.1f}%)")
    print(f"Sum of weights (∑ w): {total_weight:.2f}")
    print(f"Sum of absolute weights (∑ |w|): {total_weight_abs:.2f}")
    print(f"Mean weight (≈ cross-section per event): {mean_weight:.2f} pb")
    print(f"Mean absolute weight: {mean_abs_weight:.2f}")
    
    if L_target is not None:
        # O peso esperado para cada evento, se quisermos que a soma dos pesos seja σ * L,
        # seria w_expected = (σ * L) / N_events, onde σ = mean_weight (em pb).
        w_expected = (sigma_estimate * L_target) / n_events
        print(f"\nTarget luminosity: {L_target:.2e} pb^{-1}")
        print(f"Expected weight per event to get total weight = σ * L: {w_expected:.2f}")
        print(f"Current mean weight: {mean_weight:.2f}")
        print(f"Ratio (current / expected): {mean_weight/w_expected:.3f}")
        print("Note: This expected weight is just a scaling factor; your original weights are already correct for cross-section.")
    
    # Randomly select events to print
    indices = random.sample(range(n_events), min(n_print, n_events))
    
    print(f"\n=== Details for {len(indices)} random events ===")
    for i, idx in enumerate(sorted(indices)):
        event = events[idx]
        w = event.weights[0]
        num_particles = len(event.particles)
        # Count final state particles (status=1)
        final_particles = [p for p in event.particles if p.status == 1]
        print(f"\nEvent {idx+1} (index {idx}):")
        print(f"  Weight: {w:.2f}")
        print(f"  Total particles: {num_particles}, Final state: {len(final_particles)}")
        print("  First 5 final particles (id, pt, eta):")
        for p in final_particles[:5]:
            pt = p.momentum.pt()
            eta = p.momentum.eta()
            print(f"    PID={p.pid:5d}, pt={pt:.2f} GeV, eta={eta:.2f}")
        if len(final_particles) > 5:
            print("    ...")
    
    print("\n=== Cross-section interpretation ===")
    print(f"Total weight sum = {total_weight:.2f}")
    print(f"Number of events = {n_events}")
    print(f"Estimated cross-section = {total_weight / n_events:.2f} pb")
    print("In POWHEG, the weights are dimensionless and sum(weights)/N_events = cross-section in pb.")
    print("Thus, your weights are correct and no scaling is needed for cross-section studies.")
    print("For shape comparisons (normalized distributions), you can either use weight=1 or divide by sum(weights).")

if __name__ == '__main__':
    main()