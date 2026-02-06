#!/usr/bin/env python3
"""
Runtime KD-Tree testing for video fingerprinting.
Uses the SAME feature extraction pipeline as training.
Provides inspection and testing capabilities.
"""

import os
import sys
import pickle
import argparse
import numpy as np
import subprocess
from datetime import datetime

# Configuration
OUTPUT_FOLDER = "output"
KD_TREE_FILE = os.path.join(OUTPUT_FOLDER, "kdtree.pkl")
NORMALIZATION_STATS_FILE = os.path.join(OUTPUT_FOLDER, "normalization_stats.pkl")
RUNTIME_RESULTS_FILE = os.path.join(OUTPUT_FOLDER, "runtime_test_results.tsv")

# ------------------- FEATURE EXTRACTION (MUST MATCH TRAINING) -------------------
def extract_raw_packet_sizes(pcap_file):
    """Extract raw packet sizes from PCAP"""
    if not os.path.exists(pcap_file):
        raise FileNotFoundError(f"PCAP not found: {pcap_file}")
    
    cmd = [
        "tshark",
        "-r", pcap_file,
        "-Y", "tcp.port == 443",
        "-T", "fields",
        "-e", "frame.len"
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    sizes = [int(line.strip()) for line in result.stdout.splitlines() if line.strip().isdigit()]
    
    return sizes

def compute_delta_fingerprint(sizes, norm_stats, feature_dim=150):
    """
    Compute delta fingerprint with GLOBAL normalization
    CRITICAL: This MUST match the training process exactly!
    """
    if len(sizes) < 10:
        raise ValueError(f"Not enough packets: {len(sizes)} (need at least 10)")
    
    sizes_arr = np.array(sizes, dtype=float)
    
    # Step 1: Global normalization (use training stats)
    global_min = norm_stats['global_min']
    global_max = norm_stats['global_max']
    
    if global_max > global_min:
        x_prime = (sizes_arr - global_min) / (global_max - global_min)
    else:
        raise ValueError("Invalid normalization stats: min == max")
    
    # Step 2: Compute deltas
    delta_x = np.diff(x_prime)
    
    # Step 3: Limit to feature_dim
    delta_limited = delta_x[:feature_dim]
    
    # Step 4: Pad if necessary
    if len(delta_limited) < feature_dim:
        delta_limited = np.pad(delta_limited, (0, feature_dim - len(delta_limited)), mode='constant')
    
    return delta_limited

# ------------------- KD-TREE LOADING -------------------
def load_normalization_stats():
    """Load normalization stats from training"""
    if not os.path.exists(NORMALIZATION_STATS_FILE):
        raise FileNotFoundError(
            f"Normalization stats not found: {NORMALIZATION_STATS_FILE}\n"
            "Train first: python main.py v1,60 v2,60 --train --interface eth0"
        )
    
    with open(NORMALIZATION_STATS_FILE, 'rb') as f:
        return pickle.load(f)

def load_kdtree():
    """Load trained KD-Tree with validation"""
    if not os.path.exists(KD_TREE_FILE):
        raise FileNotFoundError(
            f"KD-Tree not found: {KD_TREE_FILE}\n"
            "Train first: python main.py v1,60 v2,60 --train --interface eth0"
        )
    
    with open(KD_TREE_FILE, 'rb') as f:
        data = pickle.load(f)
    
    # Validate required fields
    required_keys = ['kdtree', 'labels', 'features', 'norm_stats', 'threshold']
    for key in required_keys:
        if key not in data:
            raise ValueError(f"Invalid KD-Tree file: missing '{key}'")
    
    return (
        data['kdtree'],
        data['labels'],
        data['features'],
        data['norm_stats'],
        data['threshold']
    )

def query_kdtree(query_vector, kdtree, labels_arr, k=5):
    """Query KD-Tree for nearest neighbors"""
    query_vector = query_vector.reshape(1, -1)
    
    # Ensure k doesn't exceed dataset size
    k = min(k, len(labels_arr))
    
    distances, indices = kdtree.query(query_vector, k=k)
    
    neighbors = labels_arr[indices[0]]
    dists = distances[0]
    
    return neighbors, dists

# ------------------- INSPECTION -------------------
def inspect_kdtree():
    """Inspect KD-Tree contents and run self-matching tests"""
    print("=" * 80)
    print("KD-TREE INSPECTION & SELF-MATCHING TEST")
    print("=" * 80)
    
    try:
        kdtree, labels_arr, features, norm_stats, threshold = load_kdtree()
    except Exception as e:
        print(f"✗ ERROR: {e}")
        return
    
    print(f"\n[INFO] KD-Tree Metadata:")
    print(f"  Total samples:      {len(labels_arr)}")
    print(f"  Feature dimensions: {features.shape[1]}")
    print(f"  Video labels:       {list(labels_arr)}")
    print(f"  Match threshold:    {threshold:.4f}")
    print(f"  Created:            {norm_stats.get('created_at', 'Unknown')}")
    
    # Show aggregation metadata
    if 'aggregated_data' in data and data['aggregated_data']:
        print(f"\n[INFO] Aggregation Metadata:")
        for label, agg_data in data['aggregated_data'].items():
            n_sessions = agg_data.get('n_sessions', 1)
            std_mean = np.mean(agg_data['std']) if 'std' in agg_data else 0
        print(f"  {label:10s} | Sessions: {n_sessions} | Avg Std: {std_mean:.4f}")
    
    print(f"\n[INFO] Normalization Stats:")
    print(f"  Global range:       [{norm_stats['global_min']:.1f}, {norm_stats['global_max']:.1f}]")
    print(f"  Trained on:         {norm_stats['num_packets']} packets from {norm_stats['num_videos']} videos")
    print(f"  Feature dimension:  {norm_stats['feature_dim']}")
    
    
    
    # Show fingerprints for each video
    print("\n" + "=" * 80)
    print("VIDEO FINGERPRINTS")
    print("=" * 80)
    for i, label in enumerate(labels_arr):
        fp = features[i]
        # Show first 10 features
        fp_str = ", ".join([f"{v:.4f}" for v in fp[:10]])
        non_zero = np.count_nonzero(fp)
        mean_val = np.mean(fp[fp != 0]) if non_zero > 0 else 0
        print(f"{label:10s} | Non-zero: {non_zero:3d}/{features.shape[1]:3d} | Mean: {mean_val:7.4f} | [{fp_str}...]")
    
    # Test self-matching
    print("\n" + "=" * 80)
    print("SELF-MATCHING TEST (Training Data Verification)")
    print("=" * 80)
    print("(Each training video should match itself with distance ≈ 0)\n")
    
    all_passed = True
    self_distances = []
    
    for i, label in enumerate(labels_arr):
        query_vector = features[i]
        neighbors, dists = query_kdtree(query_vector, kdtree, labels_arr, k=min(3, len(labels_arr)))
        
        # Check if self-match
        self_match = neighbors[0] == label and dists[0] < 0.01
        match_status = "✓ PASS" if self_match else "✗ FAIL"
        
        if not self_match:
            all_passed = False
        
        self_distances.append(dists[0])
        
        print(f"{label:10s} -> {neighbors[0]:10s} (dist={dists[0]:.6f}) {match_status}")
        if len(neighbors) > 1:
            print(f"             2nd: {neighbors[1]:10s} (dist={dists[1]:.6f})")
        if len(neighbors) > 2:
            print(f"             3rd: {neighbors[2]:10s} (dist={dists[2]:.6f})")
    
    # Statistics
    print("\n" + "=" * 80)
    print("SELF-MATCHING STATISTICS")
    print("=" * 80)
    self_distances = np.array(self_distances)
    print(f"Mean self-distance:   {np.mean(self_distances):.6f}")
    print(f"Median self-distance: {np.median(self_distances):.6f}")
    print(f"Max self-distance:    {np.max(self_distances):.6f}")
    print(f"Min self-distance:    {np.min(self_distances):.6f}")
    
    print("\n" + "=" * 80)
    print("INTERPRETATION:")
    print("=" * 80)
    if all_passed:
        print("✅ All videos self-match correctly (distance ≈ 0)")
        print("   KD-Tree is working properly!")
        print(f"   Threshold: {threshold:.4f} (should be much larger than max self-distance)")
        print("\n   NOTE: Distance = 0 for training data is EXPECTED.")
        print("   New captures of same videos will have distance 0.5-3.0")
    else:
        print("⚠️  Some videos don't self-match")
        print("   Possible issues:")
        print("   - Feature extraction inconsistency")
        print("   - Normalization stats mismatch")
        print("   - Corrupted training data")
    print("=" * 80 + "\n")

# ------------------- TESTING -------------------
def test_unknown_pcap(pcap_file, label=None, k=5, save_results=True):
    """Test unknown PCAP file against trained KD-Tree"""
    print("\n" + "=" * 80)
    print("TESTING VIDEO CAPTURE")
    print("=" * 80)
    print(f"PCAP file: {pcap_file}")
    if label:
        print(f"User label: {label}")
    print()
    
    # Load KD-Tree and normalization stats
    try:
        kdtree, labels_arr, features, norm_stats, threshold = load_kdtree()
        print(f"✓ Loaded KD-Tree")
        print(f"  Training videos:    {list(labels_arr)}")
        print(f"  Match threshold:    {threshold:.4f}")
        print(f"  Size range:         [{norm_stats['global_min']:.1f}, {norm_stats['global_max']:.1f}]")
    except Exception as e:
        print(f"✗ ERROR: {e}")
        return
    
    # Determine if this is a training PCAP (self-matching)
    pcap_basename = os.path.basename(pcap_file).replace('.pcap', '')
    is_training_data = pcap_basename in labels_arr
    
    if is_training_data:
        print(f"\n⚠️  WARNING: Testing with TRAINING data ({pcap_basename})")
        print(f"   Distance will be 0 (perfect match)")
        print(f"   For realistic testing, use NEW captures (test_1, test_2, etc.)")
    
    # Extract features using SAME pipeline as training
    print(f"\n[+] Extracting features from PCAP...")
    try:
        sizes = extract_raw_packet_sizes(pcap_file)
        print(f"✓ Extracted {len(sizes)} packets")
        
        if len(sizes) < 10:
            print(f"✗ ERROR: Not enough packets ({len(sizes)}). Need at least 10.")
            return
        
        query_vector = compute_delta_fingerprint(sizes, norm_stats)
        print(f"✓ Computed fingerprint ({len(query_vector)} features)")
        print(f"  Sample: [{', '.join([f'{v:.4f}' for v in query_vector[:5]])}...]")
    except Exception as e:
        print(f"✗ Feature extraction failed: {e}")
        return
    
    # Validate dimensions
    if len(query_vector) != features.shape[1]:
        print(f"\n✗ DIMENSION MISMATCH!")
        print(f"   Query: {len(query_vector)}, Training: {features.shape[1]}")
        print(f"   This means train/test feature extraction differs.")
        return
    
    # Query KD-Tree
    print(f"\n[+] Querying KD-Tree for top {k} matches...")
    try:
        neighbors, distances = query_kdtree(query_vector, kdtree, labels_arr, k=k)
    except Exception as e:
        print(f"✗ KD-Tree query failed: {e}")
        return
    
    # Display results
    print("\n" + "=" * 80)
    print(f"TOP {k} MATCHES")
    print("=" * 80)
    
    best_match = neighbors[0]
    best_dist = distances[0]
    
    for i, (match_label, dist) in enumerate(zip(neighbors, distances), 1):
        # Confidence score (inverse of distance, normalized)
        if distances[-1] > 0:
            confidence = max(0, 100 * (1 - dist / (distances[-1] + 1e-6)))
        else:
            confidence = 100 if dist == 0 else 0
        
        match_indicator = "👉" if i == 1 else "  "
        print(f"{match_indicator} {i}. {match_label:15s} | Distance: {dist:8.4f} | Confidence: {confidence:5.1f}%")
    
    # Interpretation
    print("\n" + "=" * 80)
    print("INTERPRETATION:")
    print("=" * 80)
    
    # Determine ground truth
    ground_truth = label if label and label in labels_arr else "UNKNOWN"
    
    if best_dist < 0.01:
        # Perfect match (likely training data)
        result = "PERFECT_MATCH"
        if is_training_data:
            print(f"✅ PERFECT MATCH: {best_match} (TRAINING DATA)")
            print(f"   Distance: {best_dist:.6f} (exactly 0, as expected)")
            print(f"   This is the exact PCAP used for training.")
        else:
            print(f"✅ PERFECT MATCH: {best_match}")
            print(f"   Distance: {best_dist:.6f} (nearly 0)")
            print(f"   Extremely high confidence match.")
    elif best_dist < threshold * 0.3:
        result = "STRONG_MATCH"
        print(f"✅ STRONG MATCH: {best_match}")
        print(f"   Distance: {best_dist:.4f} (threshold: {threshold:.4f})")
        print(f"   High confidence this is the correct video.")
        if ground_truth != "UNKNOWN" and best_match != ground_truth:
            print(f"   ⚠️  WARNING: Expected {ground_truth}, got {best_match}")
    elif best_dist < threshold:
        result = "MODERATE_MATCH"
        print(f"⚠️  MODERATE MATCH: {best_match}")
        print(f"   Distance: {best_dist:.4f} (threshold: {threshold:.4f})")
        print(f"   Likely correct, but consider other matches.")
        if ground_truth != "UNKNOWN" and best_match != ground_truth:
            print(f"   ⚠️  WARNING: Expected {ground_truth}, got {best_match}")
    else:
        result = "NO_MATCH"
        print(f"❌ NO MATCH / UNKNOWN VIDEO")
        print(f"   Closest: {best_match} (distance: {best_dist:.4f})")
        print(f"   Threshold: {threshold:.4f}")
        print(f"   This video is NOT in the training set.")
        print(f"   Or capture quality is poor.")
        if ground_truth != "UNKNOWN":
            print(f"   ⚠️  User expected: {ground_truth}")
    
    # Check if second match is close (ambiguous)
    if len(neighbors) > 1:
        gap = distances[1] - distances[0]
        if gap < threshold * 0.2 and best_dist < threshold:
            print(f"\n⚠️  AMBIGUOUS: Second match ({neighbors[1]}) is very close!")
            print(f"   Gap: {gap:.4f} - result may be uncertain.")
    
    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY:")
    print("=" * 80)
    print(f"PCAP:           {os.path.basename(pcap_file)}")
    print(f"User Label:     {label or 'N/A'}")
    print(f"Ground Truth:   {ground_truth}")
    print(f"Prediction:     {best_match}")
    print(f"Result:         {result}")
    print(f"Distance:       {best_dist:.4f}")
    print(f"Threshold:      {threshold:.4f}")
    
    if ground_truth != "UNKNOWN":
        is_correct = (best_match == ground_truth and best_dist < threshold)
        print(f"Correct:        {'✓ YES' if is_correct else '✗ NO'}")
    
    print("=" * 80)
    
    # Save results
    if save_results:
        results_file_exists = os.path.exists(RUNTIME_RESULTS_FILE)
        with open(RUNTIME_RESULTS_FILE, "a") as f:
            if not results_file_exists:
                f.write("timestamp\tpcap_file\tuser_label\tground_truth\tresult\tprediction\tdistance\tthreshold\tall_matches\tall_distances\n")
            
            f.write(
                f"{datetime.now().isoformat()}\t{pcap_file}\t{label or 'N/A'}\t{ground_truth}\t"
                f"{result}\t{best_match}\t{best_dist:.6f}\t{threshold:.6f}\t"
                f"{','.join(neighbors)}\t{','.join([f'{d:.4f}' for d in distances])}\n"
            )
        
        print(f"\n✓ Results saved to: {RUNTIME_RESULTS_FILE}")

# ------------------- MAIN -------------------
def main():
    parser = argparse.ArgumentParser(
        description="Runtime video fingerprinting using KD-Tree",
        epilog="Examples:\n"
               "  Inspect KD-Tree:\n"
               "    python runtime_kdtree.py --inspect\n\n"
               "  Test NEW capture:\n"
               "    python runtime_kdtree.py --pcap captures/testing/test_1.pcap\n"
               "    python runtime_kdtree.py --pcap captures/testing/test_1.pcap --label v1\n\n"
               "  Test training data (will show distance=0):\n"
               "    python runtime_kdtree.py --pcap captures/training/v1.pcap\n",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        "--inspect",
        action="store_true",
        help="Inspect KD-Tree and run self-matching tests on training data"
    )
    
    parser.add_argument(
        "--pcap",
        type=str,
        help="Test PCAP file (can be training or testing capture)"
    )
    
    parser.add_argument(
        "--label",
        type=str,
        help="Optional: Expected video label (for evaluation)"
    )
    
    parser.add_argument(
        "-k",
        type=int,
        default=5,
        help="Number of nearest neighbors to return (default: 5)"
    )
    
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Don't save results to file"
    )
    
    args = parser.parse_args()
    
    # Check prerequisites
    if not args.inspect and not args.pcap:
        parser.print_help()
        print("\n" + "="*60)
        print("Error: Must specify either --inspect or --pcap")
        print("="*60)
        return
    
    if not os.path.exists(NORMALIZATION_STATS_FILE):
        print(f"✗ Normalization stats not found: {NORMALIZATION_STATS_FILE}")
        print(f"   Train first: python main.py v1,60 v2,60 v3,60 --train --interface eth0")
        return
    
    if not os.path.exists(KD_TREE_FILE):
        print(f"✗ KD-Tree not found: {KD_TREE_FILE}")
        print(f"   Train first: python main.py v1,60 v2,60 v3,60 --train --interface eth0")
        return
    
    # Execute command
    if args.inspect:
        inspect_kdtree()
    
    if args.pcap:
        if not os.path.exists(args.pcap):
            print(f"✗ PCAP file not found: {args.pcap}")
            return
        test_unknown_pcap(
            args.pcap,
            label=args.label,
            k=args.k,
            save_results=not args.no_save
        )

if __name__ == "__main__":
    main()
