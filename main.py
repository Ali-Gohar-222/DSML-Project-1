#!/usr/bin/env python3
import os
import re
import time
import glob
import json
import csv
import subprocess
from pathlib import Path
import argparse
import itertools
import pandas as pd
from sklearn.neighbors import KDTree
import pickle
import shutil
import numpy as np
from datetime import datetime
from collections import defaultdict

# ------------------------------- FIXED CONFIG PATHS -------------------------------
# Training data (normalization computed from here ONLY)
TRAIN_JSON_FOLDER = "extract_json/train"
TRAIN_TSV_FOLDER = "final_tsvs/train"
TRAIN_CAPTURE_FOLDER = "captures/training"

# Testing data (NEVER used for normalization/threshold)
TEST_JSON_FOLDER = "extract_json/test"
TEST_TSV_FOLDER = "final_tsvs/test"
TEST_CAPTURE_FOLDER = "captures/testing"

# Shared outputs (model artifacts)
OUTPUT_FOLDER = "output"
KD_TREE_FILE = os.path.join(OUTPUT_FOLDER, "kdtree.pkl")
NORMALIZATION_STATS_FILE = os.path.join(OUTPUT_FOLDER, "normalization_stats.pkl")
TEST_RESULTS_FILE = os.path.join(OUTPUT_FOLDER, "test_results.tsv")

# Create directories
os.makedirs(TRAIN_JSON_FOLDER, exist_ok=True)
os.makedirs(TRAIN_TSV_FOLDER, exist_ok=True)
os.makedirs(TRAIN_CAPTURE_FOLDER, exist_ok=True)
os.makedirs(TEST_JSON_FOLDER, exist_ok=True)
os.makedirs(TEST_TSV_FOLDER, exist_ok=True)
os.makedirs(TEST_CAPTURE_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# ------------------------------- PAPER-BASED CONSTANTS -------------------
K_WINDOWS = 8
FEATURE_DIM = 150
TAU = 50
LEAF_SIZE = 400
THETA = 2.2

# ------------------------------- UTILITIES -------------------------------
def sanitize_filename(text):
    return re.sub(r"[^A-Za-z0-9_-]", "_", text)

def find_browser():
    """Auto detect Chrome or Chromium"""
    for b in ["google-chrome", "chromium", "chromium-browser", "google-chrome-stable"]:
        path = shutil.which(b)
        if path:
            print(f"[✓] Found browser: {b} at {path}")
            return path
    
    raise FileNotFoundError(
        "No browser found!\n"
        "Please install one of: google-chrome, chromium, chromium-browser"
    )

def check_tshark():
    """Check if tshark is installed"""
    path = shutil.which("tshark")
    if not path:
        raise FileNotFoundError("tshark not found. Install wireshark package!")
    return path

# ------------------- LABELS -------------------
labels = {
    "v1": "youtube.com/watch?v=cDr_y0kGddA&pp=ugUEEgJlbg%3D%3D",
    "v2": "https://www.youtube.com/watch?v=P_fHJIYENdI",
    "v3": "https://www.youtube.com/watch?v=-UrdExQW0cs",
    "v4": "https://www.youtube.com/watch?v=mkpKR_8z6GU",
    "v5": "https://www.youtube.com/watch?v=MiUHjLxm3V0&pp=ugUEEgJlbg%3D%3D",
    "v6": "https://www.youtube.com/watch?v=Y-W-w8yNiKU",
    "v7": "https://www.youtube.com/watch?v=5M2RWtD4EzI",
    "v8": "https://www.youtube.com/watch?v=DxL2HoqLbyA&pp=ugUEEgJlbg%3D%3D",
    "v9": "https://www.youtube.com/watch?v=AF8d72mA41M&pp=ugUEEgJlbg%3D%3D",
    "v10": "https://www.youtube.com/watch?v=094y1Z2wpJg",
}

# ------------------- DIAGNOSTIC TOOL -------------------
def diagnose_network():
    """Diagnose network capture issues"""
    print("\n" + "="*80)
    print("NETWORK DIAGNOSTICS")
    print("="*80 + "\n")
    
    print("[1] Available network interfaces:")
    result = subprocess.run(["ip", "link", "show"], capture_output=True, text=True)
    interfaces = [line.split(':')[1].strip() for line in result.stdout.split('\n') if ':' in line and 'LOOPBACK' not in line]
    for iface in interfaces[:10]:
        print(f"    - {iface}")
    
    print("\n[2] Testing tshark on each interface (3 seconds each):")
    for iface in interfaces[:5]:
        try:
            result = subprocess.run(
                ["sudo", "timeout", "3", "tshark", "-i", iface, "-f", "tcp port 443", "-c", "1"],
                capture_output=True, text=True, timeout=5
            )
            success = result.returncode == 124 or "packet" in result.stdout.lower()
            print(f"    {iface}: {'✓ Can capture' if success else '✗ No packets'}")
        except Exception as e:
            print(f"    {iface}: Error - {e}")
    
    print("\n[3] Recommendations:")
    print("    Use: python main.py v1,60 v2,60 v3,60 --train --interface enp0s3 --session 1")
    print("    (Replace 'enp0s3' with interface that shows 'Can capture')")
    print("\n" + "="*80 + "\n")

# ------------------- NORMALIZATION -------------------
def compute_global_normalization_stats(json_folder=TRAIN_JSON_FOLDER):
    """
    Compute normalization ONLY from training data.
    CRITICAL: Never call this on test data.
    """
    json_files = glob.glob(f"{json_folder}/extract_*.json")
    if not json_files:
        raise ValueError(f"[ERROR] No training JSON files in {json_folder}")
    
    all_sizes = []
    
    for json_file in json_files:
        try:
            with open(json_file, 'r') as f:
                data = json.load(f)
            
            for video in data.get("videos", []):
                for variant in video.get("variants", []):
                    sizes = variant.get("fingerprint", {}).get("segment_sizes", [])
                    if sizes:
                        all_sizes.extend(sizes)
        except Exception as e:
            print(f"[WARN] Failed to read {json_file}: {e}")
    
    if not all_sizes:
        raise ValueError("[ERROR] No packet data in training set")
    
    all_sizes = np.array(all_sizes)
    stats = {
        'global_min': float(all_sizes.min()),
        'global_max': float(all_sizes.max()),
        'num_packets': len(all_sizes),
        'num_videos': len(json_files),
        'feature_dim': FEATURE_DIM,
        'created_at': datetime.now().isoformat(),
        'source_folder': json_folder  # Document where it came from
    }
    
    print(f"[✓] Training normalization: [{stats['global_min']:.0f}, {stats['global_max']:.0f}]")
    print(f"    Source: {json_folder}")
    print(f"    Videos: {stats['num_videos']}, Packets: {stats['num_packets']}")
    return stats

def save_normalization_stats(stats):
    """Save normalization stats"""
    with open(NORMALIZATION_STATS_FILE, 'wb') as f:
        pickle.dump(stats, f)
    print(f"[✓] Saved: {NORMALIZATION_STATS_FILE}")

def load_normalization_stats():
    """Load normalization stats"""
    if not os.path.exists(NORMALIZATION_STATS_FILE):
        raise RuntimeError("Normalization stats not found. Train first!")
    with open(NORMALIZATION_STATS_FILE, 'rb') as f:
        return pickle.load(f)

# ------------------- FEATURE EXTRACTION -------------------
def extract_raw_packet_sizes(pcap_file):
    """Extract raw packet sizes from PCAP"""
    if not os.path.exists(pcap_file):
        raise FileNotFoundError(f"PCAP not found: {pcap_file}")
    
    cmd = ["tshark", "-r", pcap_file, "-Y", "tcp.port == 443", "-T", "fields", "-e", "frame.len"]
    result = subprocess.run(cmd, capture_output=True, text=True)
    sizes = [int(line.strip()) for line in result.stdout.splitlines() if line.strip().isdigit()]
    
    return sizes

def compute_delta_fingerprint(sizes, norm_stats, feature_dim=FEATURE_DIM):
    """Compute delta fingerprint"""
    if len(sizes) < 10:
        return None
    
    sizes_arr = np.array(sizes, dtype=np.float64)
    global_min = norm_stats['global_min']
    global_max = norm_stats['global_max']
    
    if global_max <= global_min:
        return None
    
    x_prime = (sizes_arr - global_min) / (global_max - global_min)
    delta_x = np.diff(x_prime)
    delta_limited = delta_x[:feature_dim]
    
    if len(delta_limited) < feature_dim:
        delta_limited = np.pad(delta_limited, (0, feature_dim - len(delta_limited)), mode='constant')
    
    return delta_limited

# ------------------- KD-TREE -------------------
def aggregate_session_features(tsv_folder=TRAIN_TSV_FOLDER):
    """
    Aggregate ONLY from training TSVs.
    """
    tsv_files = glob.glob(f"{tsv_folder}/*_representations.tsv")
    if not tsv_files:
        raise ValueError(f"[ERROR] No training TSVs in {tsv_folder}")
    
    print(f"[*] Aggregating from: {tsv_folder}")
    print(f"    Found {len(tsv_files)} TSV files")
    
    session_pattern = re.compile(r'^(.+?)_session\d+$')
    video_sessions = defaultdict(list)
    
    for tsv in tsv_files:
        try:
            df = pd.read_csv(tsv, sep='\t')
            if 'segment_sizes' not in df.columns:
                continue
            
            for _, row in df.iterrows():
                label = row['video']
                match = session_pattern.match(label)
                base_label = match.group(1) if match else label
                
                fp_str = row['segment_sizes']
                if pd.notnull(fp_str) and fp_str.strip() != "{}":
                    fp = np.array([float(x) for x in fp_str.strip("{}").split(",")])
                    if len(fp) > 0:
                        video_sessions[base_label].append(fp)
        except Exception as e:
            print(f"[WARN] Error reading {tsv}: {e}")
    
    aggregated = {}
    for base_label, fps in video_sessions.items():
        if not fps:
            continue
        
        max_len = max(len(fp) for fp in fps)
        padded = [np.pad(fp, (0, max_len - len(fp)), mode='constant') for fp in fps]
        fps_array = np.array(padded)
        
        aggregated[base_label] = {
            'mean': np.mean(fps_array, axis=0),
            'std': np.std(fps_array, axis=0),
            'n_sessions': len(fps)
        }
        print(f"[✓] Aggregated {base_label}: {len(fps)} sessions")
    
    return aggregated

def build_kdtree_from_all(tsv_folder=TRAIN_TSV_FOLDER, norm_stats=None, leaf_size=LEAF_SIZE):
    """
    Build KD-Tree ONLY from training TSVs.
    """
    if norm_stats is None:
        raise ValueError("[ERROR] Normalization stats required")
    
    print(f"[*] Building KD-Tree from: {tsv_folder}")
    
    aggregated = aggregate_session_features(tsv_folder)
    if not aggregated:
        raise ValueError("[ERROR] No valid training sessions")
    
    labels_list = []
    features_list = []
    
    for base_label, data in aggregated.items():
        labels_list.append(base_label)
        features_list.append(data['mean'])
    
    labels_arr = np.array(labels_list)
    features_array = np.array(features_list)
    
    kdtree = KDTree(features_array, leaf_size=leaf_size, metric='euclidean')
    
    print(f"[✓] KD-Tree built: {len(labels_arr)} training videos")
    return kdtree, labels_arr, features_array

def calibrate_threshold(kdtree, features, tsv_folder=TRAIN_TSV_FOLDER):
    """
    Calibrate threshold using ONLY training data cross-session distances.
    """
    print(f"[*] Calibrating threshold from: {tsv_folder}")
    
    session_pattern = re.compile(r'^(.+?)_session\d+$')
    video_fps = defaultdict(list)
    
    tsv_files = glob.glob(f"{tsv_folder}/*_representations.tsv")
    for tsv in tsv_files:
        try:
            df = pd.read_csv(tsv, sep='\t')
            if 'segment_sizes' not in df.columns:
                continue
            
            for _, row in df.iterrows():
                label = row['video']
                match = session_pattern.match(label)
                base_label = match.group(1) if match else label
                
                fp_str = row['segment_sizes']
                if pd.notnull(fp_str) and fp_str.strip() != "{}":
                    fp = np.array([float(x) for x in fp_str.strip("{}").split(",")])
                    if len(fp) > 0:
                        video_fps[base_label].append(fp)
        except:
            pass
    
    cross_dists = []
    for base_label, fps in video_fps.items():
        if len(fps) < 2:
            continue
        
        max_len = max(len(fp) for fp in fps)
        padded = [np.pad(fp, (0, max_len - len(fp)), mode='constant') for fp in fps]
        
        for i in range(len(padded)):
            for j in range(i+1, len(padded)):
                dist = np.linalg.norm(padded[i] - padded[j])
                cross_dists.append(dist)
    
    if not cross_dists:
        print("[WARN] Using default threshold (no multi-session training data)")
        return THETA
    
    cross_dists = np.array(cross_dists)
    threshold = np.mean(cross_dists) + 2 * np.std(cross_dists)
    print(f"[✓] Threshold calibrated: {threshold:.4f}")
    print(f"    Based on {len(cross_dists)} cross-session distances")
    return threshold

def save_kdtree(kdtree, labels_arr, features, norm_stats, threshold, aggregated_data=None):
    """Save KD-Tree"""
    metadata = {
        'kdtree': kdtree,
        'labels': labels_arr,
        'features': features,
        'norm_stats': norm_stats,
        'threshold': threshold,
        'aggregated_data': aggregated_data,
        'created_at': datetime.now().isoformat(),
    }
    
    with open(KD_TREE_FILE, 'wb') as f:
        pickle.dump(metadata, f)
    print(f"[✓] Saved: {KD_TREE_FILE}")

def load_kdtree():
    """Load KD-Tree"""
    if not os.path.exists(KD_TREE_FILE):
        raise FileNotFoundError("KD-Tree not found. Train first!")
    
    with open(KD_TREE_FILE, 'rb') as f:
        data = pickle.load(f)
    
    return data['kdtree'], data['labels'], data['features'], data['norm_stats'], data['threshold']

def query_kdtree(query_vector, kdtree, labels_arr, k=TAU):
    """Query KD-Tree"""
    n_samples = len(labels_arr)
    if n_samples == 0:
        return [], []
    k = min(k, n_samples)
    query_vector = query_vector.reshape(1, -1)
    distances, indices = kdtree.query(query_vector, k=k)
    neighbor_labels = labels_arr[indices[0]]
    return neighbor_labels, distances[0]

# ------------------- PCAP TO JSON -------------------
def pcap_to_json(label, pcap_file, out_dir, playback_url=None):
    """
    Convert PCAP to JSON.
    out_dir will be TRAIN_JSON_FOLDER or TEST_JSON_FOLDER
    """
    if not os.path.exists(pcap_file):
        print(f"[SKIP] PCAP not found: {pcap_file}")
        return False
    
    sizes = extract_raw_packet_sizes(pcap_file)
    if not sizes or len(sizes) < 10:
        print(f"[!] Not enough packets: {len(sizes)}")
        return False
    
    os.makedirs(out_dir, exist_ok=True)
    
    json_data = {
        "videos": [{
            "id": label,
            "title": label,
            "duration": 0,
            "playback_url": playback_url or "",
            "variants": [{
                "mime_type": "video/mp4",
                "codecs": "",
                "width": 0,
                "height": 0,
                "bandwidth": 0,
                "fingerprint": {
                    "segment_sizes": sizes,
                    "segment_durations": [1] * len(sizes),
                    "timescale": 1
                }
            }]
        }]
    }

    out_file = os.path.join(out_dir, f"extract_{label}.json")
    with open(out_file, "w", encoding="utf-8") as jf:
        json.dump(json_data, jf, indent=4)
    print(f"[✓] JSON: {len(sizes)} packets → {out_file}")
    return True

# ------------------- JSON TO TSV -------------------
def json_dir_to_tsv(json_dir, tsv_dir, label, norm_stats):
    """
    Convert JSON to TSV.
    json_dir: TRAIN_JSON_FOLDER or TEST_JSON_FOLDER
    tsv_dir: TRAIN_TSV_FOLDER or TEST_TSV_FOLDER
    """
    videos = []
    representations = []

    for f in Path(json_dir).glob(f"extract_{label}.json"):
        with f.open("r", encoding="utf-8") as jf:
            data = json.load(jf)

        for video in data["videos"]:
            videos.append((video["id"], video["title"], video["duration"], video.get("playback_url", "")))
            for variant in video.get("variants", []):
                segment_sizes = variant.get("fingerprint", {}).get("segment_sizes", [])
                delta_limited = compute_delta_fingerprint(segment_sizes, norm_stats)
                
                if delta_limited is not None:
                    fingerprint_str = "{" + ",".join(f"{v:.8f}" for v in delta_limited) + "}"
                else:
                    fingerprint_str = "{}"
                
                representations.append((
                    video["id"],
                    variant.get("mime_type", ""),
                    variant.get("codecs", ""),
                    variant.get("width", 0),
                    variant.get("height", 0),
                    variant.get("bandwidth", 0),
                    fingerprint_str,
                    "{}",
                    1,
                ))

    os.makedirs(tsv_dir, exist_ok=True)
    
    with open(os.path.join(tsv_dir, f"{label}_videos.tsv"), "w") as vf:
        writer = csv.writer(vf, delimiter="\t")
        writer.writerow(["video","title","duration","url"])
        writer.writerows(videos)

    with open(os.path.join(tsv_dir, f"{label}_representations.tsv"), "w") as rf:
        writer = csv.writer(rf, delimiter="\t")
        writer.writerow(["video","mime_type","codecs","width","height","bandwidth","segment_sizes","segment_durations","timescale"])
        writer.writerows(representations)

    print(f"[✓] TSV saved to {tsv_dir}")

# ------------------- PACKET CAPTURE -------------------
def start_packet_capture(label, session_num, interface="eth0", is_training=True):
    """Start packet capture"""
    folder = TRAIN_CAPTURE_FOLDER if is_training else TEST_CAPTURE_FOLDER
    os.makedirs(folder, exist_ok=True)
    
    safe_label = sanitize_filename(label)
    pcap_file = os.path.join(folder, f"{safe_label}_session{session_num}.pcap")
    
    print(f"[+] Starting capture on {interface}: {pcap_file}")
    
    try:
        proc = subprocess.Popen([
            "sudo", "tshark",
            "-i", interface,
            "-f", "tcp port 443",
            "-w", pcap_file,
            "-q"
        ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        time.sleep(2)
        return proc, pcap_file
    except Exception as e:
        print(f"[ERROR] Failed to start tshark: {e}")
        return None, pcap_file

def stop_packet_capture(proc, pcap_file):
    """Stop packet capture"""
    if proc is None:
        return False
    
    try:
        proc.terminate()
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    
    time.sleep(1)
    
    if os.path.exists(pcap_file):
        file_size = os.path.getsize(pcap_file)
        if file_size > 100:
            sizes = extract_raw_packet_sizes(pcap_file)
            print(f"[✓] Capture complete: {file_size} bytes, {len(sizes)} packets")
            return len(sizes) > 0
    
    print(f"[ERROR] Capture failed")
    return False

def play_video(label, url, duration, start, interface, session_num, is_training=True):
    """Play video and capture packets"""
    
    if start == 0:
        import random
        training_offsets = {1: 0, 2: 300, 3: 600, 4: 150, 5: 450}
        start = training_offsets.get(session_num, random.randint(0, 900))
    
    proc, pcap_file = start_packet_capture(label, session_num, interface, is_training)
    
    if proc is None:
        return None, None, None, None, False
    
    chrome_path = find_browser()
    profile = os.path.expanduser("~/.stable-chrome-profile")
    os.makedirs(profile, exist_ok=True)

    if start > 0:
        url += f"&t={start}s" if "?" in url else f"?t={start}s"

    cmd = [
        chrome_path, "--new-window",
        "--autoplay-policy=no-user-gesture-required",
        "--mute-audio", "--no-sandbox", "--disable-gpu", "--disable-dev-shm-usage",
        f"--user-data-dir={profile}", url
    ]

    print(f"[+] Opening: {url[:60]}...")
    chrome_proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    print(f"[+] Waiting 12s for video to load...")
    time.sleep(12)
    
    if chrome_proc.poll() is not None:
        print(f"[ERROR] Chrome exited early")
        return None, None, None, None, False

    start_ts = time.time()
    print(f"[+] Capturing {duration}s...")
    time.sleep(duration)
    end_ts = time.time()

    chrome_proc.terminate()
    try:
        chrome_proc.wait(timeout=3)
    except:
        chrome_proc.kill()
    
    valid = stop_packet_capture(proc, pcap_file)
    return label, start_ts, end_ts, pcap_file, valid

def parse_arg_triple(triple):
    """Parse command line argument"""
    parts = triple.split(",")
    label = parts[0]
    url = labels.get(label, label if label.startswith("http") else None)
    
    if not url:
        print(f"[ERROR] Unknown label: {label}")
        return None
    
    duration = int(parts[1]) if len(parts) > 1 else 0
    start = int(parts[2]) if len(parts) > 2 else 0
    
    return label, url, duration, start

def main():
    try:
        check_tshark()
        find_browser()
    except Exception as e:
        print(f"[ERROR] {e}")
        return
    
    parser = argparse.ArgumentParser(description="Video Fingerprinting with KD-Tree")
    parser.add_argument("arg_triple", nargs="*", type=str, help="Videos: <label>,duration")
    parser.add_argument("--interface", default="eth0", help="Network interface")
    parser.add_argument("--train", action="store_true", help="Training mode")
    parser.add_argument("--test", action="store_true", help="Testing mode")
    parser.add_argument("--session", type=int, default=1, help="Session number")
    parser.add_argument("--diagnose", action="store_true", help="Diagnose network")
    
    args = parser.parse_args()

    if args.diagnose:
        diagnose_network()
        return
    
    if not args.arg_triple:
        print("[ERROR] No videos specified")
        return
    
    if args.train:
        print("\n" + "="*80)
        print("TRAINING MODE")
        print("="*80 + "\n")
        
        training_labels = []
        training_urls = {}
        
        for arg in args.arg_triple:
            parsed = parse_arg_triple(arg)
            if not parsed:
                continue
            label, url, duration, start = parsed
            
            print(f"\n--- Training Video: {label} (Session {args.session}) ---")
            final_label, s, e, pcap, valid = play_video(
                label, url, duration, start, args.interface, args.session, is_training=True
            )
            
            if valid:
                training_labels.append(final_label)
                training_urls[final_label] = url
        
        if not training_labels:
            print("[ERROR] No valid captures")
            return
        
        print(f"\n[✓] Captured {len(training_labels)} training videos\n")
        
        print("--- Converting to JSON (TRAINING FOLDER) ---")
        for label in training_labels:
            pcap_file = os.path.join(TRAIN_CAPTURE_FOLDER, f"{label}_session{args.session}.pcap")
            if os.path.exists(pcap_file):
                pcap_to_json(label, pcap_file, TRAIN_JSON_FOLDER, playback_url=training_urls.get(label))
        
        print("\n--- Computing normalization (TRAINING DATA ONLY) ---")
        norm_stats = compute_global_normalization_stats(TRAIN_JSON_FOLDER)
        save_normalization_stats(norm_stats)
        
        print("\n--- Converting to TSV (TRAINING FOLDER) ---")
        for label in training_labels:
            json_dir_to_tsv(TRAIN_JSON_FOLDER, TRAIN_TSV_FOLDER, label, norm_stats)
        
        print("\n--- Building KD-Tree (TRAINING DATA ONLY) ---")
        kdtree, kd_labels, features = build_kdtree_from_all(
            tsv_folder=TRAIN_TSV_FOLDER,
            norm_stats=norm_stats
        )
        
        if kdtree:
            threshold = calibrate_threshold(kdtree, features, tsv_folder=TRAIN_TSV_FOLDER)
            aggregated = aggregate_session_features(TRAIN_TSV_FOLDER)
            save_kdtree(kdtree, kd_labels, features, norm_stats, threshold, aggregated)
            
            print("\n" + "="*80)
            print("TRAINING COMPLETE ")
            print(f"Trained on: {list(kd_labels)}")
            print(f"Threshold: {threshold:.4f}")
            print(f"Normalization: [{norm_stats['global_min']:.0f}, {norm_stats['global_max']:.0f}]")
            print("="*80 + "\n")
    
    elif args.test:
        print("\n" + "="*80)
        print("TESTING MODE ")
        print("="*80 + "\n")
        
        try:
            kdtree, kd_labels, features, norm_stats, threshold = load_kdtree()
            print(f"[✓] Loaded training model:")
            print(f"    Videos: {list(kd_labels)}")
            print(f"    Threshold: {threshold:.4f}")
            print(f"    Normalization: [{norm_stats['global_min']:.0f}, {norm_stats['global_max']:.0f}]")
            print(f"    Source: {norm_stats.get('source_folder', 'unknown')}\n")
        except Exception as e:
            print(f"[ERROR] {e}")
            return
        
        test_results = []
        
        for arg in args.arg_triple:
            parsed = parse_arg_triple(arg)
            if not parsed:
                continue
            label, url, duration, start = parsed
            
            print(f"\n--- Testing: {label} (Session {args.session}) ---")
            test_label = f"test_{label}"
            final_label, s, e, pcap, valid = play_video(
                test_label, url, duration, start, args.interface, args.session, is_training=False
            )
            
            if valid:
                # Convert to JSON (TEST FOLDER)
                pcap_to_json(test_label, pcap, TEST_JSON_FOLDER, playback_url=url)
                
                # Convert to TSV (TEST FOLDER) using TRAINING normalization
                json_dir_to_tsv(TEST_JSON_FOLDER, TEST_TSV_FOLDER, test_label, norm_stats)
                
                # Query
                sizes = extract_raw_packet_sizes(pcap)
                delta_x = compute_delta_fingerprint(sizes, norm_stats)
                
                if delta_x is not None:
                    query_vector = np.zeros(features.shape[1])
                    query_vector[:len(delta_x)] = delta_x[:features.shape[1]]
                    
                    neighbors, distances = query_kdtree(query_vector, kdtree, kd_labels, k=5)
                    
                    print(f"\nTop matches:")
                    for i, (neighbor, dist) in enumerate(zip(neighbors[:3], distances[:3]), 1):
                        match = "✓" if dist < threshold else "✗"
                        print(f"  {i}. {neighbor}: {dist:.4f} {match}")
                    
                    best_match = neighbors[0]
                    best_dist = distances[0]
                    correct = best_match == label
                    
                    test_results.append({
                        'test_label': label,
                        'predicted': best_match,
                        'distance': best_dist,
                        'correct': correct,
                        'threshold': threshold
                    })
        
        # Save results
        if test_results:
            df = pd.DataFrame(test_results)
            df.to_csv(TEST_RESULTS_FILE, sep='\t', index=False)
            accuracy = df['correct'].mean()
            
            print("\n" + "="*80)
            print("TESTING COMPLETE")
            print(f"Accuracy: {accuracy*100:.2f}%")
            print(f"Results saved: {TEST_RESULTS_FILE}")
            print("="*80 + "\n")
    
    else:
        print("[ERROR] Use --train or --test")

if __name__ == "__main__":
    main()