import matplotlib.pyplot as plt
import re
import os

def parse_log_and_plot(log_path, output_path):
    if not os.path.exists(log_path):
        print(f"Error: Log file not found at {log_path}")
        return

    # Data structure to hold results
    # Format: { 'Version Name': { size: performance } }
    data = {}
    
    current_size = 0
    
    with open(log_path, 'r') as f:
        content = f.read()
        
    # Split into blocks by testing dimensions
    blocks = content.split('Testing matrix dimensions:')
    
    # Skip the first empty block if any
    if len(blocks) > 1:
        blocks = blocks[1:]
        
    for block in blocks:
        # Extract size (assuming square matrix for simplicity of label, or MxNxK)
        # The log says "128x128 * 128x128", which implies M=128, N=128, K=128
        size_match = re.search(r'\s*(\d+)x(\d+)\s*\*\s*(\d+)x(\d+)', block)
        if size_match:
            # Use M (or N/K since they seem equal) as the x-axis value
            current_size = int(size_match.group(1))
        else:
            continue

        # Extract versions and performance
        # Regex to find "Version: ..." followed later by "Performance: ... GFLOPS"
        # We iterate line by line for the block
        lines = block.split('\n')
        current_version = None
        
        for line in lines:
            line = line.strip()
            if line.startswith('Version:'):
                current_version = line.replace('Version:', '').strip()
                if current_version not in data:
                    data[current_version] = {}
            elif line.startswith('Performance:') and current_version:
                perf_match = re.search(r'Performance:\s*([\d\.]+)\s*GFLOPS', line)
                if perf_match:
                    perf = float(perf_match.group(1))
                    data[current_version][current_size] = perf
                    current_version = None # Reset after finding performance

    # Plotting
    plt.figure(figsize=(10, 6))
    
    markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p', '*', 'h']
    i = 0
    
    for version, sizes_perf in data.items():
        # Sort by size
        sorted_sizes = sorted(sizes_perf.keys())
        sorted_perfs = [sizes_perf[s] for s in sorted_sizes]
        
        marker = markers[i % len(markers)]
        plt.plot(sorted_sizes, sorted_perfs, marker=marker, label=version, linewidth=2)
        i += 1

    plt.title('SGEMM Performance Comparison', fontsize=16)
    plt.xlabel('Matrix Dimension (M=N=K)', fontsize=14)
    plt.ylabel('Performance (GFLOPS)', fontsize=14)
    plt.grid(True, which="both", ls="-", alpha=0.5)
    plt.legend(fontsize=12)
    plt.xscale('log', base=2) 
    # Optional: set xticks to match the specific sizes tested
    all_sizes = sorted(list(set(s for sp in data.values() for s in sp.keys())))
    plt.xticks(all_sizes, all_sizes)
    
    plt.tight_layout()
    plt.savefig(output_path)
    print(f"Plot saved to {output_path}")

if __name__ == "__main__":
    log_file = "build/debug.log"
    output_file = "performance_plot.png"
    parse_log_and_plot(log_file, output_file)
