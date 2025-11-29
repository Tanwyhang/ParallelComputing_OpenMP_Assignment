#!/usr/bin/env python3
"""
Jacobi Method Performance Visualization Tool
Generates comprehensive plots for sequential vs parallel computing analysis
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import sys
import re
import os
from pathlib import Path

def parse_jacobi_output(filename):
    """Parse Jacobi research output and extract performance data"""
    with open(filename, 'r') as f:
        content = f.read()

    data = {
        'methods': [],
        'execution_times': [],
        'iterations': [],
        'speedups': [],
        'efficiencies': [],
        'thread_counts': [],
        'matrix_sizes': [],
        'convergence_rates': [],
        'omega_values': []
    }

    # Parse comprehensive comparison summary
    if "PERFORMANCE COMPARISON SUMMARY" in content:
        lines = content.split('\n')
        table_start = False
        for line in lines:
            if "--------" in line:
                table_start = True
                continue
            if table_start and line.strip():
                parts = line.split()
                # Handle the actual output format: Method Time(ms) Iterations Speedup Efficiency% ResidualNorm
                # Actual format example: "Weighted ω=0.500000       2.715        31        0.24      100.0%       6.12e-09"
                if len(parts) >= 6:
                    try:
                        # Parse from the end: residual (scientific), efficiency (%), speedup, iterations, time
                        residual_norm = parts[-1]  # e.g., "6.12e-09"
                        efficiency_str = parts[-2].strip('%')  # e.g., "100.0"
                        speedup = float(parts[-3])  # e.g., "0.24"
                        iterations = int(parts[-4])  # e.g., "31"
                        time_ms = float(parts[-5])  # e.g., "2.715"

                        # Method name is everything before the last 5 values
                        method_name = ' '.join(parts[:-5])

                        # Extract omega for weighted methods
                        omega = 1.0
                        if "ω=" in method_name:
                            omega_match = re.search(r'ω=([0-9.]+)', method_name)
                            if omega_match:
                                omega = float(omega_match.group(1))
                        elif "omega" in method_name.lower():
                            omega = 0.8  # default weighted

                        data['methods'].append(method_name.strip())
                        data['execution_times'].append(time_ms)
                        data['iterations'].append(iterations)
                        data['speedups'].append(speedup)
                        data['efficiencies'].append(float(efficiency_str)/100.0)  # Convert to decimal
                        data['omega_values'].append(omega)
                    except (ValueError, IndexError) as e:
                        # Skip lines that can't be parsed
                        continue

    # Parse strong scaling data
    if "Strong Scaling Results" in content:
        lines = content.split('\n')
        table_start = False
        for line in lines:
            if "------" in line:
                table_start = True
                continue
            if table_start and line.strip():
                parts = [x for x in line.split() if x.strip()]
                if len(parts) >= 5:
                    try:
                        matrix_size = int(parts[0])
                        threads = int(parts[1])
                        time_ms = float(parts[2])
                        speedup = float(parts[3])
                        # Handle efficiency with % sign
                        efficiency_str = parts[4].strip('%')
                        efficiency = float(efficiency_str) / 100.0

                        data['matrix_sizes'].append(matrix_size)
                        data['thread_counts'].append(threads)

                        # Only add to execution data for comparison if it's the first entry for size 100
                        # to avoid mixing with performance comparison data
                        if matrix_size == 100 and len([x for x in data['execution_times'] if x < 1.0]) < 10:
                            # Don't append to main arrays to avoid mixing datasets
                            pass
                    except (ValueError, IndexError):
                        continue

    return data

def create_performance_plots(data, output_dir='.'):
    """Create comprehensive performance visualization plots"""

    # Set style and improve readability
    plt.style.use('seaborn-v0_8')
    sns.set_palette("husl")

    # Set better default font sizes and styles
    plt.rcParams.update({
        'font.size': 11,
        'axes.titlesize': 14,
        'axes.labelsize': 12,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
        'figure.titlesize': 16,
        'axes.grid': True,
        'grid.alpha': 0.3
    })

    # 1. Speedup and Efficiency Comparison
    if len(data['methods']) > 0:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

        methods = data['methods'][:8]  # Limit to prevent overcrowding
        speedups = data['speedups'][:8]
        efficiencies = data['efficiencies'][:8]
        colors = sns.color_palette("husl", len(methods))

        bars1 = ax1.bar(methods, speedups, color=colors, width=0.6)
        ax1.set_title('Speedup Comparison (Higher is Better)', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Speedup (vs Serial)', fontsize=12)
        ax1.set_xlabel('Method', fontsize=12)
        ax1.tick_params(axis='x', rotation=45, labelsize=10)
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim(0, max(speedups) * 1.2)

        # Add value labels on bars
        for i, (bar, speedup) in enumerate(zip(bars1, speedups)):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + max(speedups) * 0.02,
                    f'{speedup:.2f}', ha='center', va='bottom', fontsize=9)

        # Highlight optimal methods
        optimal_idx = np.argmax(speedups[:len(methods)])
        bars1[optimal_idx].set_edgecolor('red')
        bars1[optimal_idx].set_linewidth(2)

        bars2 = ax2.bar(methods, efficiencies, color=colors, width=0.6)
        ax2.set_title('Parallel Efficiency (Higher is Better)', fontsize=14, fontweight='bold')
        ax2.set_ylabel('Efficiency (Decimal)', fontsize=12)
        ax2.set_xlabel('Method', fontsize=12)
        ax2.tick_params(axis='x', rotation=45, labelsize=10)
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim(0, 1.8)  # Allow space for superlinear speedup cases

        # Add percentage labels on bars
        for i, (bar, eff) in enumerate(zip(bars2, efficiencies)):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.05,
                    f'{eff:.1%}', ha='center', va='bottom', fontsize=9)

        # Highlight optimal efficiency
        optimal_eff_idx = np.argmax(efficiencies[:len(methods)])
        bars2[optimal_eff_idx].set_edgecolor('red')
        bars2[optimal_eff_idx].set_linewidth(3)

        plt.tight_layout()
        plt.savefig(f'{output_dir}/jacobi_speedup_efficiency.png', dpi=300, bbox_inches='tight')
        plt.close()

    # 2. Strong Scaling Analysis
    if len(data['matrix_sizes']) > 0:
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))

        # Group data by matrix size
        sizes = sorted(list(set(data['matrix_sizes'])))
        thread_counts = sorted(list(set(data['thread_counts'])))

        # Create mapping for strong scaling data
        strong_scaling_data = {}
        for i, size in enumerate(data['matrix_sizes']):
            if i < len(data['thread_counts']) and i < len(data['speedups']) and i < len(data['efficiencies']):
                key = (size, data['thread_counts'][i])
                strong_scaling_data[key] = {
                    'speedup': data['speedups'][i],
                    'efficiency': data['efficiencies'][i],
                    'time': data['execution_times'][i] if i < len(data['execution_times']) else None
                }

        # Speedup vs Thread Count
        for i, size in enumerate(sizes[:3]):  # Limit to 3 sizes for clarity
            speedup_data = []
            thread_data = []

            for threads in thread_counts:
                key = (size, threads)
                if key in strong_scaling_data:
                    speedup_data.append(strong_scaling_data[key]['speedup'])
                    thread_data.append(threads)

            if speedup_data:
                ax1.plot(thread_data, speedup_data,
                        marker='o', linewidth=2, markersize=8, label=f'{size}×{size}')
                # Add data point labels
                for j, (threads, speedup) in enumerate(zip(thread_data, speedup_data)):
                    if j == len(thread_data) - 1:  # Label last point
                        ax1.annotate(f'{speedup:.1f}x', (threads, speedup),
                                   xytext=(5, 5), textcoords='offset points',
                                   fontsize=8, alpha=0.8)

        ax1.set_xlabel('Number of Threads', fontsize=12)
        ax1.set_ylabel('Speedup (vs Serial)', fontsize=12)
        ax1.set_title('Strong Scaling: Speedup vs Threads', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        ax1.set_xlim(0, max(thread_counts) * 1.1)
        ax1.set_ylim(0, max([s for s in speedup_data]) * 1.1 if speedup_data else 1)

        # Efficiency vs Thread Count
        for i, size in enumerate(sizes[:3]):
            eff_data = []
            thread_data = []

            for threads in thread_counts:
                key = (size, threads)
                if key in strong_scaling_data:
                    eff_data.append(strong_scaling_data[key]['efficiency'])
                    thread_data.append(threads)

            if eff_data:
                ax2.plot(thread_data, eff_data,
                        marker='s', linewidth=2, markersize=8, label=f'{size}×{size}')
                # Add efficiency percentage labels
                for j, (threads, eff) in enumerate(zip(thread_data, eff_data)):
                    if j == len(thread_data) - 1:  # Label last point
                        ax2.annotate(f'{eff*100:.0f}%', (threads, eff),
                                   xytext=(5, -5), textcoords='offset points',
                                   fontsize=8, alpha=0.8)

        ax2.set_xlabel('Number of Threads', fontsize=12)
        ax2.set_ylabel('Parallel Efficiency', fontsize=12)
        ax2.set_title('Strong Scaling: Efficiency vs Threads', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        ax2.set_xlim(0, max(thread_counts) * 1.1)
        ax2.set_ylim(0, 2.0)  # Allow space for superlinear cases

        # Execution Time vs Matrix Size (for fixed thread count)
        for threads in [1, 2, 4][:3]:  # Limit for clarity
            time_data = []
            size_data = []

            for size in sizes:
                key = (size, threads)
                if key in strong_scaling_data and strong_scaling_data[key]['time'] is not None:
                    time_data.append(strong_scaling_data[key]['time'])
                    size_data.append(size)

            if time_data:
                ax3.plot(size_data, time_data,
                        marker='^', linewidth=2, markersize=8, label=f'{threads} threads')

                # Add time labels
                for j, (size, time) in enumerate(zip(size_data, time_data)):
                    if j == len(size_data) - 1:  # Label largest size
                        ax3.annotate(f'{time:.1f}ms', (size, time),
                                   xytext=(3, 3), textcoords='offset points',
                                   fontsize=8, alpha=0.8)

        ax3.set_xlabel('Matrix Size', fontsize=12)
        ax3.set_ylabel('Execution Time (ms)', fontsize=12)
        ax3.set_title('Strong Scaling: Time vs Matrix Size', fontsize=14, fontweight='bold')
        ax3.grid(True, alpha=0.3)
        ax3.legend()
        ax3.set_xscale('log')
        ax3.set_yscale('log')

        # Performance Heatmap (if data available)
        if len(sizes) >= 2 and len(thread_counts) >= 2:
            # Create heatmap data
            heatmap_data = np.zeros((len(sizes), len(thread_counts)))

            for i, size in enumerate(sizes):
                for j, threads in enumerate(thread_counts):
                    key = (size, threads)
                    if key in strong_scaling_data:
                        heatmap_data[i, j] = strong_scaling_data[key]['speedup']
                    else:
                        heatmap_data[i, j] = 0.0

            # Create better heatmap with improved colors and labels
            im = ax4.imshow(heatmap_data, cmap='RdYlBu_r', aspect='auto')
            ax4.set_xticks(range(len(thread_counts)), thread_counts)
            ax4.set_yticks(range(len(sizes)), sizes)
            ax4.set_xlabel('Number of Threads', fontsize=12)
            ax4.set_ylabel('Matrix Size', fontsize=12)
            ax4.set_title('Speedup Heatmap', fontsize=14, fontweight='bold')

            # Add text annotations with better formatting
            for i in range(len(sizes)):
                for j in range(len(thread_counts)):
                    value = heatmap_data[i, j]
                    if value > 0:
                        # Choose text color based on background
                        text_color = 'white' if value > np.max(heatmap_data) * 0.6 else 'black'
                        ax4.text(j, i, f'{value:.1f}',
                               ha="center", va="center", color=text_color,
                               fontweight='bold', fontsize=10)

            # Add colorbar with proper label
            cbar = plt.colorbar(im, ax=ax4)
            cbar.set_label('Speedup (vs Serial)', fontsize=11)
        else:
            ax4.text(0.5, 0.5, 'Insufficient data for heatmap',
                    ha='center', va='center', transform=ax4.transAxes, fontsize=14)
            ax4.set_title('Performance Heatmap (Not Available)', fontsize=14, fontweight='bold')

        plt.tight_layout()
        plt.savefig(f'{output_dir}/jacobi_strong_scaling.png', dpi=300, bbox_inches='tight')
        plt.close()

    # 3. Convergence Rate Analysis
    if len(data['methods']) > 0:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

        # Iterations vs Method (with omega values)
        method_names = []
        iterations_data = []
        colors = []

        for i, method in enumerate(data['methods']):
            if i < len(data['iterations']):
                method_names.append(method.replace('Weighted', f'ω={data["omega_values"][i]:.1f}'))
                iterations_data.append(data['iterations'][i])
                # Color based on omega value
                if i < len(data['omega_values']):
                    omega = data['omega_values'][i]
                    if omega < 0.6:
                        colors.append('#ff4444')  # Red for under-relaxation
                    elif omega < 0.9:
                        colors.append('#4444ff')  # Blue for optimal
                    elif omega < 1.1:
                        colors.append('#44ff44')  # Green for over-relaxation
                    else:
                        colors.append('#ff44ff')  # Purple for extreme
                else:
                    colors.append('#808080')  # Gray for standard

        bars1 = ax1.bar(method_names, iterations_data, color=colors, width=0.6)
        ax1.set_title('Convergence: Iterations vs Method', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Number of Iterations', fontsize=12)
        ax1.set_xlabel('Method', fontsize=12)
        ax1.tick_params(axis='x', rotation=45, labelsize=10)
        ax1.grid(True, alpha=0.3)

        # Add iteration count labels on bars
        for i, (bar, iterations) in enumerate(zip(bars1, iterations_data)):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + max(iterations_data) * 0.01,
                    f'{iterations}', ha='center', va='bottom', fontsize=9)

        # Highlight optimal iteration count (fewest iterations)
        if iterations_data:
            min_idx = np.argmin(iterations_data)
            bars1[min_idx].set_edgecolor('gold')
            bars1[min_idx].set_linewidth(4)

        # Residual norm comparison (if available)
        if len(data['execution_times']) == len(data['methods']):
            ax2.scatter(data['execution_times'], data['iterations'],
                       c=colors, s=120, alpha=0.8, edgecolors='black', linewidth=1)
            ax2.set_xlabel('Execution Time (ms)', fontsize=12)
            ax2.set_ylabel('Number of Iterations', fontsize=12)
            ax2.set_title('Performance: Time vs Iterations', fontsize=14, fontweight='bold')
            ax2.grid(True, alpha=0.3)

            # Add method labels to scatter points
            for i, (time, iterations, method) in enumerate(zip(data['execution_times'], data['iterations'], method_names)):
                if i < 5:  # Limit labels to avoid clutter
                    ax2.annotate(method.split(' ')[0], (time, iterations),
                                xytext=(5, 5), textcoords='offset points',
                                fontsize=8, alpha=0.7)

        plt.tight_layout()
        plt.savefig(f'{output_dir}/jacobi_convergence_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()

def main():
    """Main function to run visualization"""
    output_file = 'jacobi_research_output.txt'

    # Run Jacobi implementation and capture output
    import subprocess
    try:
        result = subprocess.run(['./main'],
                          capture_output=True, text=True, timeout=60)

        # Save output for parsing
        with open(output_file, 'w') as f:
            f.write(result.stdout)

        print("✅ Jacobi research completed successfully!")
        print(f"📊 Output saved to {output_file}")

        # Parse and create visualizations
        data = parse_jacobi_output(output_file)

        if len(data['methods']) == 0:
            print("❌ No performance data parsed from output")
            return

        print(f"📊 Analyzed {len(data['methods'])} Jacobi method variants")
        print("📈 Creating performance visualizations...")
        create_performance_plots(data)

        print("✅ Visualization complete!")
        print("📁 Generated professional performance charts:")
        print("   📈 Speedup & Efficiency Comparison")
        print("   📊 Strong Scaling Analysis")
        print("   📉 Convergence Analysis")
        print(f"   📂 Find all charts in: {os.path.abspath('.')}")

        # Optional: open the charts automatically on macOS
        import platform
        if platform.system() == "Darwin":
            try:
                import subprocess
                subprocess.run(['open', 'jacobi_speedup_efficiency.png', 'jacobi_strong_scaling.png', 'jacobi_convergence_analysis.png'],
                              check=True, timeout=5)
                print("🖼️ Charts opened automatically")
            except:
                print("💡 Tip: Charts saved as PNG files - open them manually")

    except subprocess.TimeoutExpired:
        print("❌ Jacobi research timed out")
    except FileNotFoundError:
        print("❌ jacobi_research executable not found")
    except Exception as e:
        print(f"❌ Error running Jacobi research: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()